"""Step 14, method 1: KW-AUG, key-word augmentation (adversarial-training family).

During training, every occurrence of a key hate word (top 300 hate log-odds in TRAIN,
results/keywords_train.csv, English words never changed) is re-spelled with probability 0.5 by
multi-change Dakshina rules, using only the TRAIN half of the rules. The other half (test rules)
is held out: the new key-word test sets are re-spelled with test rules only, so they test spellings
the model never saw in training.

- Rule split: both directions of one change at one position (e.g. a -> o and o -> a, middle) form
  one group and go to the same half, so the held-out half never holds the reverse of a training rule.
- Neural models (BiLSTM, XLM-R): a fresh draw every time a comment is read (every epoch).
- TF-IDF models: the original train set plus one re-spelled copy of every training comment.
- Model names must start with "kwaug_", so an existing model can never be overwritten.
Val and test are never changed.
"""

import random

import pandas as pd
from torch.utils.data import Dataset

from src.perturb import WORD_PATTERN, _rule_list, multi_respell, targeted_dataset
from src.preprocessing import tokenize

RULE_SPLIT_SEED = 0
KW_PROB = 0.5
NO_VARIANTS = pd.DataFrame(columns=["word", "variant", "count"])  # rules only, never an attested spelling


def kwaug_name(name):
    """Check a new model name: only names starting with 'kwaug_' are allowed."""
    if not name.startswith("kwaug_"):
        raise ValueError(f"KW-AUG models must be named kwaug_*, got {name!r}")
    return name


def split_rules(rules, seed=RULE_SPLIT_SEED):
    """Split the Dakshina rules into two halves: 'train' and 'test'. Groups = one change at one
    position in both directions; groups are shuffled with random.Random(seed) and each goes to the
    half that has fewer rules so far (ties: train). Returns the rules with a column 'half'."""
    keys = [(tuple(sorted((o, n))), p) for o, n, p in zip(rules["old"], rules["new"], rules["position"])]
    groups = sorted(set(keys))
    random.Random(seed).shuffle(groups)
    sizes = pd.Series(keys).value_counts()
    half, counts = {}, {"train": 0, "test": 0}
    for g in groups:
        side = "train" if counts["train"] <= counts["test"] else "test"
        half[g] = side
        counts[side] += sizes[g]
    return rules.assign(group=[f"{a} <-> {b} ({p})" for (a, b), p in keys], half=[half[k] for k in keys])


class KeywordAugmenter:
    """Re-spells each key-word occurrence with probability p (multi-change, given rules only).
    Calling it again on the same text gives a new draw; reseed(seed) restarts the random numbers."""

    def __init__(self, targets, rules, k_weights, p=KW_PROB, skip_words=None, seed=42):
        self.targets, self.k_weights, self.p = set(targets), k_weights, p
        self.skip_words = skip_words or set()
        self.rule_list = _rule_list(rules)
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = random.Random(f"kwaug-{seed}")

    def respell(self, text):
        """Returns (new text, number of re-spelled words)."""
        changed = 0

        def change(match):
            nonlocal changed
            word = match.group()
            if word not in self.targets or word in self.skip_words or not (word.isalpha() and len(word) >= 3):
                return word
            if self.rng.random() >= self.p:
                return word
            new, kind = multi_respell(word, self.rule_list, self.rng, self.k_weights)
            if kind is None or new == word:
                return word
            changed += 1
            return new

        return WORD_PATTERN.sub(change, text), changed

    def __call__(self, text):
        return self.respell(text)[0]


class KwAugXlmrEncoder:
    """XLM-R training encoder for fine_tune_xlmr(train_encoder=...): re-spells key words (new draw
    every time a comment is read) and tokenizes with the normal XLM-R tokenizer (same ids as the
    normal loader for an unchanged comment). Val is never passed through it."""

    def __init__(self, augmenter, tokenizer, max_len=128):
        self.augmenter, self.tokenizer, self.max_len = augmenter, tokenizer, max_len

    def reseed(self, seed):
        self.augmenter.reseed(seed)

    def __call__(self, text):
        return self.tokenizer(self.augmenter(text), truncation=True, max_length=self.max_len)["input_ids"]


class KwAugTokenDataset(Dataset):
    """BiLSTM training data: (tokens of a freshly re-spelled comment, label), a new draw every epoch.
    Use with src.bilstm.make_collate()."""

    def __init__(self, texts, labels, augmenter):
        self.texts, self.labels, self.augmenter = list(texts), list(labels), augmenter

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return tokenize(self.augmenter(self.texts[i])), self.labels[i]


def tfidf_train_set(train_df, text_col, augmenter):
    """Originals (copy = 0) followed by one re-spelled copy of EVERY training comment (copy = 1;
    a copy without a key word, or whose key words were not drawn, equals its original).
    The class balance stays the same."""
    copies = train_df.copy()
    texts, n_changed = zip(*(augmenter.respell(t) for t in train_df[text_col]))
    copies[text_col], copies["n_changed"], copies["copy"] = list(texts), list(n_changed), 1
    return pd.concat([train_df.assign(copy=0, n_changed=0), copies], ignore_index=True)


def heldout_keyword_set(test_df, text_col, targets, rate, seed, test_rules, k_weights, skip_words, control=False):
    """New key-word test set (and its matched control): the SAME words as the official targeted /
    control set of this rate and seed (same word choice), re-spelled with multi-change TEST rules
    only (never an attested spelling). Returns (new DataFrame with n_changed, change log)."""
    return targeted_dataset(test_df, text_col, targets, rate, seed, test_rules, NO_VARIANTS, k_weights,
                            skip_words, control=control)
