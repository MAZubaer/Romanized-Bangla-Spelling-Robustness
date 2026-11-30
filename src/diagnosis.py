"""Section 10: noise diagnosis (edit distances of real vs generated spellings, key words)."""

import math
from collections import Counter
from difflib import SequenceMatcher
from itertools import combinations

import numpy as np
import pandas as pd

from src.preprocessing import tokenize


def edit_distance(a, b):
    """Levenshtein distance: the fewest single-letter inserts, deletes or substitutions that turn
    a into b (swapping two neighbouring letters counts as 2)."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def dakshina_pairs(lexicon, min_similarity=0.6):
    """Pairs of different romanizations of the same Bangla word in Dakshina, each pair once
    (same similarity filter as extract_rules())."""
    rows = []
    for bangla, spellings in lexicon.groupby("bangla")["roman"]:
        spellings = sorted({s for s in spellings if s.isascii() and s.isalpha()})
        for a, b in combinations(spellings, 2):
            if SequenceMatcher(None, a, b, autojunk=False).ratio() >= min_similarity:
                rows.append((a, b, bangla))
    return pd.DataFrame(rows, columns=["word", "variant", "bangla"])


def unique_pairs(pairs):
    """Each unordered pair of spellings once (word < variant)."""
    return pairs[pairs["word"] < pairs["variant"]].drop_duplicates(["word", "variant"]).reset_index(drop=True)


def distance_table(sources):
    """sources: {name: edit distances} -> % of words with 1, 2, 3, 4 and 5+ changes, mean and count."""
    rows = []
    for name, d in sources.items():
        d = pd.Series(list(d))
        row = {"source": name, "words": len(d), "mean": d.mean()}
        row.update({str(k): 100 * (d == k).mean() for k in [1, 2, 3, 4]})
        row["5+"] = 100 * (d >= 5).mean()
        rows.append(row)
    return pd.DataFrame(rows).round(2)


def hate_log_odds(texts, labels, min_count=10):
    """Log-odds that a word occurs in a hate comment rather than a non-hate comment (counted once
    per comment, add-one smoothing). Only letter words of 3+ letters (the words perturb() can
    change) that occur in at least min_count comments. Sorted from most hateful."""
    labels = np.asarray(labels)
    n_hate, n_non = int(labels.sum()), int(len(labels) - labels.sum())
    hate, non = Counter(), Counter()
    for text, y in zip(texts, labels):
        words = {w for w in tokenize(text) if w.isalpha() and len(w) >= 3}
        (hate if y == 1 else non).update(words)
    rows = []
    for w in set(hate) | set(non):
        h, n = hate[w], non[w]
        if h + n < min_count:
            continue
        p_hate, p_non = (h + 1) / (n_hate + 2), (n + 1) / (n_non + 2)
        log_odds = math.log(p_hate / (1 - p_hate)) - math.log(p_non / (1 - p_non))
        rows.append((w, h, n, log_odds))
    table = pd.DataFrame(rows, columns=["word", "hate_comments", "non_hate_comments", "log_odds"])
    return table.sort_values(["log_odds", "word"], ascending=[False, True]).reset_index(drop=True)


def group_flip_table(d, clean_pred, model_groups, names):
    """Flip rate (%) and hate recall drop per (noise, group) and model, mean over model seeds.
    d: one row per changed comment with columns noise, group, id, label, words and one prediction
    column per model seed; clean_pred: clean predictions indexed by id."""
    rows = []
    for (noise, group), g in d.groupby(["noise", "group"]):
        hate = g[g["label"] == 1]
        for model, cols in model_groups.items():
            rows.append({"noise": noise, "group": group, "model": names[model], "comments": len(g),
                         "hate_comments": len(hate), "mean_words_changed": g["words"].mean(),
                         "flip_%": 100 * np.mean([(g[c] != g["id"].map(clean_pred[c])).mean() for c in cols]),
                         "recall_drop": np.mean([(hate["id"].map(clean_pred[c]) == 1).mean() - (hate[c] == 1).mean()
                                                 for c in cols])})
    return pd.DataFrame(rows)


def make_realism_test(test_df, noisy_df, exclude_ids, text_col, label_col, seed, per_label=15, min_words=6, max_words=25):
    """Realism test for helpers: per_label real and per_label generated comments for each label
    (6-25 words, none in exclude_ids, real and generated comments are different comments), shuffled.
    Returns (sheet with an empty real_or_generated column, private answer key)."""
    pool = test_df.assign(noisy=noisy_df[text_col], n_changed=noisy_df["n_changed"],
                          n_words=test_df[text_col].str.split().str.len())
    pool = pool[pool["n_words"].between(min_words, max_words) & ~pool["id"].isin(exclude_ids)]
    generated = pool[pool["n_changed"] >= 1].groupby(label_col).sample(per_label, random_state=seed)
    real = pool.drop(generated.index).groupby(label_col).sample(per_label, random_state=seed)
    both = pd.concat([real.assign(type="real", sentence=real[text_col], n_changed=0),
                      generated.assign(type="generated", sentence=generated["noisy"])]).sample(frac=1, random_state=seed)
    both["item"] = range(1, len(both) + 1)
    sheet = both.assign(real_or_generated="")[["item", "sentence", "real_or_generated"]]
    return sheet, both[["item", "id", "type", label_col, "n_changed"]]


def letter_triples(words):
    """Every 3-letter sequence (with ^ and $ marking the word edges) in a collection of words."""
    return {f"^{w}$"[i:i + 3] for w in words for i in range(len(w))}


def odd_reasons(word, new_word, seen_triples, rare="qx"):
    """Why a re-spelling may look odd: a rare letter that the word did not have, a doubled first
    letter that the word did not have, or a letter triple never seen in BanTH train."""
    reasons = []
    if any(c in new_word and c not in word for c in rare):
        reasons.append("rare letter (q, x)")
    if len(new_word) > 1 and new_word[0] == new_word[1] and not (len(word) > 1 and word[0] == word[1]):
        reasons.append("doubled first letter")
    if any(t not in seen_triples for t in letter_triples([new_word])):
        reasons.append("unseen letter triple")
    return reasons


def revert_comments(preds, pairs, model_cols):
    """Copy of a prediction table where the given (set, id) comments get their clean predictions
    back, i.e. they count as unchanged. Used in sensitivity checks to leave some changes out
    without rebuilding any noisy set."""
    out = preds.copy()
    cols = [c for c in model_cols if c in out]
    pairs = set(pairs)
    mask = np.array([(s, i) in pairs for s, i in zip(out["set"], out["id"])])
    if mask.any():
        clean = out[out["set"] == "clean"].set_index("id")[cols]
        out.loc[mask, cols] = clean.loc[out.loc[mask, "id"]].to_numpy()
    return out
