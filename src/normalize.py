"""Section 9.2: spelling normalization at test time (no retraining).

Every spelling that belongs to an attested group (spellings of the same Bangla word, from
attested_variants() in src/perturb.py) is replaced by the group's canonical spelling: the one
used most often in BanTH train. Words outside the groups are left as they are.
"""

from collections import Counter

from src.perturb import WORD_PATTERN
from src.preprocessing import tokenize


def canonical_spellings(attested, train_texts):
    """{spelling: canonical spelling} for every non-canonical spelling in the attested groups.
    attested: DataFrame with columns word, variant, bangla (one group per Bangla word).
    Canonical = most frequent spelling in train (ties: alphabetical, so the result is fixed)."""
    counts = Counter(tok for text in train_texts for tok in tokenize(text))
    mapping = {}
    for _, group in attested.groupby("bangla"):
        spellings = sorted(set(group["word"]) | set(group["variant"]))
        canonical = min(spellings, key=lambda w: (-counts[w], w))
        for w in spellings:
            if w != canonical and w not in mapping:
                mapping[w] = canonical
    return mapping


def normalize_text(text, mapping):
    """Replace every word that has a canonical spelling (same word pattern as perturb())."""
    return WORD_PATTERN.sub(lambda m: mapping.get(m.group(), m.group()), text)
