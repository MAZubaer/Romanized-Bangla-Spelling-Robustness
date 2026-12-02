"""M1: Banglish phonetic key (Section 16).

A phonetic key maps every Romanized word to a simpler "key" so that spellings of the same
pronunciation become the same string (valo, bhalo -> balo). The rules were written from general
Bangla phonetics BEFORE any testing; they are not taken from the Dakshina rules, the Section 13
habits or the noisy test sets.

Planned levels (LEVELS), each adding to the one before:
  K1: lowercase + collapse repeated letters.
  K2: K1 + merge consonant spellings that name one Bangla sound (digraphs before single letters).
  K3: K2 + vowels: the first letter's vowel is reduced to a class, other vowels are dropped.
One small fix after the first test (stopping rule), also written before it was tested:
  K2.5: K2 + merge similar vowels (a/o, i/ee/y, u/oo) while KEEPING every vowel in its place.

The key is applied to every run of letters a-z in a text; digits, emojis and punctuation are
kept as they are (so "bol6i" is keyed as "bol" + "6" + "i").
"""

import re

# (level, rule, reason): the full rule list, also shown in the notebook.
RULES = [
    ("K1", "lowercase every letter", "letter case carries no sound"),
    ("K1", "collapse a run of the same letter to one (valooo -> valo, khhub -> khub)",
     "Bangla has no long/short vowel contrast (i/ii, u/uu sound the same), and stretched letters "
     "only add emphasis; real double consonants are lost too (accepted)"),
    ("K2", "kh -> k", "kh and k (খ/ক) differ only in aspiration, which is often not pronounced or written"),
    ("K2", "gh -> g", "gh and g (ঘ/গ) differ only in aspiration"),
    ("K2", "ch, c -> c", "ch and c both write চ/ছ, which differ only in aspiration"),
    ("K2", "jh, z -> j", "jh is aspirated j (ঝ/জ); Bangla has no native z sound, so z also writes জ/য (pronounced j)"),
    ("K2", "th -> t", "th and t write ত/থ and ট/ঠ, which differ only in aspiration"),
    ("K2", "dh -> d", "dh and d write দ/ধ and ড/ঢ, which differ only in aspiration"),
    ("K2", "ph, f -> f", "ph and f both write ফ, pronounced f (or aspirated p) in Bangla; p (প) stays separate"),
    ("K2", "bh, v -> b", "bh is aspirated b (ভ/ব) and is often pronounced v; Bangla has no separate v letter"),
    ("K2", "sh, s -> s", "শ, ষ and স are one sound in Bangla (mostly sh), so s and sh write the same letters"),
    ("K2", "q -> k", "Bangla has no q sound; q writes ক"),
    ("K2", "digraphs are replaced before single letters, then repeated letters collapse again",
     "kh must become k before h could be read on its own; kkh -> kh -> k"),
    ("K2.5", "ee -> i and oo -> u when the vowel is written exactly twice (before repeated letters collapse); "
     "a run of 3 or more is stretching and collapses to one letter as in K1",
     "English-style ee and oo write ই/ঈ (i) and উ/ঊ (u) (bhai / bhaee, khub / khoob); a longer run only adds emphasis (nooo)"),
    ("K2.5", "o -> a", "the inherent vowel অ (between a and o) is written o or a (kotha / katha, mon / man); "
     "this also joins আ (a) and ও (o) (accepted)"),
    ("K2.5", "y -> i", "ই/ঈ and the glide য় are written i, y or ee (ki / ky, hoye / hoie); one class"),
    ("K2.5", "u and e stay; every vowel stays in its place; repeated letters collapse again",
     "উ (u), এ (e) and ই (i) are different sounds; unlike K3 no vowel is dropped, so syllables are kept"),
    ("K2.5", "e and ae are NOT merged",
     "ae mostly writes two sounds, আ + য়/এ (khae, jae), so e = ae would join jae (goes) with je (who)"),
    ("K3", "first letter: a, o -> a; i, y -> i (u and e stay)",
     "the inherent vowel অ is written a or o, and ই/ঈ (i, ee, y) are one sound; a word-initial vowel is kept "
     "because it often separates words"),
    ("K3", "drop every vowel (a, e, i, o, u, y) after the first letter, then collapse repeated letters",
     "Bangla often drops the inherent vowel in speech (schwa deletion), so vowel letters are the least "
     "stable part of a Romanized word (bhalo / vlo); consonants carry most of the meaning"),
]

K2_MAP = {"kh": "k", "gh": "g", "ch": "c", "jh": "j", "th": "t", "dh": "d", "ph": "f", "bh": "b", "sh": "s",
          "v": "b", "z": "j", "q": "k"}
K2_PATTERN = re.compile("kh|gh|ch|jh|th|dh|ph|bh|sh|v|z|q")  # digraphs first: the regex tries them in this order
K25_DOUBLE = re.compile(r"(?<!e)ee(?!e)|(?<!o)oo(?!o)")      # exactly two e's or o's
K25_DOUBLE_MAP = {"ee": "i", "oo": "u"}
K25_MAP = {"o": "a", "y": "i"}
K25_PATTERN = re.compile("[oy]")
K3_FIRST = {"o": "a", "y": "i"}
VOWELS = re.compile("[aeiouy]")
REPEATS = re.compile(r"([a-z])\1+")
LETTERS = re.compile("[a-z]+")
LEVELS = ("K1", "K2", "K3")               # planned levels (first test)
FIX_LEVEL = "K2.5"                        # the one small fix
ALL_LEVELS = ("K1", "K2", "K2.5", "K3")


def key_word(word, level):
    """Phonetic key of one word of letters a-z at level K1, K2, K2.5 or K3."""
    assert level in ALL_LEVELS, level
    w = word.lower()
    if level == "K2.5":
        w = K25_DOUBLE.sub(lambda m: K25_DOUBLE_MAP[m.group()], w)
    w = REPEATS.sub(r"\1", w)
    if level == "K1":
        return w
    w = REPEATS.sub(r"\1", K2_PATTERN.sub(lambda m: K2_MAP[m.group()], w))
    if level == "K2":
        return w
    if level == "K2.5":
        return REPEATS.sub(r"\1", K25_PATTERN.sub(lambda m: K25_MAP[m.group()], w))
    return REPEATS.sub(r"\1", K3_FIRST.get(w[0], w[0]) + VOWELS.sub("", w[1:]))


def key_text(text, level):
    """Key every run of letters in a (cleaned) comment; everything else is kept."""
    return LETTERS.sub(lambda m: key_word(m.group(), level), text.lower())


def rule_table():
    """The rule list as rows (level, rule, reason)."""
    return [{"level": lvl, "rule": rule, "reason": why} for lvl, rule, why in RULES]


def keyed_predictor(predict_fn, level):
    """Wrap a predict function of a model trained on keyed text: every input text is keyed first."""
    return lambda texts: predict_fn([key_text(t, level) for t in texts])
