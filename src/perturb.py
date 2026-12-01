"""Re-spelling Romanized Bangla words, three noise types:

- rules:    a spelling rule learned from Dakshina. A rule is (old, new, position), e.g.
            ("bh", "v", "start") turns bhalo into valo.
- attested: another spelling of the SAME word that real users wrote in BanTH train (valo -> vlo).
- random:   one random letter edit (control).

All three change the same words for the same seed. English words can be skipped.
"""

import random
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from itertools import count, permutations

import pandas as pd

from src.diagnosis import edit_distance

VOWELS = set("aeiouy")
LETTERS = "abcdefghijklmnopqrstuvwxyz"
WORD_PATTERN = re.compile(r"[a-z0-9]+(?:[*@$#%'][a-z0-9]+)*")  # same words as tokenize()


# ---------- rules from Dakshina ----------

def word_edits(a, b):
    """Differences between two spellings of one word, e.g. ("bhalo", "valo") -> [("bh", "v", "start")].
    An added or dropped letter is stored with its neighbour, so "" -> "h" becomes "s" -> "sh"."""
    edits = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        old, new, start, end = a[i1:i2], b[j1:j2], i1, i2
        if tag in ("insert", "delete") and i2 < len(a):
            if i1 == 0:
                old, new, end = old + a[i2], new + a[i2], i2 + 1
            else:
                old, new, start = a[i1 - 1] + old, a[i1 - 1] + new, i1 - 1
        position = "start" if start == 0 else "end" if end == len(a) else "middle"
        edits.append((old, new, position))
    return edits


def rule_type(old, new):
    """Group a rule into a type such as 'vowel swap' or 'h drop' (used for RQ3)."""
    short, long = sorted([old, new], key=len)
    if short and short[-1] in VOWELS and long == short + short[-1]:
        return "vowel length"  # a <-> aa, e <-> ee, o <-> oo
    while old and new and old[0] == new[0]:
        old, new = old[1:], new[1:]
    while old and new and old[-1] == new[-1]:
        old, new = old[:-1], new[:-1]
    is_vowels = lambda s: bool(s) and set(s) <= VOWELS
    is_consonants = lambda s: bool(s) and not set(s) & VOWELS

    if {old, new} in ({"i", "ee"}, {"u", "oo"}):
        return "vowel length"
    if is_vowels(old) and is_vowels(new):
        return "vowel swap"
    if is_vowels(old) and not new:
        return "vowel drop"
    if is_vowels(new) and not old:
        return "vowel add"
    if old == "h" and not new:
        return "h drop"
    if new == "h" and not old:
        return "h add"
    if is_consonants(old) and is_consonants(new):
        return "consonant swap"
    if is_consonants(old) or is_consonants(new):
        return "consonant drop/add"
    return "other"


def extract_rules(lexicon, min_count=200, min_similarity=0.6):
    """Count the edits between all pairs of spellings of each Bangla word; keep the frequent ones.
    lexicon: DataFrame with columns 'bangla' and 'roman'.

    count:  how many spelling pairs show the edit.
    chance: how many spelling pairs COULD show it (the first spelling has `old` at that position).
    prob:   count / chance, i.e. how often people make this change when they can. Used as weight."""
    counts, sources = {}, {}
    for spellings in lexicon.groupby("bangla")["roman"].apply(set):
        spellings = sorted(s for s in spellings if s.isascii() and s.isalpha())
        for a, b in permutations(spellings, 2):
            if SequenceMatcher(None, a, b, autojunk=False).ratio() < min_similarity:
                continue  # too different to be the same word written two ways
            sources[a] = sources.get(a, 0) + 1
            for edit in set(word_edits(a, b)):
                counts[edit] = counts.get(edit, 0) + 1

    rules = pd.DataFrame([(o, n, p, c) for (o, n, p), c in counts.items()],
                         columns=["old", "new", "position", "count"])
    rules = rules[rules["count"] >= min_count].copy()

    words = pd.Series(list(sources))
    weights = pd.Series(list(sources.values()))
    rules["chance"] = [weights[has_spot(words, o, p)].sum() for o, p in zip(rules["old"], rules["position"])]
    rules["prob"] = (rules["count"] / rules["chance"]).round(4)
    rules["type"] = [rule_type(o, n) for o, n in zip(rules["old"], rules["new"])]
    # ties in count are broken by the rule itself, so the order (and perturb()) is the same in every run
    return rules.sort_values(["count", "old", "new", "position"],
                             ascending=[False, True, True, True]).reset_index(drop=True)


# ---------- applying rules ----------

def rule_spots(word, old, position):
    """Indexes in `word` where a rule may be applied."""
    if position == "start":
        return [0] if word.startswith(old) else []
    if position == "end":
        return [len(word) - len(old)] if word.endswith(old) else []
    return [i for i in range(1, len(word) - len(old)) if word.startswith(old, i)] if old else []


def has_spot(words, old, position):
    """Same test as rule_spots(), for a whole pandas Series of words at once (True/False each)."""
    if position == "start":
        return words.str.startswith(old)
    if position == "end":
        return words.str.endswith(old)
    return words.str[1:-1].str.contains(old, regex=False) if old else words.str.len() < 0


def respell(word, rules, rng):
    """Apply one rule to the word, chosen with weight `prob`. Returns (new word, type)."""
    options = [(r, spots) for r in rules if (spots := rule_spots(word, r[0], r[2]))]
    if not options:
        return word, None
    (old, new, _, _, kind), spots = rng.choices(options, weights=[r[3] for r, _ in options])[0]
    i = rng.choice(spots)
    return word[:i] + new + word[i + len(old):], kind


def multi_respell(word, rules, rng, k_weights, attempts=10, reject=None):
    """Re-spell a word with as many letter changes as real users make. A target number of changed
    letters k is drawn from k_weights ({k: share}, measured from real spelling pairs); rules are
    applied one after another until the word differs by k letters (edit distance). The result must
    still look like the same word (same_word_shape() without the one-kind check). If no try hits k
    exactly, the closest valid result is used; if none is valid, a single rule is applied.
    reject: optional function (word, new_word) -> True to refuse a result (e.g. odd forms); then the
    fallback is a single rule that is not refused, else the word stays unchanged."""
    target = rng.choices(list(k_weights), weights=list(k_weights.values()))[0]
    best, best_gap = None, None
    for _ in range(attempts):
        new, kinds = word, []
        for _ in range(3 * target):
            candidate, kind = respell(new, rules, rng)
            if kind is None:
                break
            new, kinds = candidate, kinds + [kind]
            if edit_distance(word, new) >= target:
                break
        if new == word or not same_word_shape(word, new, one_type=False) or (reject is not None and reject(word, new)):
            continue
        gap = abs(edit_distance(word, new) - target)
        result = (new, kinds[0] if len(set(kinds)) == 1 else "mixed")
        if gap == 0:
            return result
        if best is None or gap < best_gap:
            best, best_gap = result, gap
    if best is not None:
        return best
    if reject is None:
        return respell(word, rules, rng)
    for _ in range(attempts):
        new, kind = respell(word, rules, rng)
        if kind is not None and new != word and not reject(word, new):
            return new, kind
    return word, None


def random_edit(word, rng):
    """Control: one random letter insert, delete, substitute or swap of two neighbours."""
    i = rng.randrange(len(word))
    op = rng.choice(["insert", "delete", "substitute", "swap"])
    if op == "insert":
        return word[:i] + rng.choice(LETTERS) + word[i:], "random insert"
    if op == "delete":
        return word[:i] + word[i + 1:], "random delete"
    if op == "substitute":
        return word[:i] + rng.choice(LETTERS.replace(word[i], "")) + word[i + 1:], "random substitute"
    i = min(i, len(word) - 2)
    return word[:i] + word[i + 1] + word[i] + word[i + 2:], "random swap"


def change_type(word, new_word):
    """Rule type of the change word -> new_word ('mixed' if it combines several types)."""
    types = {rule_type(old, new) for old, new, _ in word_edits(word, new_word)}
    return types.pop() if len(types) == 1 else "mixed"


# ---------- English words (never re-spelled) ----------

MODERN_ENGLISH = {
    "youtube", "youtuber", "video", "videos", "facebook", "like", "likes", "comment", "comments",
    "subscribe", "subscriber", "subscribers", "channel", "news", "live", "mobile", "phone", "internet",
    "online", "post", "share", "viral", "tiktok", "google", "whatsapp", "messenger", "page", "link",
    "app", "apps", "update", "content", "vlog", "vlogger", "reels", "selfie", "okay", "sorry", "thanks",
    "plz", "pls", "lol", "wow", "nice", "love", "status", "photo", "photos", "account", "email",
}


def english_words(roman_texts, english_texts, min_brown=5, min_seen=3, min_copy=0.5, extra=MODERN_ENGLISH):
    """Common English words (Brown corpus, seen min_brown+ times) that BanTH users write as English.
    Some English words are also Bangla words (tar, age, mere). So if a word appears in min_seen+
    train comments, the English translation of those comments must contain it (same stem) at
    least min_copy of the time: police -> "police" (English), tar -> "his" (Bangla).
    `extra` adds modern words the 1960s Brown corpus does not have (youtube, video, ...)."""
    from nltk.corpus import brown
    from nltk.stem import PorterStemmer

    stem = PorterStemmer().stem
    counts = Counter(w.lower() for w in brown.words() if w.isalpha())
    common = {w for w, c in counts.items() if c >= min_brown and len(w) >= 3}

    seen, copied = Counter(), Counter()
    for roman, english in zip(roman_texts, english_texts):
        stems = {stem(w) for w in re.findall(r"[a-z]+", english.lower())}
        for word in set(WORD_PATTERN.findall(roman)) & common:
            seen[word] += 1
            copied[word] += stem(word) in stems
    return {w for w in common if seen[w] < min_seen or copied[w] / seen[w] >= min_copy} | set(extra)


# ---------- attested spellings from BanTH train ----------

ROMAN_EDGE = re.compile(r"^[^a-z]+|[^a-z]+$")
BANGLA_EDGE = re.compile(r"^[^ঀ-৥]+|[^ঀ-৥]+$")
BANGLA_WORD = re.compile(r"[ঀ-৥]+")
SAME_START = ["bv", "jz", "kqc", "fp", "sc", "aeiou"]  # first letters that can be the same sound


def word_pairs(roman_texts, bangla_texts):
    """Counts of (Roman word, Bangla-script word), from comments whose two versions have the
    same number of words (word i of one is then word i of the other)."""
    pairs = Counter()
    for roman, bangla in zip(roman_texts, bangla_texts):
        r, b = roman.lower().split(), bangla.split()
        if len(r) != len(b):
            continue
        for x, y in zip(r, b):
            x, y = ROMAN_EDGE.sub("", x), BANGLA_EDGE.sub("", y)
            if len(x) >= 2 and x.isascii() and x.isalpha() and BANGLA_WORD.fullmatch(y):
                pairs[x, y] += 1
    return pairs


SOUND_KEY = [("bh", "v"), ("vh", "v"), ("b", "v"), ("sh", "s"), ("kh", "k"), ("ch", "c"), ("th", "t"),
             ("dh", "d"), ("ph", "f"), ("gh", "g"), ("jh", "j"), ("z", "j"), ("q", "k"), ("ee", "i"),
             ("oo", "u"), ("y", "i")]


def sound_key(word):
    """Rough pronunciation key: letters that often stand for the same sound become one (bhai, vai -> vai)."""
    for old, new in SOUND_KEY:
        word = word.replace(old, new)
    return word


def same_word_shape(a, b, min_similarity=0.6, one_type=True):
    """Checks 2-4 of attested_variants() (check 4 only if one_type=True)."""
    shorter, longer = sorted([a, b], key=len)
    if shorter in longer and len(longer) - len(shorter) >= 2:
        return False
    ka, kb = sound_key(a), sound_key(b)
    if ka[0] != kb[0] and not any(ka[0] in g and kb[0] in g for g in SAME_START):
        return False
    if SequenceMatcher(None, ka, kb, autojunk=False).ratio() < min_similarity:
        return False
    return not one_type or change_type(a, b) not in ("mixed", "other")


def attested_variants(roman_texts, bangla_texts, min_count=3, min_share=0.6, min_similarity=0.6, one_type=True):
    """Spellings of the same word that occur in BanTH. Two spellings count as the same word when
      1. both are usually written as the same Bangla-script word (in min_share of their min_count+ uses),
      2. they sound alike (difflib ratio of sound_key() >= min_similarity) and start with the same sound,
      3. neither is the other plus 2+ letters (desh / bidesh are different words),
      4. the difference is one kind of spelling change (a Dakshina rule type, not 'mixed' or 'other');
         one_type=False skips this check (keeps spellings that differ by several kinds of change).
    Returns a DataFrame: word, variant, bangla, count (how often the variant was seen)."""
    by_roman = defaultdict(Counter)
    for (x, y), c in word_pairs(roman_texts, bangla_texts).items():
        by_roman[x][y] += c

    groups = defaultdict(list)
    for x, readings in by_roman.items():
        y, c = readings.most_common(1)[0]
        total = sum(readings.values())
        if total >= min_count and c / total >= min_share:
            groups[y].append((x, total))

    rows = []
    for y, spellings in groups.items():
        for a, _ in spellings:
            for b, count in spellings:
                if a != b and same_word_shape(a, b, min_similarity, one_type):
                    rows.append((a, b, y, count))
    table = pd.DataFrame(rows, columns=["word", "variant", "bangla", "count"])
    return table.sort_values(["word", "count"], ascending=[True, False]).reset_index(drop=True)


def attested_edit(word, variants, rng):
    """Replace the word by one of its attested spellings (more frequent ones more often)."""
    if word not in variants:
        return word, None
    options, weights = variants[word]
    new = rng.choices(options, weights=weights)[0]
    return new, change_type(word, new)


# ---------- re-spelling whole texts ----------

def _edit_words(text, rate, seed, edit_fn, skip_words=None, positions=None):
    """Pick about `rate` of the words (letters only, 3+ long, not in skip_words) and change each
    one with edit_fn. Word selection depends only on the seed, so all noise types change the SAME
    words (attested only those with a known spelling), and the 10% words are also changed at 25/50%.
    positions: if given, change exactly these words instead (word numbers in the text, from 0)."""
    pick = random.Random(f"pick-{seed}")
    edit = random.Random(f"edit-{seed}")
    skip_words = skip_words or set()
    changes = []
    word_number = count()

    def change(match):
        word, position = match.group(), next(word_number)
        chosen = pick.random() < rate if positions is None else position in positions
        if not (chosen and word.isalpha() and len(word) >= 3) or word in skip_words:
            return word
        new, kind = edit_fn(word, edit)
        if kind is None or new == word:
            return word
        changes.append({"position": position, "word": word, "new_word": new, "type": kind})
        return new

    return WORD_PATTERN.sub(change, text), changes


def _rule_list(rules, types=None):
    if types is not None:
        rules = rules[rules["type"].isin(types)]
    return list(rules[["old", "new", "position", "prob", "type"]].itertuples(index=False, name=None))


def _variant_dict(variants):
    return {w: (list(g["variant"]), list(g["count"])) for w, g in variants.groupby("word")}


def _edit_fn(kind, rules=None, variants=None, types=None, k_weights=None, reject=None):
    if kind == "calibrated":  # TESTING ONLY: never use this generator to train a model
        rule_list = _rule_list(rules, types)
        return lambda w, rng: multi_respell(w, rule_list, rng, k_weights, reject=reject)
    if kind == "targeted":
        rule_list, variant_dict = _rule_list(rules, types), _variant_dict(variants)
        return lambda w, rng: (attested_edit(w, variant_dict, rng) if w in variant_dict
                               else multi_respell(w, rule_list, rng, k_weights))
    if kind == "rules_multi":
        rule_list = _rule_list(rules, types)
        return lambda w, rng: multi_respell(w, rule_list, rng, k_weights)
    if kind == "rules":
        rule_list = _rule_list(rules, types)
        return lambda w, rng: respell(w, rule_list, rng)
    if kind == "attested":
        variant_dict = _variant_dict(variants)
        return lambda w, rng: attested_edit(w, variant_dict, rng)
    if kind == "random":
        return random_edit
    raise ValueError(kind)


def perturb(text, rate, seed, rules, types=None, skip_words=None):
    """Re-spell about `rate` of the words with Dakshina rules. `types` limits the rule types used.
    rules: the DataFrame from extract_rules(). Returns (new text, list of changes)."""
    return _edit_words(text, rate, seed, _edit_fn("rules", rules=rules, types=types), skip_words)


def attested_noise(text, rate, seed, variants, skip_words=None):
    """Same words as perturb(), replaced by a spelling of the same word seen in BanTH train."""
    return _edit_words(text, rate, seed, _edit_fn("attested", variants=variants), skip_words)


def perturb_multi(text, rate, seed, rules, k_weights, skip_words=None):
    """Same words as perturb(), each re-spelled with a realistic number of letter changes (multi_respell)."""
    return _edit_words(text, rate, seed, _edit_fn("rules_multi", rules=rules, k_weights=k_weights), skip_words)


def perturb_calibrated(text, rate, seed, rules, k_weights, reject, skip_words=None):
    """TESTING ONLY. Same words as perturb(), re-spelled by the calibrated generator: multi-change with
    BanTH-calibrated rules (rules), a realistic number of letter changes (k_weights) and odd forms
    refused (reject). Never use this generator to make training data."""
    return _edit_words(text, rate, seed, _edit_fn("calibrated", rules=rules, k_weights=k_weights, reject=reject), skip_words)


def random_noise(text, rate, seed, skip_words=None):
    """Same words as perturb(), changed by one random letter edit (control)."""
    return _edit_words(text, rate, seed, random_edit, skip_words)


def perturb_dataset(df, text_col, rate, seed, kind, rules=None, variants=None, skip_words=None,
                    types=None, positions=None, k_weights=None, reject=None):
    """Perturb every comment of a split with kind = 'rules', 'rules_multi' (needs k_weights), 'attested' or 'random'.
    Each comment gets its own seed (seed-row). Returns (new DataFrame, log of all changes).
    positions: optional {comment id: word numbers} -> change exactly those words (matched sets)."""
    edit_fn = _edit_fn(kind, rules, variants, types, k_weights, reject)
    texts, log = [], []
    for row, (cid, text) in enumerate(zip(df["id"], df[text_col])):
        chosen = None if positions is None else positions.get(cid, set())
        new, changes = _edit_words(text, rate, f"{seed}-{row}", edit_fn, skip_words, chosen)
        texts.append(new)
        log += [{"id": cid, **c} for c in changes]
    out = df.copy()
    out[text_col] = texts
    out["n_changed"] = out["id"].map(pd.Series([c["id"] for c in log]).value_counts()).fillna(0).astype(int)
    return out, pd.DataFrame(log, columns=["id", "position", "word", "new_word", "type"])


def targeted_dataset(df, text_col, targets, rate, seed, rules, variants, k_weights, skip_words=None, control=False):
    """Targeted noise: in every comment, re-spell `rate` of the occurrences of the target words
    (an attested spelling if one exists, else multi-change). control=True is the matched control:
    the same NUMBER of words is re-spelled in the same comment, but chosen among the other words
    that could be changed (not targets). The 50% words are a subset of the 100% words.
    Returns (new DataFrame with n_changed, log of changes)."""
    skip_words = skip_words or set()
    edit_fn = _edit_fn("targeted", rules, variants, k_weights=k_weights)
    texts, log = [], []
    for row, (cid, text) in enumerate(zip(df["id"], df[text_col])):
        words = [m.group() for m in WORD_PATTERN.finditer(text)]
        changeable = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 3 and w not in skip_words]
        pick = random.Random(f"target-{seed}-{row}")
        chosen = [i for i in changeable if words[i] in targets and pick.random() < rate]
        if control:
            others = [i for i in changeable if words[i] not in targets]
            chosen = random.Random(f"control-{seed}-{row}").sample(others, min(len(chosen), len(others)))
        new, changes = _edit_words(text, 1.0, f"{seed}-{row}", edit_fn, skip_words, set(chosen))
        texts.append(new)
        log += [{"id": cid, **c} for c in changes]
    out = df.copy()
    out[text_col] = texts
    out["n_changed"] = out["id"].map(pd.Series([c["id"] for c in log]).value_counts()).fillna(0).astype(int)
    return out, pd.DataFrame(log, columns=["id", "position", "word", "new_word", "type"])


def rules_from_pairs(pairs):
    """Directed rules (old, new, position) with count, chance and prob = count / chance, measured on
    a table of spelling pairs (columns word, variant), using both directions of every pair (the same
    counting as extract_rules(), for pairs that were already chosen)."""
    counts, sources = Counter(), Counter()
    for a, b in zip(pairs["word"], pairs["variant"]):
        for x, y in [(a, b), (b, a)]:
            sources[x] += 1
            counts.update(set(word_edits(x, y)))
    words, weights = pd.Series(list(sources)), pd.Series(list(sources.values()))
    rows = [(o, n, p, c, weights[has_spot(words, o, p)].sum()) for (o, n, p), c in counts.items()]
    table = pd.DataFrame(rows, columns=["old", "new", "position", "count", "chance"])
    table["prob"] = (table["count"] / table["chance"]).round(4)
    table["type"] = [rule_type(o, n) for o, n in zip(table["old"], table["new"])]
    return table.sort_values(["count", "old", "new", "position"], ascending=[False, True, True, True]).reset_index(drop=True)
