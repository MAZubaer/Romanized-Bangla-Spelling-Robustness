"""Human checks, version v2 (lighter: about 30 minutes per helper).

Two tests, 80 items each, every item rated by 2 helpers:
- Realism: 40 real comments + 40 generated (14 rules single-change, 13 multi-change, 13 key-word from
  the official targeted set with at least one generated key-word spelling), real items length-matched
  to the generated ones. Helpers mark each comment real (1) or re-spelled by a computer (0).
- Label check: 40 key-word items (A = official targeted version, B = matched control version) and
  40 attested/rules items from label_check_sample.csv (A/B order random). Helpers mark whether each
  version keeps the original meaning.
Each test is split into two halves balanced by type and label: half 1 -> helpers 1 and 2,
half 2 -> helpers 3 and 4. Item order is shuffled per helper (seed = helper number).
No spam or repeated-text comments, no rows where A == B, no comment in both tests.
All files with comment text stay in results/human/; answer keys only in results/human/keys/.
"""

from collections import Counter

import numpy as np
import pandas as pd

MIN_WORDS, MAX_WORDS = 6, 25
SEED = 42


def spam_reason(text, text_counts):
    """Why a comment is not used ('' = usable): the same text occurs more than once in BanTH, under 60%
    distinct words, or one word of 3+ letters is at least 30% of the words."""
    words = text.lower().split()
    if not words:
        return "empty"
    if text_counts.get(text.lower().strip(), 0) > 1:
        return "repeated text"
    if len(set(words)) / len(words) < 0.6:
        return "few distinct words"
    top, n = Counter(w for w in words if len(w) >= 3).most_common(1)[0] if any(len(w) >= 3 for w in words) else ("", 0)
    if n / len(words) >= 0.3 and n >= 2:
        return "one word repeated"
    return ""


def usable(df, text_col, text_counts):
    """Comments with MIN_WORDS-MAX_WORDS words and no spam reason."""
    n_words = df[text_col].str.split().str.len()
    reason = df[text_col].map(lambda t: spam_reason(t, text_counts))
    return df[n_words.between(MIN_WORDS, MAX_WORDS) & (reason == "")]


def pick(df, label_col, per_label, seed):
    """per_label = {label: n}; random rows of each label."""
    return pd.concat([df[df[label_col] == y].sample(n, random_state=seed) for y, n in per_label.items()])


def length_matched(pool, generated, label_col, seed):
    """One real comment per generated item: same label, closest word count (ties: random order).
    Column 'match' = the id of the generated item it was matched to."""
    pool = pool.sample(frac=1, random_state=seed).assign(n_words=lambda d: d["sentence"].str.split().str.len())
    used, rows, match = set(), [], []
    for _, g in generated.sample(frac=1, random_state=seed).iterrows():
        c = pool[(pool[label_col] == g[label_col]) & ~pool.index.isin(used)]
        best = (c["n_words"] - g["n_words"]).abs().idxmin()
        used.add(best)
        rows.append(best)
        match.append(g["id"])
    return pool.loc[rows].assign(match=match)


def split_halves(key, strata, seed):
    """Half 1 or 2 for every item, balanced within every stratum. The odd leftover of a stratum goes to the
    half with fewer items of its label (the last stratum column), then to the smaller half."""
    half = pd.Series(0, index=key.index)
    sizes, by_label = {1: 0, 2: 0}, {}
    for values, g in key.groupby(strata, sort=True):
        label = values[-1]
        counts = by_label.setdefault(label, {1: 0, 2: 0})
        idx = list(g.sample(frac=1, random_state=seed).index)
        k = len(idx) // 2
        half[idx[:k]], half[idx[k:2 * k]] = 1, 2
        for h in (1, 2):
            sizes[h] += k
            counts[h] += k
        if len(idx) % 2:
            h = min((1, 2), key=lambda x: (counts[x], sizes[x], x))
            half[idx[-1]] = h
            sizes[h] += 1
            counts[h] += 1
    return half


def helper_order(master, half, helper):
    """The items of one half in this helper's own random order (seed = helper number), numbered 1..n."""
    items = master[master["half"] == half].sample(frac=1, random_state=helper).reset_index(drop=True)
    return items.assign(item=range(1, len(items) + 1))


def build_v2(test_df, all_texts, sample, sets, kw_generated_ids, text_col, label_col, seed=SEED):
    """Master tables of both tests (with type, label and half; comment text included).
    sets: DataFrames in test order: rules (test_rules_25_seed42), multi (test_multi_25_seed42),
    targeted and control (test_targeted/control_100_seed42). sample: label_check_sample.csv.
    kw_generated_ids: comments whose targeted version has at least one generated (not attested) key-word spelling."""
    counts = all_texts.str.lower().str.strip().value_counts().to_dict()
    ok = usable(test_df, text_col, counts)
    get = {name: df.set_index("id") for name, df in sets.items()}
    changed = lambda name, ids: get[name].loc[ids, "n_changed"].to_numpy() >= 1

    # Label check: key-word items (A = targeted, B = matched control), then attested/rules items
    kw_pool = ok[changed("targeted", ok["id"]) & changed("control", ok["id"])]
    kw_pool = kw_pool[get["targeted"].loc[kw_pool["id"], text_col].to_numpy() != get["control"].loc[kw_pool["id"], text_col].to_numpy()]
    kw_items = pick(kw_pool, label_col, {1: 20, 0: 20}, seed)
    s = sample[sample["id"].isin(ok["id"]) & (sample["rules_version"] != sample["attested_version"])]
    s = s[~s["id"].isin(kw_items["id"])].rename(columns={"label": label_col})
    ar_items = pick(s, label_col, {1: 20, 0: 20}, seed)
    a_is_rules = np.random.default_rng(seed).random(len(ar_items)) < 0.5
    label = pd.concat([
        pd.DataFrame({"id": kw_items["id"].to_numpy(), label_col: kw_items[label_col].to_numpy(), "type": "keyword",
                      "original": kw_items[text_col].to_numpy(),
                      "version_A": get["targeted"].loc[kw_items["id"], text_col].to_numpy(),
                      "version_B": get["control"].loc[kw_items["id"], text_col].to_numpy(),
                      "A": "keyword", "B": "control"}),
        pd.DataFrame({"id": ar_items["id"].to_numpy(), label_col: ar_items[label_col].to_numpy(), "type": "attested_rules",
                      "original": ar_items["original"].to_numpy(),
                      "version_A": np.where(a_is_rules, ar_items["rules_version"], ar_items["attested_version"]),
                      "version_B": np.where(a_is_rules, ar_items["attested_version"], ar_items["rules_version"]),
                      "A": np.where(a_is_rules, "rules", "attested"), "B": np.where(a_is_rules, "attested", "rules")})],
        ignore_index=True)
    assert (label["version_A"] != label["version_B"]).all()

    # Realism: generated items (none of the label-check comments), then length-matched real comments
    free = ok[~ok["id"].isin(label["id"])]
    gens = []
    for kind, set_name, per_label, extra in [("rules", "rules", {1: 7, 0: 7}, None), ("multi", "multi", {1: 7, 0: 6}, None),
                                             ("keyword", "targeted", {1: 6, 0: 7}, kw_generated_ids)]:
        pool = free[changed(set_name, free["id"]) & ~free["id"].isin(pd.concat(gens)["id"] if gens else [])]
        if extra is not None:
            pool = pool[pool["id"].isin(extra)]
        g = pick(pool, label_col, per_label, seed)
        gens.append(pd.DataFrame({"id": g["id"].to_numpy(), label_col: g[label_col].to_numpy(), "type": kind,
                                  "sentence": get[set_name].loc[g["id"], text_col].to_numpy(),
                                  "n_changed": get[set_name].loc[g["id"], "n_changed"].to_numpy()}))
    generated = pd.concat(gens, ignore_index=True).assign(n_words=lambda d: d["sentence"].str.split().str.len())
    real_pool = free[~free["id"].isin(generated["id"])].assign(sentence=lambda d: d[text_col])
    real = length_matched(real_pool, generated, label_col, seed)
    realism = pd.concat([pd.DataFrame({"id": real["id"].to_numpy(), label_col: real[label_col].to_numpy(), "type": "real",
                                       "sentence": real["sentence"].to_numpy(), "n_changed": 0, "match": real["match"].to_numpy()}),
                         generated.assign(match="")],
                        ignore_index=True).assign(n_words=lambda d: d["sentence"].str.split().str.len())

    out = {}
    for name, df, prefix in [("realism", realism, "R"), ("label_check", label, "L")]:
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        df.insert(0, "master_id", [f"{prefix}{i:02d}" for i in range(1, len(df) + 1)])
        if name == "realism":  # generated items split by type and label; each real item joins the half of its matched item
            gen = df["type"] != "real"
            df["half"] = 0
            df.loc[gen, "half"] = split_halves(df[gen], ["type", label_col], seed)
            df.loc[~gen, "half"] = df.loc[~gen, "match"].map(df.loc[gen].set_index("id")["half"]).to_numpy()
        else:
            df["half"] = split_halves(df, ["type", label_col], seed)
        out[name] = df
    assert not set(out["realism"]["id"]) & set(out["label_check"]["id"]), "a comment is in both tests"
    return out


HELPER_HALF = {1: 1, 2: 1, 3: 2, 4: 2}


def write_v2(out, human_dir, key_dir, label_col):
    """Master item lists (text, no answers) in human_dir, keys in key_dir, one folder per helper in
    human_dir/to_send/helperN (2 sheets). Refuses to overwrite any existing file."""
    from pathlib import Path

    human_dir, key_dir = Path(human_dir), Path(key_dir)
    r, l = out["realism"], out["label_check"]
    files = {human_dir / "realism_v2_items.csv": r[["master_id", "sentence"]],
             human_dir / "label_check_v2_items.csv": l[["master_id", "original", "version_A", "version_B"]],
             key_dir / "realism_v2_key.csv": r[["master_id", "id", "type", label_col, "half", "n_words", "n_changed", "match"]],
             key_dir / "label_check_v2_key.csv": l[["master_id", "id", "type", label_col, "half", "A", "B"]]}
    order = []
    for helper, half in HELPER_HALF.items():
        hr, hl = helper_order(r, half, helper), helper_order(l, half, helper)
        folder = human_dir / "to_send" / f"helper{helper}"
        files[folder / f"helper{helper}_realism.csv"] = hr[["item", "sentence"]].assign(real_or_generated="")
        files[folder / f"helper{helper}_label_check.csv"] = hl[["item", "original", "version_A", "version_B"]].assign(
            same_meaning_A="", same_meaning_B="")
        order += [hr[["item", "master_id"]].assign(helper=helper, test="realism", half=half),
                  hl[["item", "master_id"]].assign(helper=helper, test="label_check", half=half)]
    files[key_dir / "helper_map_v2.csv"] = pd.concat(order, ignore_index=True)[["helper", "test", "half", "item", "master_id"]]
    existing = [str(p) for p in files if p.exists()]
    if existing:
        raise FileExistsError(f"not overwriting: {existing}")
    for path, df in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return list(files)


# ---------------------------------------------------------------- v2b label check (user decisions 2026-12-09)
KW_PER_LABEL, AR_PER_LABEL = {1: 30, 0: 10}, {1: 20, 0: 20}


def build_label_check_v2b(test_df, all_texts, sample, sets, exclude_ids, text_col, label_col, seed=SEED):
    """Label check v2b, 80 items: 40 key-word items (30 hate + 10 not; key-word version from the official
    targeted set, matched control version from the control set) and 40 attested/rules items (20 + 20) from
    label_check_sample.csv. None of exclude_ids (the realism comments). Master columns version_1/version_2
    with kind_1/kind_2 (key-word items: keyword/control; attested/rules items: rules/attested); the A/B
    order is drawn per helper in write_label_check_v2b. Halves balanced by type and label."""
    counts = all_texts.str.lower().str.strip().value_counts().to_dict()
    ok = usable(test_df, text_col, counts)
    ok = ok[~ok["id"].isin(exclude_ids)]
    get = {name: df.set_index("id") for name, df in sets.items()}
    changed = lambda name, ids: get[name].loc[ids, "n_changed"].to_numpy() >= 1
    kw_pool = ok[changed("targeted", ok["id"]) & changed("control", ok["id"])]
    kw_pool = kw_pool[get["targeted"].loc[kw_pool["id"], text_col].to_numpy() != get["control"].loc[kw_pool["id"], text_col].to_numpy()]
    kw = pick(kw_pool, label_col, KW_PER_LABEL, seed)
    s = sample[sample["id"].isin(ok["id"]) & ~sample["id"].isin(kw["id"]) & (sample["rules_version"] != sample["attested_version"])]
    ar = pick(s.rename(columns={"label": label_col}), label_col, AR_PER_LABEL, seed)
    df = pd.concat([
        pd.DataFrame({"id": kw["id"].to_numpy(), label_col: kw[label_col].to_numpy(), "type": "keyword", "original": kw[text_col].to_numpy(),
                      "version_1": get["targeted"].loc[kw["id"], text_col].to_numpy(), "kind_1": "keyword",
                      "version_2": get["control"].loc[kw["id"], text_col].to_numpy(), "kind_2": "control"}),
        pd.DataFrame({"id": ar["id"].to_numpy(), label_col: ar[label_col].to_numpy(), "type": "attested_rules", "original": ar["original"].to_numpy(),
                      "version_1": ar["rules_version"].to_numpy(), "kind_1": "rules",
                      "version_2": ar["attested_version"].to_numpy(), "kind_2": "attested"})], ignore_index=True)
    assert (df["version_1"] != df["version_2"]).all() and not df["id"].isin(exclude_ids).any()
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "master_id", [f"L{i:02d}" for i in range(1, len(df) + 1)])
    df["half"] = split_halves(df, ["type", label_col], seed)
    return df


def write_label_check_v2b(label, realism_map, human_dir, key_dir, label_col):
    """Master item list, key, the per-helper sheets (own item order AND own A/B order, both seeded with the
    helper number) and the helper map (realism rows copied unchanged from realism_map + the new label-check
    rows with the kind shown as A and as B). Refuses to overwrite any existing file."""
    from pathlib import Path

    human_dir, key_dir = Path(human_dir), Path(key_dir)
    files = {human_dir / "label_check_v2b_items.csv": label[["master_id", "original", "version_1", "version_2"]],
             key_dir / "label_check_v2b_key.csv": label[["master_id", "id", "type", label_col, "half", "kind_1", "kind_2"]]}
    rows = [realism_map]
    for helper, half in HELPER_HALF.items():
        h = helper_order(label, half, helper)
        swap = np.random.default_rng(helper).random(len(h)) < 0.5
        h = h.assign(version_A=np.where(swap, h["version_2"], h["version_1"]), version_B=np.where(swap, h["version_1"], h["version_2"]),
                     A=np.where(swap, h["kind_2"], h["kind_1"]), B=np.where(swap, h["kind_1"], h["kind_2"]))
        files[human_dir / "to_send" / f"helper{helper}" / f"helper{helper}_label_check.csv"] = h[
            ["item", "original", "version_A", "version_B"]].assign(same_meaning_A="", same_meaning_B="")
        rows.append(h[["item", "master_id", "A", "B"]].assign(helper=helper, test="label_check", half=half))
    files[key_dir / "helper_map_v2b.csv"] = pd.concat(rows, ignore_index=True)[["helper", "test", "half", "item", "master_id", "A", "B"]]
    existing = [str(p) for p in files if p.exists()]
    if existing:
        raise FileExistsError(f"not overwriting: {existing}")
    for path, df in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return list(files)
