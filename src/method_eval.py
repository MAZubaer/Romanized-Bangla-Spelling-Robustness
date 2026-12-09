"""Phase 2b shared evaluation: every model and robustness method is scored the same way on the
same test suite, so their results can be compared fairly.

Suite (all built once and loaded from data/processed/noisy/, 3 perturbation seeds each):
  random, attested, multi-change ("multi") and calibrated ("calib", "calib2") noise at 25% and 50%,
  targeted key-word noise and its matched control at 50% and 100%.
Rules noise is a weaker test and is not in the main suite. The calibrated sets are for testing
only: no method may train on them or on their generator.
"""

import numpy as np
import pandas as pd

from src.augment import bootstrap_drop, score_runs
from src.robustness import free_gpu, macro_f1_boot, predict_with_cache

SUITE = {"random": (25, 50), "attested": (25, 50), "multi": (25, 50), "calib": (25, 50), "calib2": (25, 50),
         "targeted": (50, 100), "control": (50, 100)}
NOISE_SEEDS = (42, 43, 44)
METRICS = ["macro_f1", "f1_drop", "recall_hate", "recall_drop", "precision_hate", "pred_hate_pct",
           "flip_rate", "flip_to_nonhate", "flip_to_hate"]


def load_suite(test_df, noisy_dir, suite=SUITE, seeds=NOISE_SEEDS):
    """{set name: DataFrame}: the clean test set first, then every noisy set of the suite
    (all in the same comment order)."""
    sets = {"clean": test_df}
    for noise, rates in suite.items():
        for rate in rates:
            for seed in seeds:
                sets[f"{noise}_{rate}_seed{seed}"] = pd.read_csv(noisy_dir / f"test_{noise}_{rate}_seed{seed}.csv",
                                                                 keep_default_na=False)
    assert all(df["id"].equals(test_df["id"]) for df in sets.values()), "noisy sets are not in test order"
    return sets


def suite_info(sets, n_words):
    """Noise type, rate, perturbation seed and % of words changed (from n_changed) for every set."""
    rows = []
    for name, df in sets.items():
        clean = name == "clean"
        rows.append({"set": name, "noise": "clean" if clean else name.split("_")[0],
                     "rate": 0 if clean else int(name.split("_")[1]), "pert_seed": 0 if clean else int(name[-2:]),
                     "matched": False, "pct_words": 0.0 if clean else 100 * df["n_changed"].sum() / n_words})
    return pd.DataFrame(rows)


def predict_suite(names, load_fn, sets, text_col, label_col, cache_path=None, proba=False):
    """Predictions (0/1, or P(hate) with proba=True) of every model seed in `names` on every set:
    one row per (set, comment), one column per model seed, no comment text. Each text is predicted
    once per model; columns already in cache_path are loaded, not predicted again.
    load_fn(name, proba) must return a predict function (it loads a saved model; it never trains)."""
    layout = pd.concat([pd.DataFrame({"set": s, "id": df["id"], "label": df[label_col]}) for s, df in sets.items()],
                       ignore_index=True)
    preds = layout
    if cache_path is not None and cache_path.exists():  # reuse cached rows; new sets get predicted below
        preds = layout.merge(pd.read_csv(cache_path), on=["set", "id", "label"], how="left")
    assert preds[["set", "id"]].equals(layout[["set", "id"]]), "cached predictions are in a different order"
    texts = np.array([t for df in sets.values() for t in df[text_col]], dtype=object)
    for name in names:
        missing = preds[name].isna().to_numpy() if name in preds else np.ones(len(preds), dtype=bool)
        if not missing.any():
            continue
        values = predict_with_cache(load_fn(name, proba), list(texts[missing]), {})
        if name not in preds:
            preds[name] = np.nan
        preds.loc[missing, name] = values.round(6) if proba else values
        free_gpu()
        if cache_path is not None:
            preds.to_csv(cache_path, index=False)
    if not proba:
        preds[names] = preds[names].astype(int)
    return preds


def evaluate_suite(preds, model_groups, info, reference=None, probs=None, thresholds=None,
                   n_boot=1000, seed=42, noise_seeds=NOISE_SEEDS, pairs=None):
    """Score every model on every set of the suite in the same way.

    preds: 0/1 predictions (columns set, id, label + one column per model seed).
    probs + thresholds: optional threshold matching; labels become probs > threshold
        ({model seed column: threshold}, 0.5 when missing) instead of preds.
    model_groups: {model name: [model seed columns]}; reference: one of these model names.
    Returns a dict of DataFrames:
      runs: one row per model seed and set (macro-F1, hate recall and precision, % predicted hate,
            flip rate and direction, drops from clean);
      summary: mean and std over model seeds and perturbation seeds, per model, noise and rate;
      drops: bootstrap 95% CI of each model's macro-F1 drop;
      vs_reference: paired bootstrap of drop(model) - drop(reference) (negative = more robust).
    pairs: optional list of (model, reference) pairs for vs_reference instead of every model vs `reference`."""
    if probs is not None:
        preds = probs[["set", "id", "label"]].copy()
        for cols in model_groups.values():
            for c in cols:
                preds[c] = (probs[c] > (thresholds or {}).get(c, 0.5)).astype(int)
    runs = score_runs(preds, info, model_groups)
    summary = (runs.groupby(["model", "noise", "rate"])
               .agg(runs=("macro_f1", "size"), pct_words=("pct_words", "mean"),
                    **{f"{m}_{s}": (m, s) for m in METRICS for s in ["mean", "std"]})
               .reset_index())

    y = preds.loc[preds["set"] == "clean", "label"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))
    by_set = dict(tuple(preds.groupby("set")))
    settings = info.loc[info["noise"] != "clean", ["noise", "rate"]].drop_duplicates().itertuples(index=False)
    settings = list(settings)
    boot = {(m, n, r): bootstrap_drop(y, by_set, cols, n, r, noise_seeds, idx)
            for m, cols in model_groups.items() for n, r in settings}
    drops, gaps = [], []
    for (m, n, r), d in boot.items():
        drops.append({"model": m, "noise": n, "rate": r, "drop": d.mean(),
                      "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    if pairs is None:
        pairs = [(m, reference) for m in model_groups if reference is not None and m != reference]
    for m, ref in pairs:
        for n, r in settings:
            gap = boot[(m, n, r)] - boot[(ref, n, r)]
            gaps.append({"model": m, "reference": ref, "noise": n, "rate": r, "gap": gap.mean(),
                         "ci_low": np.percentile(gap, 2.5), "ci_high": np.percentile(gap, 97.5),
                         "share_more_robust": (gap < 0).mean()})
    return {"runs": runs, "summary": summary.round(4), "drops": pd.DataFrame(drops).round(4),
            "vs_reference": pd.DataFrame(gaps).round(4)}


# ---------------------------------------------------------------- M0: ensembles of saved models
WEIGHTS = (0.3, 0.4, 0.5, 0.6, 0.7)
FAIR_NOISES = ("random", "attested", "multi", "calib2", "targeted")


def weighted_average(probs, part_a, part_b, w):
    """Ensemble P(hate) = w * mean(part_a columns) + (1 - w) * mean(part_b columns)."""
    return w * probs[list(part_a)].mean(axis=1) + (1 - w) * probs[list(part_b)].mean(axis=1)


def choose_weight(val_probs, y_val, pairings, weights=WEIGHTS):
    """Val macro-F1 (threshold 0.5) of every weight for every seed pairing [(part_a, part_b), ...].
    The chosen weight has the best mean val macro-F1 over the pairings (ties: closest to 0.5)."""
    rows = [{"weight": w, "pairing": i,
             "val_macro_f1": macro_f1_boot(y_val, (weighted_average(val_probs, a, b, w) > 0.5).to_numpy().astype(int),
                                           np.arange(len(y_val))[None, :])[0]}
            for w in weights for i, (a, b) in enumerate(pairings)]
    table = pd.DataFrame(rows).pivot(index="weight", columns="pairing", values="val_macro_f1")
    table["mean"] = table.mean(axis=1)
    best = table["mean"].max()
    chosen = min((w for w in table.index if np.isclose(table.loc[w, "mean"], best)), key=lambda w: abs(w - 0.5))
    return float(chosen), table


def clean_gaps(preds, model_groups, pairs, n_boot=1000, seed=42):
    """Clean-test macro-F1 of model minus reference (mean over model seeds), paired bootstrap 95% CI."""
    clean = preds[preds["set"] == "clean"]
    y = clean["label"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))
    f1 = {m: np.mean([macro_f1_boot(y, clean[c].to_numpy(), idx) for c in cols], axis=0)
          for m, cols in model_groups.items()}
    point = {m: np.mean([macro_f1_boot(y, clean[c].to_numpy(), np.arange(len(y))[None, :])[0] for c in cols])
             for m, cols in model_groups.items()}
    rows = []
    for m, ref in pairs:
        d = f1[m] - f1[ref]
        rows.append({"model": m, "reference": ref, "clean_f1": point[m], "clean_f1_ref": point[ref],
                     "clean_diff": point[m] - point[ref], "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5)})
    return pd.DataFrame(rows).round(4)


def best_member_gaps(gaps, drops, members, version_name):
    """For every noise setting, the gap of an ensemble version vs its BEST member there (the member with
    the smallest macro-F1 drop, the strictest comparison). version_name(member) gives the ensemble column
    group compared with that member (the same group for every member at threshold 0.5)."""
    d = drops[drops["model"].isin(members)]
    best = d.loc[d.groupby(["noise", "rate"])["drop"].idxmin(), ["noise", "rate", "model"]]
    rows = []
    for n, r, b in best.itertuples(index=False):
        g = gaps[(gaps["model"] == version_name(b)) & (gaps["reference"] == b) & (gaps["noise"] == n) & (gaps["rate"] == r)]
        rows.append(g.iloc[0].to_dict() | {"best_member": b})
    out = pd.DataFrame(rows)
    out["significant"] = out["ci_high"] < 0
    return out


def success_rule(best_gaps, clean_diff, fair=FAIR_NOISES, min_types=2, max_clean_loss=0.005):
    """Phase 2b success rule: significantly more robust than the best member (gap CI below 0 at either
    rate) on at least `min_types` fair noise types, and clean macro-F1 at most `max_clean_loss` lower
    than the best member's."""
    passed = [n for n in fair if best_gaps.loc[best_gaps["noise"] == n, "significant"].any()]
    return {"fair_types_significant": len(passed), "which": ", ".join(passed) or "none",
            "clean_diff": round(clean_diff, 4), "clean_ok": clean_diff >= -max_clean_loss,
            "works": len(passed) >= min_types and clean_diff >= -max_clean_loss}


def save_method_rows(path, rows, method):
    """Write the rows of one method into results/method_comparison.csv, keeping every other method's rows
    (the original models first)."""
    rows = rows.assign(method=method)[["method"] + [c for c in rows.columns if c != "method"]]
    if path.exists():
        old = pd.read_csv(path)
        rows = pd.concat([old[old["method"] != method], rows], ignore_index=True)
        rows = pd.concat([rows[rows["method"] == "original"], rows[rows["method"] != "original"]], ignore_index=True)
    rows.to_csv(path, index=False)
    return rows


# ---------------------------------------------------------------- Phase 3: comparing two noise types
def noise_vs_noise(preds, model_groups, comparisons, n_boot=1000, seed=42, noise_seeds=NOISE_SEEDS):
    """Paired bootstrap of drop(noise a) - drop(noise b) for the same model on the same resampled test sets,
    e.g. targeted key-word noise vs its matched control (positive = noise a costs more macro-F1).
    comparisons: list of (noise a, noise b, rate)."""
    y = preds.loc[preds["set"] == "clean", "label"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))
    by_set = dict(tuple(preds.groupby("set")))
    rows = []
    for m, cols in model_groups.items():
        for a, b, r in comparisons:
            d_a = bootstrap_drop(y, by_set, cols, a, r, noise_seeds, idx)
            d_b = bootstrap_drop(y, by_set, cols, b, r, noise_seeds, idx)
            gap = d_a - d_b
            rows.append({"model": m, "noise_a": a, "noise_b": b, "rate": r, "drop_a": d_a.mean(), "drop_b": d_b.mean(),
                         "gap": gap.mean(), "ci_low": np.percentile(gap, 2.5), "ci_high": np.percentile(gap, 97.5)})
    return pd.DataFrame(rows).round(4)


def matched_method_labels(probs, val_probs, methods, originals):
    """0/1 labels (P > 0.5) of every original and method column, plus a threshold-matched copy of every method
    column: its threshold gives, on val, the same share of positive predictions as the original run of the
    same seed (or the single original column), as in Phase 2b.
    methods: {method group: (original group, [method columns])}; originals: {original group: [columns]}.
    Returns (labels, groups with the "<method>_tm" groups added, thresholds table)."""
    from src.augment import matched_threshold

    tm = lambda c, g: c.replace(g, f"{g}_tm")
    cols = sum(originals.values(), []) + [c for _, mcols in methods.values() for c in mcols]
    labels = pd.concat([probs[["set", "id", "label"]], (probs[cols] > 0.5).astype(int)], axis=1)
    groups, extra, rows = dict(originals), {}, []
    for m, (orig, mcols) in methods.items():
        groups[m], groups[f"{m}_tm"] = mcols, [tm(c, m) for c in mcols]
        for i, c in enumerate(mcols):
            o = originals[orig][i] if len(originals[orig]) > 1 else originals[orig][0]
            target = (val_probs[o] > 0.5).mean()
            t = matched_threshold(val_probs[c], target)
            extra[tm(c, m)] = (probs[c] > t).astype(int)
            rows.append({"model": m, "column": c, "original": o, "threshold": t, "val_pos_pct": 100 * (val_probs[c] > 0.5).mean(),
                         "val_pos_pct_original": 100 * target})
    return pd.concat([labels, pd.DataFrame(extra)], axis=1), groups, pd.DataFrame(rows).round(4)


def method_success(vs_reference, clean, pairs, fair, weaker=()):
    """Success rule for every (model, reference) pair: significantly more robust (gap CI below 0) on >= 2 of
    the `fair` noise types and clean macro-F1 not lower by more than 0.005; also lists the weaker tests
    where it is significant and the fair types where it is significantly LESS robust."""
    vs = vs_reference.assign(significant=lambda d: d["ci_high"] < 0, worse=lambda d: d["ci_low"] > 0)
    rows = []
    for m, ref in pairs:
        g = vs[(vs["model"] == m) & (vs["reference"] == ref)]
        diff = clean.loc[(clean["model"] == m) & (clean["reference"] == ref), "clean_diff"].iloc[0]
        rows.append({"model": m, "reference": ref, "version": "threshold matched" if m.endswith("_tm") else "threshold 0.5",
                     **success_rule(g, diff, fair=fair),
                     "weaker_tests_significant": ", ".join(n for n in weaker if g.loc[g["noise"] == n, "significant"].any()) or "none",
                     "fair_types_worse": ", ".join(n for n in fair if g.loc[g["noise"] == n, "worse"].any()) or "none"})
    return pd.DataFrame(rows)


def recall_drop_gaps(preds, model_groups, pairs, settings, n_boot=1000, seed=42, noise_seeds=NOISE_SEEDS, paired=True):
    """Paired bootstrap of hate-recall drop(model) - hate-recall drop(reference) (negative = the model loses less
    hate recall under noise). Model seed i is paired with reference seed i (same model seed); every run uses the
    same resampled test sets; mean over model seeds and perturbation seeds.
    settings: list of (noise, rate). Also returns each seed's point gap.
    paired=False: groups with different numbers of runs (e.g. one LLM vs 3 XLM-R seeds): mean drop of the model's
    runs minus mean drop of the reference's runs, on the same resampled test sets (no per-seed gaps)."""
    y = preds.loc[preds["set"] == "clean", "label"].to_numpy()
    full = np.arange(len(y))[None, :]
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))
    by_set = dict(tuple(preds.groupby("set")))

    def recall(pred, rows):
        hate = y[rows] == 1
        return ((pred[rows] == 1) & hate).sum(axis=1) / hate.sum(axis=1)

    def drop(col, noise, rate, rows):
        clean = recall(by_set["clean"][col].to_numpy(), rows)
        return np.mean([clean - recall(by_set[f"{noise}_{rate}_seed{p}"][col].to_numpy(), rows) for p in noise_seeds], axis=0)

    rows_out = []
    for m, ref in pairs:
        cols, ref_cols = model_groups[m], model_groups[ref]
        if paired:
            assert [c[-2:] for c in cols] == [c[-2:] for c in ref_cols], "model seeds are not paired"
        for n, r in settings:
            mean_drop = lambda cs, rows: np.mean([drop(c, n, r, rows) for c in cs], axis=0)
            if paired:
                gap = np.mean([drop(c, n, r, idx) - drop(o, n, r, idx) for c, o in zip(cols, ref_cols)], axis=0)
                point = {f"gap_{c[-6:]}": (drop(c, n, r, full) - drop(o, n, r, full))[0] for c, o in zip(cols, ref_cols)}
            else:
                gap, point = mean_drop(cols, idx) - mean_drop(ref_cols, idx), {}
            rows_out.append({"model": m, "reference": ref, "noise": n, "rate": r,
                             "recall_drop_model": mean_drop(cols, full)[0], "recall_drop_reference": mean_drop(ref_cols, full)[0],
                             "gap": (mean_drop(cols, full) - mean_drop(ref_cols, full))[0], "ci_low": np.percentile(gap, 2.5),
                             "ci_high": np.percentile(gap, 97.5), **point})
    out = pd.DataFrame(rows_out)
    out["significant"], out["worse"] = out["ci_high"] < 0, out["ci_low"] > 0
    return out.round(4)
