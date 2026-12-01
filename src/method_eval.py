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
from src.robustness import free_gpu, predict_with_cache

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
                   n_boot=1000, seed=42, noise_seeds=NOISE_SEEDS):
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
      vs_reference: paired bootstrap of drop(model) - drop(reference) (negative = more robust)."""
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
        if reference is not None and m != reference:
            gap = d - boot[(reference, n, r)]
            gaps.append({"model": m, "reference": reference, "noise": n, "rate": r, "gap": gap.mean(),
                         "ci_low": np.percentile(gap, 2.5), "ci_high": np.percentile(gap, 97.5),
                         "share_more_robust": (gap < 0).mean()})
    return {"runs": runs, "summary": summary.round(4), "drops": pd.DataFrame(drops).round(4),
            "vs_reference": pd.DataFrame(gaps).round(4)}
