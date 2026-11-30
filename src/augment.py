"""Section 9: training with re-spelled copies (augmentation), and original-vs-augmented comparison.

The augmented train set = every original train comment + one re-spelled copy of each comment
(Dakshina rules noise). Copies that came out identical to the original are left out.
Val and test are never changed.
"""

import numpy as np
import pandas as pd

from src.metrics import evaluate
from src.perturb import perturb_dataset
from src.robustness import macro_f1_boot


def augment_train(train_df, text_col, rules, skip_words, rate=0.25, seed=1000):
    """Originals (copy = 0) followed by the re-spelled copies that differ from their original (copy = 1)."""
    noisy, _ = perturb_dataset(train_df, text_col, rate, seed, "rules", rules=rules, skip_words=skip_words)
    copies = noisy[noisy[text_col] != train_df[text_col]].assign(copy=1)
    originals = train_df.assign(copy=0, n_changed=0)
    return pd.concat([originals, copies], ignore_index=True)


def aug_path(model_dir, name):
    """Save path for an augmented model. Only names starting with 'aug_' are allowed, so an
    original model can never be overwritten by mistake."""
    if not name.startswith("aug_"):
        raise ValueError(f"augmented models must be named aug_*, got {name!r}")
    return model_dir / name


def score_runs(preds, set_info, model_groups):
    """Scores of every model seed on every test set, as in Section 8.
    preds: columns set, id, label and one 0/1 column per model seed (rows in the same id order per set).
    Returns one row per (set, model seed) with macro_f1, recall_hate, flip_rate and the drops from clean."""
    clean = preds[preds["set"] == "clean"]
    rows = []
    for name_set, g in preds.groupby("set", sort=False):
        for group, names in model_groups.items():
            for name in names:
                if name not in preds:
                    continue
                scores = evaluate(g["label"], g[name])
                before, after = clean[name].to_numpy(), g[name].to_numpy()
                rows.append({"set": name_set, "model": group,
                             "model_seed": int(name.split("seed")[1]) if "seed" in name else 0,
                             "macro_f1": scores["macro_f1"], "recall_hate": scores["recall_hate"],
                             "precision_hate": scores["precision_hate"],
                             "pred_hate_pct": 100 * after.mean(),
                             "flip_rate": 100 * (after != before).mean(),
                             "flip_to_nonhate": 100 * ((before == 1) & (after == 0)).mean(),
                             "flip_to_hate": 100 * ((before == 0) & (after == 1)).mean()})
    runs = pd.DataFrame(rows).merge(set_info, on="set")
    base = runs[runs["set"] == "clean"].set_index(["model", "model_seed"])[["macro_f1", "recall_hate"]]
    runs = runs.join(base, on=["model", "model_seed"], rsuffix="_clean")
    runs["f1_drop"] = runs["macro_f1_clean"] - runs["macro_f1"]
    runs["recall_drop"] = runs["recall_hate_clean"] - runs["recall_hate"]
    return runs


def compare_versions(runs_orig, runs_aug, rates=(25, 50), labels=("original", "augmented"), unfair=("rules",)):
    """Long table: model x version (labels[0] / labels[1]) x noise x rate, mean and std over the
    model seeds and perturbation seeds. Only models that appear in runs_aug are kept.
    Noise types in `unfair` are flagged fair_test = False: rules for augmentation (same generator),
    attested for normalization (same pairs as the mapping)."""
    both = pd.concat([runs_orig.assign(version=labels[0]), runs_aug.assign(version=labels[1])])
    both = both[both["model"].isin(runs_aug["model"].unique()) & ~both["matched"]]
    both = both[(both["noise"] == "clean") | both["rate"].isin(rates)]
    metrics = ["macro_f1", "f1_drop", "recall_hate", "recall_drop", "precision_hate", "pred_hate_pct",
               "flip_rate", "flip_to_nonhate", "flip_to_hate"]
    table = (both.groupby(["model", "version", "noise", "rate"])
             .agg(runs=("macro_f1", "size"), **{f"{m}_{s}": (m, s) for m in metrics for s in ["mean", "std"]})
             .reset_index())
    table["fair_test"] = ~table["noise"].isin(unfair)
    return table


def comparison_tables(comparison, names, digits=3, fair=("attested", "random"), noise_names=None, rates=(25, 50)):
    """'mean ± std' tables from compare_versions(): clean scores, drops on the noise types in `fair`,
    precision and flips on the same noise types, and rules noise alone. noise_names renames noise
    types in the column headers (e.g. to mark which ones are fair tests)."""
    def wide(noises, metrics, rates):
        part = comparison[comparison["noise"].isin(noises) & comparison["rate"].isin(rates)].copy()
        part["model"] = part["model"].map(names)
        part["noise"] = part["noise"].replace(noise_names or {})
        if part.empty:
            return pd.DataFrame()
        tables = {}
        for metric, label in metrics.items():
            fmt = f"{{:.{1 if 'flip' in metric or 'pct' in metric else digits}f}}".format
            part["value"] = part[f"{metric}_mean"].map(fmt) + " ± " + part[f"{metric}_std"].fillna(0).map(fmt)
            tables[label] = part.pivot(index=["model", "version"], columns=["noise", "rate"], values="value")
        return pd.concat(tables, axis=1)

    fair, rates = list(fair), list(rates)
    return {
        "clean": wide(["clean"], {"macro_f1": "macro-F1", "precision_hate": "hate precision",
                                  "recall_hate": "hate recall", "pred_hate_pct": "% predicted hate"}, [0]),
        "drops": wide(fair, {"f1_drop": "macro-F1 drop", "recall_drop": "hate recall drop"}, rates),
        "precision_flips": wide(fair, {"precision_hate": "hate precision", "flip_rate": "flip %",
                                       "flip_to_nonhate": "flip hate->non %", "flip_to_hate": "flip non->hate %"}, rates),
        "rules_not_fair": wide(["rules"], {"f1_drop": "macro-F1 drop", "recall_drop": "hate recall drop"}, rates),
    }


def matched_threshold(p_val, target_rate):
    """Threshold t on val probabilities such that the share of p > t equals target_rate
    (as closely as the val set allows). Used to give an augmented model the same share of
    'hate' predictions on val as its original model."""
    k = int(round(target_rate * len(p_val)))
    ordered = np.sort(np.asarray(p_val))[::-1]
    return float(ordered[k]) if k < len(ordered) else 0.0


def bootstrap_drop(y, by_set, names, noise, rate, noise_seeds, idx):
    """Macro-F1 drop (clean - noisy) on each resampled test set, mean over the model seeds in
    `names` and the perturbation seeds. by_set: {set name: DataFrame of predictions in id order}."""
    drops = [macro_f1_boot(y, by_set["clean"][n].to_numpy(), idx)
             - macro_f1_boot(y, by_set[f"{noise}_{rate}_seed{p}"][n].to_numpy(), idx)
             for n in names for p in noise_seeds]
    return np.mean(drops, axis=0)


def bootstrap_gain(y, by_set_orig, by_set_aug, names_orig, names_aug, noise, rate, noise_seeds, idx):
    """Paired bootstrap of gain = drop(original) - drop(augmented) on the same resampled test sets.
    A positive gain means augmentation made the model more robust."""
    return (bootstrap_drop(y, by_set_orig, names_orig, noise, rate, noise_seeds, idx)
            - bootstrap_drop(y, by_set_aug, names_aug, noise, rate, noise_seeds, idx))
