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
                rows.append({"set": name_set, "model": group,
                             "model_seed": int(name.split("seed")[1]) if "seed" in name else 0,
                             "macro_f1": scores["macro_f1"], "recall_hate": scores["recall_hate"],
                             "precision_hate": scores["precision_hate"],
                             "pred_hate_pct": 100 * g[name].mean(),
                             "flip_rate": 100 * (g[name].to_numpy() != clean[name].to_numpy()).mean()})
    runs = pd.DataFrame(rows).merge(set_info, on="set")
    base = runs[runs["set"] == "clean"].set_index(["model", "model_seed"])[["macro_f1", "recall_hate"]]
    runs = runs.join(base, on=["model", "model_seed"], rsuffix="_clean")
    runs["f1_drop"] = runs["macro_f1_clean"] - runs["macro_f1"]
    runs["recall_drop"] = runs["recall_hate_clean"] - runs["recall_hate"]
    return runs


def compare_versions(runs_orig, runs_aug, rates=(25, 50)):
    """Long table: model x version (original / augmented) x noise x rate, mean and std over the
    model seeds and perturbation seeds. Only models that have an augmented version are kept.
    Rules noise is flagged fair_test = False (the augmentation used the same generator)."""
    both = pd.concat([runs_orig.assign(version="original"), runs_aug.assign(version="augmented")])
    both = both[both["model"].isin(runs_aug["model"].unique()) & ~both["matched"]]
    both = both[(both["noise"] == "clean") | both["rate"].isin(rates)]
    metrics = ["macro_f1", "f1_drop", "recall_hate", "recall_drop", "precision_hate", "pred_hate_pct", "flip_rate"]
    table = (both.groupby(["model", "version", "noise", "rate"])
             .agg(runs=("macro_f1", "size"), **{f"{m}_{s}": (m, s) for m in metrics for s in ["mean", "std"]})
             .reset_index())
    table["fair_test"] = table["noise"] != "rules"
    return table


def bootstrap_gain(y, by_set_orig, by_set_aug, names_orig, names_aug, noise, rate, noise_seeds, idx):
    """Paired bootstrap of gain = drop(original) - drop(augmented) on the same resampled test sets.
    by_set_*: {set name: DataFrame of predictions in id order}. Each drop is the mean over the
    model seeds and perturbation seeds. A positive gain means augmentation made the model more robust."""
    def mean_drop(by_set, names):
        drops = [macro_f1_boot(y, by_set["clean"][n].to_numpy(), idx)
                 - macro_f1_boot(y, by_set[f"{noise}_{rate}_seed{p}"][n].to_numpy(), idx)
                 for n in names for p in noise_seeds]
        return np.mean(drops, axis=0)
    return mean_drop(by_set_orig, names_orig) - mean_drop(by_set_aug, names_aug)
