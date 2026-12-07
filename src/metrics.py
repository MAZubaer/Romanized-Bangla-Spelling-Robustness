"""Evaluation helpers shared by every model, so all models are scored the same way."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

CLASS_LABELS = ["non-hate", "hate"]


def evaluate(y_true, y_pred):
    """Return the scores we report for every model, as a dict.

    macro_f1 is the main metric: the average of the F1 for each class, so the
    smaller hate class counts as much as the non-hate class.
    tn/fp/fn/tp are the four cells of the confusion matrix (hate = positive).
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_non_hate": round(f1_score(y_true, y_pred, pos_label=0, zero_division=0), 4),
        "f1_hate": round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "precision_hate": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall_hate": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def plot_confusion_matrix(y_true, y_pred, ax=None, title=""):
    """Heatmap of the confusion matrix. Each cell shows the count and the % of its true class."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    row_pct = 100 * cm / cm.sum(axis=1, keepdims=True)
    annot = np.array([[f"{cm[i, j]}\n({row_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues", cbar=False,
                xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS, ax=ax)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    return ax


def score_probabilities(y_true, p, threshold=0.5):
    """evaluate() at a decision threshold (label 1 if p > threshold), plus scores that need no threshold:
    ROC-AUC and PR-AUC (average precision) of the positive class, weighted F1 and % predicted positive."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_true, p = np.asarray(y_true), np.asarray(p)
    pred = (p > threshold).astype(int)
    return {**evaluate(y_true, pred), "weighted_f1": round(f1_score(y_true, pred, average="weighted", zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y_true, p), 4), "pr_auc": round(average_precision_score(y_true, p), 4),
            "pred_pos_pct": round(100 * pred.mean(), 2)}
