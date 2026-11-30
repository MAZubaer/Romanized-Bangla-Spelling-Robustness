"""Helpers for Section 8: predicting saved models on many test sets, emoji removal, fast scores.

Every model gets a predict function that takes a list of texts and returns 0/1 predictions.
predict_with_cache() remembers the prediction for every text it has seen, so a comment that is
the same in two test sets (e.g. an unchanged comment in a noisy set) is predicted only once and
always gets the same prediction. A "flip" can then only come from a change in the text.
"""

import gc
import re

import numpy as np
import torch

from src.bilstm import make_loader, predict, predict_proba
from src.preprocessing import tokenize
from src.xlmr import make_xlmr_loader, predict_proba_xlmr, predict_xlmr

# Same emoji ranges as Section 3, plus the invisible joiner / variation characters that come with emojis
EMOJI_PATTERN = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")


def remove_emojis(text):
    """Text without emojis, with spaces tidied up."""
    return " ".join(EMOJI_PATTERN.sub(" ", text).split())


def predict_with_cache(predict_fn, texts, cache):
    """Predictions for `texts`; only texts not yet in `cache` (dict text -> 0/1) are predicted."""
    new = list(dict.fromkeys(t for t in texts if t not in cache))
    if new:
        cache.update(zip(new, predict_fn(new)))
    return np.array([cache[t] for t in texts])


def tfidf_predictor(pipeline, proba=False):
    """proba=True returns the probability of 'hate' instead of the 0/1 label (same for the two below)."""
    if proba:
        return lambda texts: pipeline.predict_proba(texts)[:, 1]
    return lambda texts: pipeline.predict(texts)


def bilstm_predictor(model, lookup, max_len, batch_size, device, proba=False):
    def predict_fn(texts):
        tokens = [tokenize(t) for t in texts]
        loader = make_loader(tokens, np.zeros(len(texts), dtype=int), lookup, max_len, batch_size, shuffle=False)
        return predict_proba(model, loader, device) if proba else predict(model, loader, device)
    return predict_fn


def xlmr_predictor(model, tokenizer, max_len, batch_size, device, proba=False):
    """Texts are sorted by length first, so each batch needs little padding (faster), then put back in order."""
    def predict_fn(texts):
        order = np.argsort([len(t) for t in texts], kind="stable")
        loader = make_xlmr_loader([texts[i] for i in order], np.zeros(len(texts), dtype=int), tokenizer,
                                  max_len, batch_size, shuffle=False)
        out = np.empty(len(texts), dtype=float if proba else int)
        out[order] = predict_proba_xlmr(model, loader, device) if proba else predict_xlmr(model, loader, device)
        return out
    return predict_fn


def free_gpu():
    """Release GPU memory that Python no longer uses (objects first, then PyTorch's cache)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def label_line_ends(ax, curves, names):
    """Write each model's name just right of the end of its line, nudged apart so labels never overlap.
    curves: rows of one panel with columns model, rate, pct_words, f1_drop_mean."""
    ends = curves.sort_values("rate").groupby("model").tail(1).sort_values("f1_drop_mean")
    low, high = ax.get_ylim()
    gap = 0.06 * (high - low)
    label_y = []
    for y in ends["f1_drop_mean"]:
        label_y.append(max(y, label_y[-1] + gap) if label_y else y)
    for (_, row), y in zip(ends.iterrows(), label_y):
        ax.annotate(names[row["model"]], xy=(row["pct_words"], row["f1_drop_mean"]),
                    xytext=(row["pct_words"] + 1.5, y), va="center", fontsize=9, color="#333333")
    ax.set_xlim(right=ends["pct_words"].max() * 1.45)


def macro_f1_boot(y, pred, idx):
    """Macro-F1 on many resampled test sets at once. idx: (n_resamples, n) array of row numbers."""
    yb, pb = y[idx], pred[idx]
    tp = ((yb == 1) & (pb == 1)).sum(axis=1)
    fp = ((yb == 0) & (pb == 1)).sum(axis=1)
    fn = ((yb == 1) & (pb == 0)).sum(axis=1)
    tn = idx.shape[1] - tp - fp - fn
    f1_hate = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_non_hate = 2 * tn / np.maximum(2 * tn + fn + fp, 1)
    return (f1_hate + f1_non_hate) / 2
