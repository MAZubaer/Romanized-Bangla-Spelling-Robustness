"""Paper figures (step 13). Built only from saved results tables in results/; every figure also saves the
numbers it plots as a CSV table (results/paper_fig*.csv). One style for all figures.

Colors: one blue for single-series plots (rows are named on the axis); in the drop-vs-words figure the
average noise types are blue with different markers, key words orange and the matched control aqua
(the three validated categorical slots; key words and control are also labelled in text).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

NAMES = {"tfidf_word": "Word TF-IDF", "tfidf_char": "Char TF-IDF", "bilstm_fasttext": "BiLSTM + FastText",
         "xlmr_base": "XLM-R", "tlit_base": "tlit (Romanized XLM-R)", "hatebert_base": "HateBERT",
         "llm_qwen3_4b": "Qwen3-4B (zero-shot)", "llm_gemma4_e4b": "Gemma 4 E4B (zero-shot)"}
MODEL_ORDER = ["tfidf_word", "tfidf_char", "bilstm_fasttext", "xlmr_base", "tlit_base", "hatebert_base",
               "llm_qwen3_4b", "llm_gemma4_e4b"]


def paper_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
        "axes.edgecolor": INK2, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": SURFACE})


def _dot_whisker(ax, y, est, lo, hi, color=BLUE, filled=None):
    """Point estimates with 95% CIs; hollow markers where the CI includes 0 (if `filled` is given)."""
    filled = np.ones(len(y), dtype=bool) if filled is None else np.asarray(filled)
    ax.hlines(y, lo, hi, color=color, linewidth=1.4, zorder=2)
    ax.scatter(np.asarray(est)[filled], np.asarray(y)[filled], s=34, color=color, edgecolor=SURFACE, linewidth=1.0, zorder=3)
    ax.scatter(np.asarray(est)[~filled], np.asarray(y)[~filled], s=34, facecolor=SURFACE, edgecolor=color, linewidth=1.4, zorder=3)
    ax.axvline(0, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    ax.grid(axis="y", visible=False)


# ---------------------------------------------------------------- figure 1: key words vs matched control
def keyword_control_table(rdir):
    """Extra macro-F1 drop of key-word re-spelling over the matched control at 100% [95% CI], with hate (offensive)
    recall drops, for BanTH (full test), TB-OLID and the 500-comment BanTH subset of step 12."""
    rdir = Path(rdir)
    rows = []
    ban = pd.read_csv(rdir / "targeted_vs_control_bootstrap.csv")
    ban = ban[ban["rate"] == 100].assign(model=lambda d: d["model"].map(
        {"Word TF-IDF": "tfidf_word", "Char TF-IDF": "tfidf_char", "BiLSTM + FastText": "bilstm_fasttext", "XLM-R": "xlmr_base"}))
    orig = pd.read_csv(rdir / "method_comparison.csv").query("method == 'original' and rate == 100")
    rec = orig.pivot_table(index="model", columns="noise", values="recall_drop_mean")
    for r in ban.itertuples():
        rows.append({"panel": "BanTH (full test, 3,735 comments)", "model": r.model, "gap": r.extra_drop, "ci_low": r.ci_low,
                     "ci_high": r.ci_high, "recall_drop_keywords": rec.loc[r.model, "targeted"], "recall_drop_control": rec.loc[r.model, "control"]})
    s11 = pd.read_csv(rdir / "step11_banth_targeted_vs_control.csv").query("rate == 100 and model in ['tlit_base', 'hatebert_base']")
    for r in s11.itertuples():
        rows.append({"panel": "BanTH (full test, 3,735 comments)", "model": r.model, "gap": r.gap, "ci_low": r.ci_low, "ci_high": r.ci_high,
                     "recall_drop_keywords": r.recall_drop_a, "recall_drop_control": r.recall_drop_b})
    tb = pd.concat([pd.read_csv(rdir / "tbolid_targeted_vs_control.csv"),
                    pd.read_csv(rdir / "step11_tbolid_targeted_vs_control.csv").query("model in ['tbolid_tlit_base', 'tbolid_hatebert_base']")])
    tb = tb.query("rate == 100 and noise_a == 'targeted'").drop_duplicates("model")
    for r in tb.itertuples():
        m = r.model.removeprefix("tbolid_")
        if m in NAMES:
            rows.append({"panel": "TB-OLID (test, 1,000 comments)", "model": m, "gap": r.gap, "ci_low": r.ci_low, "ci_high": r.ci_high,
                         "recall_drop_keywords": r.recall_drop_a, "recall_drop_control": r.recall_drop_b})
    s12 = pd.read_csv(rdir / "step12_targeted_vs_control.csv")
    for r in s12[s12["model"].isin(NAMES)].itertuples():
        rows.append({"panel": "BanTH subset (500 comments), zero-shot LLMs", "model": r.model, "gap": r.gap, "ci_low": r.ci_low,
                     "ci_high": r.ci_high, "recall_drop_keywords": r.recall_drop_targeted, "recall_drop_control": r.recall_drop_control})
    out = pd.DataFrame(rows)
    out["order"] = out["model"].map(MODEL_ORDER.index)
    return out.sort_values(["panel", "order"], key=lambda c: c.map(
        {"BanTH (full test, 3,735 comments)": 0, "TB-OLID (test, 1,000 comments)": 1, "BanTH subset (500 comments), zero-shot LLMs": 2})
        if c.name == "panel" else c).drop(columns="order").reset_index(drop=True)


def fig_keyword_control(table, path):
    paper_style()
    panels = list(dict.fromkeys(table["panel"]))
    heights = [table["panel"].eq(p).sum() for p in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.6, 0.36 * sum(heights) + 1.9), sharex=True,
                             gridspec_kw={"height_ratios": heights, "hspace": 0.45})
    for ax, p in zip(axes, panels):
        d = table[table["panel"] == p].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        _dot_whisker(ax, y, d["gap"], d["ci_low"], d["ci_high"])
        ax.set_yticks(y, [NAMES[m] for m in d["model"]])
        ax.set_title(p, loc="left")
        ax.set_ylim(-0.6, len(d) - 0.4)
        recall = "offensive" if p.startswith("TB-OLID") else "hate"
        ax.text(1.02, 1.0, f"{recall} recall drop\nkey words / control", transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
        for yi, (a, b) in zip(y, zip(d["recall_drop_keywords"], d["recall_drop_control"])):
            fmt3 = lambda v: f"{v:.3f}".replace("-0.000", "0.000")
            ax.text(1.02, yi, f"{fmt3(a)} / {fmt3(b)}", transform=ax.get_yaxis_transform(), fontsize=8, color=INK, va="center")
    axes[-1].set_xlabel("Extra macro-F1 drop: key-word re-spelling minus matched control, 100% [95% CI]\n(positive = key words cost more)")
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2: drop vs share of words changed
NOISE_STYLE = {"random": ("Random", BLUE, "o"), "attested": ("Attested (real spellings)", BLUE, "s"),
               "multi": ("Multi-change", BLUE, "^"), "calib2": ("Calibrated (calib2)", BLUE, "D"),
               "targeted": ("Key words", ORANGE, "o"), "control": ("Matched control", AQUA, "o")}


def drop_vs_words_table(rdir):
    d = pd.read_csv(Path(rdir) / "method_comparison.csv").query("method == 'original' and noise in @NOISE_STYLE")
    return d[["model", "noise", "rate", "pct_words", "f1_drop_mean", "recall_drop_mean", "flip_rate_mean"]].sort_values(
        ["model", "noise", "rate"]).reset_index(drop=True)


def fig_drop_vs_words(table, path):
    paper_style()
    models = ["tfidf_word", "tfidf_char", "bilstm_fasttext", "xlmr_base"]
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.2), sharex=True, sharey="row")
    for col, m in enumerate(models):
        for row, (metric, label) in enumerate([("f1_drop_mean", "Macro-F1 drop"), ("recall_drop_mean", "Hate recall drop")]):
            ax = axes[row, col]
            for noise, (name, color, marker) in NOISE_STYLE.items():
                d = table[(table["model"] == m) & (table["noise"] == noise)].sort_values("pct_words")
                ax.plot(d["pct_words"], d[metric], color=color, linewidth=1.4, marker=marker, markersize=5.5,
                        markeredgecolor=SURFACE, markeredgewidth=0.8, label=name, zorder=3 if noise in ("targeted", "control") else 2)
                if col == 0 and noise in ("targeted", "control"):
                    last = d.iloc[-1]
                    ax.annotate("key words" if noise == "targeted" else "control", (last["pct_words"], last[metric]),
                                xytext=(6, 0), textcoords="offset points", fontsize=8, color=INK2, va="center")
            ax.set_xlim(0, 50)
            ax.set_ylim(bottom=min(0.0, table[metric].min()) - 0.004)
            if row == 0:
                ax.set_title(NAMES[m])
            if col == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("Words changed (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- figure 3: Phase 2b methods
METHOD_ROWS = [  # (group, label, clean file, gap file, method column, reference)
    ("M0 ensemble", "char TF-IDF + XLM-R", "m0_clean.csv", "m0_vs_best_member.csv", "ens_char_xlmr", None),
    ("M0 ensemble", "all four models", "m0_clean.csv", "m0_vs_best_member.csv", "ens_all4", None),
    ("M1 phonetic key (K2)", "word TF-IDF", "m1_clean.csv", "m1_vs_original.csv", "key_tfidf_word_K2", "tfidf_word"),
    ("M1 phonetic key (K2)", "char TF-IDF", "m1_clean.csv", "m1_vs_original.csv", "key_tfidf_char_K2", "tfidf_char"),
    ("M1 phonetic key (K2)", "BiLSTM", "m1_clean.csv", "m1_vs_original.csv", "key_bilstm_fasttext_K2", "bilstm_fasttext"),
    ("M1 phonetic key (K2)", "XLM-R", "m1_xlmr_clean.csv", "m1_xlmr_vs_original.csv", "key_xlmr_base_K2", "xlmr_base"),
    ("M4 consistency", "BiLSTM", "m4_bilstm_clean.csv", "m4_bilstm_vs_reference.csv", "cons_bilstm_fasttext_l0.5", "bilstm_fasttext"),
    ("M4 consistency", "XLM-R", "m4_xlmr_clean.csv", "m4_xlmr_vs_reference.csv", "cons_xlmr_base_l1", "xlmr_base"),
    ("M10 phonetic consistency", "XLM-R", "m10_xlmr_clean.csv", "m10_xlmr_vs_reference.csv", "pcons_xlmr_base_l1", "xlmr_base"),
    ("M10 ablation (no consistency term)", "XLM-R", "m10_ablation_clean.csv", "m10_ablation_vs_reference.csv", "pcons0_xlmr_base", "xlmr_base"),
    ("Augmentation (post-hoc)", "word TF-IDF", "posthoc_aug_clean.csv", "posthoc_aug_vs_original.csv", "aug_tfidf_word", "tfidf_word"),
    ("Augmentation (post-hoc)", "char TF-IDF", "posthoc_aug_clean.csv", "posthoc_aug_vs_original.csv", "aug_tfidf_char", "tfidf_char"),
    ("Augmentation (post-hoc)", "BiLSTM", "posthoc_aug_clean.csv", "posthoc_aug_vs_original.csv", "aug_bilstm_fasttext", "bilstm_fasttext"),
    ("Augmentation (post-hoc)", "XLM-R", "posthoc_aug_clean.csv", "posthoc_aug_vs_original.csv", "aug_xlmr_base", "xlmr_base"),
]
METHOD_SETTINGS = [("random", 50, "Random 50%"), ("attested", 50, "Attested 50%"), ("targeted", 100, "Key words 100%")]


def method_summary_table(rdir):
    """Clean macro-F1 change and robustness gain (drop of the original minus drop of the method; M0: of its best
    member) [95% CI] at threshold 0.5, for every Phase 2b method row (M5 excluded: failed on val, one seed)."""
    rdir = Path(rdir)
    rows = []
    for group, label, cfile, gfile, col, ref in METHOD_ROWS:
        c = pd.read_csv(rdir / cfile)
        c = c[(c["model"] == col) & ((c["reference"] == ref) if ref else True)].iloc[0]
        g = pd.read_csv(rdir / gfile)
        g = g[(g["model"] == col) & ((g["reference"] == ref) if ref else True)]
        row = {"method": group, "model": label, "column": col, "reference": ref or "best member per setting",
               "clean_change": c["clean_diff"], "clean_ci_low": c["ci_low"], "clean_ci_high": c["ci_high"]}
        for noise, rate, _ in METHOD_SETTINGS:
            s = g[(g["noise"] == noise) & (g["rate"] == rate)].iloc[0]
            row |= {f"gain_{noise}_{rate}": -s["gap"], f"gain_{noise}_{rate}_ci_low": -s["ci_high"], f"gain_{noise}_{rate}_ci_high": -s["ci_low"]}
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def fig_method_summary(table, path):
    paper_style()
    panels = [("clean_change", "Clean macro-F1 change")] + [(f"gain_{n}_{r}", f"Robustness gain\n{t}") for n, r, t in METHOD_SETTINGS]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 5.6), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(table))[::-1]
    for ax, (col, title) in zip(axes, panels):
        lo, hi = (table["clean_ci_low"], table["clean_ci_high"]) if col == "clean_change" else (table[f"{col}_ci_low"], table[f"{col}_ci_high"])
        _dot_whisker(ax, y, table[col], lo, hi, filled=(lo > 0) | (hi < 0))
        ax.set_title(title, loc="left")
        ax.set_xlim(-0.05, 0.05)
        ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04])
        for b in np.where(table["method"].ne(table["method"].shift()))[0][1:]:
            ax.axhline(y[b] + 0.5, color=GRID, linewidth=0.9)
    axes[0].set_yticks(y, [f"{m}: {d}" for m, d in zip(table["method"], table["model"])])
    axes[0].set_ylim(-0.6, len(table) - 0.4)
    fig.text(0.5, -0.04, "Change vs the original model [95% CI], threshold 0.5 (positive = better; filled = CI excludes 0).\n"
             "Robustness gain = macro-F1 drop of the original minus that of the method (M0: vs its best member per setting).",
             ha="center", fontsize=7.5, color=INK2)
    fig.savefig(path)
    plt.close(fig)
