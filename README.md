# Robustness of Romanized Bangla Hate Speech Classification to Spelling Variation

We train hate speech classifiers for Romanized Bangla (Bangla written in English letters) and
measure how much their performance drops when words are spelled differently
(e.g. *bhalo* -> *valo* -> *vlo*).

- **Data:** BanTH (Haider et al., Findings of NAACL 2025), official train/val/test split.
  Spelling rules come from the Bengali part of Google's Dakshina lexicon.
- **Models:** word TF-IDF + LR, character TF-IDF + LR, BiLSTM + FastText (our model),
  XLM-RoBERTa base (reference).
- **Main metric:** macro-F1.

## Run order

1. `notebooks/01_model_building.ipynb`: Sections 1-6 (data, cleaning, the four models,
   model comparison). Run this first: it writes the cleaned splits to `data/processed/`
   and the models to `models/`.
2. `notebooks/02_spelling_robustness.ipynb`: Sections 7-8 (spelling rules, noisy test
   sets, robustness measurement). It reads everything it needs from disk.
3. `notebooks/03_improvement.ipynb`: Section 9 (training with re-spelled copies of the
   train comments, then the same robustness measurement). It reads everything it needs
   from disk and saves its new models as `models/aug_*`.

Run them in the order 01 -> 02 -> 03. Saved models and noisy test sets are loaded if they
exist, so re-running is fast and nothing is retrained. `notebooks/projectntb1.ipynb` is our
sandbox for trying new work.

## Setup

- Python 3.13 with PyTorch (CUDA), transformers, scikit-learn, gensim, pandas, matplotlib,
  seaborn and nltk (Brown corpus).
- Put BanTH (Hugging Face `aplycaebous/BanTH`) in `data/raw/BanTH/` and the Dakshina
  Bengali lexicons in `data/raw/dakshina/`. `data/` and `models/` are not in Git.

## Folders

```
data/raw/         original downloads, never modified
data/processed/   cleaned splits; noisy test sets in data/processed/noisy/
notebooks/        01_model_building, 02_spelling_robustness, 03_improvement, projectntb1 (sandbox)
src/              shared code: config, preprocessing, perturb, robustness, augment, metrics, bilstm, xlmr
results/          result tables (CSV) and figures (PNG)
models/           saved model weights
```
