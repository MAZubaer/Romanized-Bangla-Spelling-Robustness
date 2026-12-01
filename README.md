# Robustness of Romanized Bangla Hate Speech Classification to Spelling Variation

We train hate speech classifiers for Romanized Bangla (Bangla written in English letters) and
measure how much their performance drops when words are spelled differently
(e.g. *bhalo* -> *valo* -> *vlo*).

- **Data:** BanTH (Haider et al., Findings of NAACL 2025), official train/val/test split.
  Spelling rules come from the Bengali part of Google's Dakshina lexicon.
- **Models:** word TF-IDF + LR, character TF-IDF + LR, BiLSTM + FastText (our model),
  XLM-RoBERTa base (reference).
- **Main metric:** macro-F1.

## Main results

- **Clean test (Section 6):** character TF-IDF and XLM-R tie for best macro-F1 (0.770, 95% CI
  about 0.756-0.783); our BiLSTM + FastText reaches 0.754 ± 0.005 and word TF-IDF 0.746.
- **Spelling variation mostly costs hate recall (Section 8):** with 50% of words re-spelled,
  hate recall falls by 0.05-0.13 and 9-15% of predictions flip (macro-F1 -0.02 to -0.05).
  Word TF-IDF is the most fragile; character TF-IDF and the BiLSTM are the most robust.
- **Which model is most robust depends on how realistic the noise is (Sections 8, 11, 12):**
  XLM-R loses more than the BiLSTM only under gentle single-change noise; under realistic
  multi-change noise and under key-word noise they tie. Character TF-IDF is the most robust
  under key-word noise, and word TF-IDF is always the least robust.
- **Improvement (Section 9):** training with re-spelled copies helps mainly on the noise it was
  generated from; on the fair tests the gains are small (at most 0.010 macro-F1 drop) and
  model-specific, and the BiLSTM and XLM-R shift toward predicting "hate" (lower precision).
  Test-time normalization to common spellings leaves clean scores unchanged but gives no
  significant gain on random or rules noise, because it only fixes spellings seen in training.

## Run order

1. `notebooks/01_model_building.ipynb`: Sections 1-6 (data, cleaning, the four models,
   model comparison). Run this first: it writes the cleaned splits to `data/processed/`
   and the models to `models/`.
2. `notebooks/02_spelling_robustness.ipynb`: Sections 7-8 (spelling rules, noisy test
   sets, robustness measurement). It reads everything it needs from disk.
3. `notebooks/03_improvement.ipynb`: Section 9 (training with re-spelled copies of the
   train comments, and test-time spelling normalization, each followed by the same
   robustness measurement). It reads everything it needs from disk and saves its new
   models as `models/aug_*`.
4. `notebooks/04_noise_extensions.ipynb`: Sections 10-13 (noise diagnosis, multi-change
   noise, targeted key-word noise, Dakshina vs BanTH romanization habits).
5. `notebooks/05_robustness_methods.ipynb`: Section 14 onward (calibrated test sets, the
   shared evaluation in `src/method_eval.py`, reference results, then robustness methods).
6. `notebooks/06_generalization.ipynb` (planned): second dataset and other generalization
   checks; its sections come after notebook 05's.

Run them in the order 01 -> 02 -> 03 -> 04 -> 05 -> 06; each notebook after 01 reads what it
needs from disk. Saved models and noisy test sets are loaded if they exist, so re-running is
fast and nothing is retrained. `notebooks/projectntb1.ipynb` is our sandbox for trying new work.

## Setup

- Python 3.13 with PyTorch (CUDA), transformers, scikit-learn, gensim, pandas, matplotlib,
  seaborn and nltk (Brown corpus).
- Put BanTH (Hugging Face `aplycaebous/BanTH`) in `data/raw/BanTH/` and the Dakshina
  Bengali lexicons in `data/raw/dakshina/`. `data/` and `models/` are not in Git.

## Folders

```
data/raw/         original downloads, never modified
data/processed/   cleaned splits; noisy test sets in data/processed/noisy/
notebooks/        01_model_building ... 05_robustness_methods (06_generalization planned), projectntb1 (sandbox)
src/              shared code: config, preprocessing, perturb, robustness, augment, normalize, metrics, bilstm, xlmr
results/          result tables (CSV) and figures (PNG)
models/           saved model weights
```
