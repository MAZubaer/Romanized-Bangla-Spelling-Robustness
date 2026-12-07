"""Shared settings for both notebooks: seed, column names, device and folders."""

import random
from pathlib import Path

import numpy as np
import torch

SEED = 42
TEXT, LABEL = "Text", "Label"
CLASS_NAMES = {0: "non-hate", 1: "hate"}
device = "cuda" if torch.cuda.is_available() else "cpu"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "BanTH"
DAKSHINA_DIR = ROOT / "data" / "raw" / "dakshina"
PROCESSED_DIR = ROOT / "data" / "processed"
NOISY_DIR = PROCESSED_DIR / "noisy"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = ROOT / "models"

for folder in [PROCESSED_DIR, NOISY_DIR, RESULTS_DIR, FIG_DIR, MODEL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# Saved models deleted to free disk space (user decision 2026-12-07; each logged in PLAN.md with size and date).
# Their predictions are cached in results/, so training cells skip them instead of retraining.
DELETED_MODELS = frozenset({
    "xlmr_base",                          # first single 7-epoch run (Section 6), superseded by the 3 seeds
    "key_xlmr_base_K2_seed43",            # collapsed (M1, Section 16)
    "sr_xlmr_base_a0.1_seed42",           # collapsed (M5 version 1, Section 17)
    "sr2_xlmr_base_a0.1_seed42",          # M5 failed on val (Section 17)
    "sr2_xlmr_base_a0.3_seed42",          # collapsed (M5, Section 17)
    "tbolid_xlmr_long_seed42",            # collapsed (Section 24)
    "tbolid_aug_xlmr_long_seed42",        # collapsed (Section 25)
    "tbolid_pcons_xlmr_long_l1_seed42",   # collapsed (Section 26)
})


def set_seed(seed=SEED):
    """Same random numbers on every run (Python, NumPy, PyTorch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
