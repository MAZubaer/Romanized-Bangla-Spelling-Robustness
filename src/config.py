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


def set_seed(seed=SEED):
    """Same random numbers on every run (Python, NumPy, PyTorch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
