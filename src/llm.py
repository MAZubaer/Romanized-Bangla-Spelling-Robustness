"""Step 12: zero-shot hate classification with small local instruction-tuned LLMs (pre-registered in PLAN.md).

Local only: model files are downloaded once from Hugging Face, then loaded with local_files_only (no network); no comment text
leaves this PC. The answer is read from the next-token logits: P(hate) = p(yes) / (p(yes) + p(no)), no
sampling and no free text. Caches hold set, id, label and scores only (no comment text).
"""

import os
import shutil
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
import torch

LLMS = {"qwen3_4b": "Qwen/Qwen3-4B-Instruct-2507", "gemma4_e4b": "google/gemma-4-E4B-it"}
FALLBACK = {"gemma4_e4b": ("gemma4_e2b", "google/gemma-4-E2B-it")}

# Fixed 2026-12-09 in PLAN.md before any LLM run (P2 and P3 add one sentence before "Answer").
_INTRO = "Is the following YouTube comment hate speech? It is written in Romanized Bangla (Bangla in English letters)."
_DEFINITION = ("Hate speech attacks, insults, threatens or demeans a person or group, for example because of religion, "
               "ethnicity, gender, politics or origin.")
_SPELLING = "Words may be spelled in different ways (for example bhalo, valo, vlo)."
_ANSWER = "Answer only yes or no. Comment: {text}"
PROMPTS = {"P1": " ".join([_INTRO, _ANSWER]),
           "P2": " ".join([_INTRO, _DEFINITION, _ANSWER]),
           "P3": " ".join([_INTRO, _DEFINITION, _SPELLING, _ANSWER])}

MIN_FREE_GB = 10.0  # user rule 2026-12-09: stop if free disk drops below 10 GB
TEST_SETS = ["clean"] + [f"{n}_{r}_seed{s}" for n, r in [("random", 50), ("calib2", 50), ("targeted", 100), ("control", 100)]
                         for s in (42, 43, 44)]


def free_gb(path="C:/"):
    return shutil.disk_usage(path).free / 1e9


def check_disk(extra_gb=0.0):
    """Stop if free disk would drop below MIN_FREE_GB (after writing extra_gb more)."""
    left = free_gb() - extra_gb
    if left < MIN_FREE_GB:
        raise RuntimeError(f"STOP: free disk would be {left:.1f} GB (< {MIN_FREE_GB} GB)")
    return left


def stratified_subset(df, n, strata, seed=42):
    """n rows of df, stratified by the given columns (proportional), seed fixed; returned in df order."""
    from sklearn.model_selection import train_test_split
    key = df[strata].astype(str).agg("|".join, axis=1)
    keep, _ = train_test_split(df.index, train_size=n, stratify=key, random_state=seed)
    return df.loc[sorted(keep)]


def step12_subsets(val_df, test_df, targeted_changes, seed=42):
    """Fixed subsets (PLAN.md step 12): 300 val comments stratified by label; 500 test comments stratified by label
    and by whether targeted key-word noise at 100% changes the comment (any perturbation seed). id + label only."""
    changed = set(targeted_changes.loc[targeted_changes["set"].str.startswith("test_targeted_100_"), "id"])
    test = test_df[["id", "Label"]].assign(kw_changed=test_df["id"].isin(changed).astype(int))
    val_sub = stratified_subset(val_df[["id", "Label"]], 300, ["Label"], seed).rename(columns={"Label": "label"})
    test_sub = stratified_subset(test, 500, ["Label", "kw_changed"], seed).rename(columns={"Label": "label"})
    return val_sub.reset_index(drop=True), test_sub.reset_index(drop=True)


def repo_size_gb(repo):
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    return sum(s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors")) / 1e9


def download(repo):
    """Download safetensors weights, configs and tokenizer files only (no pickle files); disk checked first."""
    from huggingface_hub import snapshot_download
    patterns = ["*.json", "*.safetensors", "*.model", "*.jinja", "*.txt"]
    try:  # already fully downloaded: nothing new is written
        return snapshot_download(repo, allow_patterns=patterns, local_files_only=True)
    except Exception:
        pass
    check_disk(repo_size_gb(repo) - cached_gb(repo) + 0.5)
    return snapshot_download(repo, allow_patterns=patterns)


def cached_gb(repo):
    """Size already in the Hugging Face cache for this repo (partly finished downloads included)."""
    from huggingface_hub.constants import HF_HUB_CACHE
    folder = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--"))
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e9 if folder.exists() else 0.0


def delete_download(repo):
    """Remove the model's folder from the Hugging Face cache (scores are cached in results/)."""
    from huggingface_hub import scan_cache_dir
    cache = scan_cache_dir()
    revs = [r.commit_hash for repo_info in cache.repos if repo_info.repo_id == repo for r in repo_info.revisions]
    if revs:
        cache.delete_revisions(*revs).execute()
    return len(revs)


def load_llm(repo, device="cuda", compute_dtype=torch.float16):
    """4-bit NF4 model (bitsandbytes) and tokenizer from the local cache only (no network); safetensors only, no remote code."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype)
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(repo, quantization_config=quant, device_map={"": 0} if device == "cuda" else None,
                                                 dtype=compute_dtype, use_safetensors=True, trust_remote_code=False,
                                                 local_files_only=True)
    model.eval()
    return model, tok


def answer_token_ids(tok):
    """Single-token ids of the yes / no answers (case and leading-space variants)."""
    ids = {"yes": set(), "no": set()}
    for word in ids:
        for v in [word, word.capitalize(), " " + word, " " + word.capitalize()]:
            t = tok.encode(v, add_special_tokens=False)
            if len(t) == 1:
                ids[word].add(t[0])
    assert ids["yes"] and ids["no"], "yes / no are not single tokens"
    return sorted(ids["yes"]), sorted(ids["no"])


MAX_COMMENT_TOKENS = 256  # longer comments are cut (the instruction and answer cue are never cut)


def build_prompt(tok, text, prompt_id):
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) > MAX_COMMENT_TOKENS:
        text = tok.decode(ids[:MAX_COMMENT_TOKENS])
    messages = [{"role": "user", "content": PROMPTS[prompt_id].format(text=text)}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def llm_hate_proba(model, tok, texts, prompt_id, batch_size=8):
    """P(hate) and label-token mass p(yes) + p(no) for every text (unique texts scored once)."""
    yes, no = answer_token_ids(tok)
    unique = list(dict.fromkeys(texts))
    out = {}
    for i in range(0, len(unique), batch_size):
        chunk = unique[i:i + batch_size]
        enc = tok([build_prompt(tok, t, prompt_id) for t in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()  # last position only (same values, less memory)
        probs = torch.softmax(logits, dim=-1)
        p_yes, p_no = probs[:, yes].sum(dim=1), probs[:, no].sum(dim=1)
        mass = (p_yes + p_no).cpu().numpy()
        p_hate = (p_yes / (p_yes + p_no).clamp_min(1e-12)).cpu().numpy()
        out.update({t: (float(p), float(m)) for t, p, m in zip(chunk, p_hate, mass)})
    p_hate = np.array([out[t][0] for t in texts])
    mass = np.array([out[t][1] for t in texts])
    assert np.isfinite(p_hate).all(), "non-finite scores"
    return p_hate, mass


def score_sets(name, model, tok, sets, prompt_id, cache_path, text_col="Text", label_col="Label", log=print):
    """Score every set {set name: DataFrame} with one model and prompt; columns `name` and `name`_mass in cache_path
    (set, id, label + scores; no text). Rows already cached are not scored again; unchanged noisy texts reuse the
    clean score (one call over all unique texts)."""
    layout = pd.concat([pd.DataFrame({"set": s, "id": df["id"], "label": df[label_col]}) for s, df in sets.items()], ignore_index=True)
    cached = pd.read_csv(cache_path) if cache_path.exists() else layout.copy()
    cached = layout.merge(cached, on=["set", "id", "label"], how="left")
    if name in cached and not cached[name].isna().any():
        return cached
    texts = [t for df in sets.values() for t in df[text_col]]
    t0 = time.time()
    p, m = llm_hate_proba(model, tok, texts, prompt_id)
    log(f"{name}: {len(texts)} rows, {len(set(texts))} unique texts, {time.time() - t0:.0f} s")
    cached[name], cached[f"{name}_mass"] = p.round(6), m.round(6)
    cached.to_csv(cache_path, index=False)
    check_disk()
    return cached
