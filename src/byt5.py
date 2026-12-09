"""Step 14, method 2: ByT5 (Xue et al. 2022, TACL), a byte-level model: no subword vocabulary, every
UTF-8 byte is one input token, so a re-spelled word changes only a few inputs.

Classifier: the google/byt5-small ENCODER (the decoder is not used) + mean pooling over the real
(non-padding) bytes + dropout + linear layer (2 classes).
Training: AdamW, the XLM-R schedule B (warmup 10% of a 7-epoch plan, at most 4 epochs, early stopping
on val macro-F1 with patience 1), class weights from train labels, max length 512 bytes, bf16 autocast
(T5 models can overflow in fp16; weights and optimizer stay fp32). Effective batch 16 = micro-batch
x gradient accumulation; gradient checkpointing (optional) saves GPU memory and changes no result.
Model names must start with "byt5_". Weights are loaded from the local Hugging Face cache only.
"""

import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

BYT5_NAME = "google/byt5-small"
MAX_BYTES = 512
PRED_BATCH = 16


def free_cache():
    """Return cached GPU memory between training and prediction. Without this, the training-shaped
    cached blocks plus new prediction-shaped ones exceed the 6 GB card and Windows moves memory to
    slow shared system memory (same results, much slower)."""
    gc.collect()
    torch.cuda.empty_cache()


def byt5_name(name):
    """Check a new model name: only names starting with 'byt5_' are allowed."""
    if not name.startswith("byt5_"):
        raise ValueError(f"ByT5 models must be named byt5_*, got {name!r}")
    return name


class ByT5Classifier(nn.Module):
    def __init__(self, encoder, n_classes=2, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(encoder.config.d_model, n_classes)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.head(self.dropout(pooled.float()))


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(BYT5_NAME, local_files_only=True)


def new_classifier(device, checkpointing=False):
    """Pretrained ByT5-small encoder + a new (random) head."""
    from transformers import T5EncoderModel

    encoder = T5EncoderModel.from_pretrained(BYT5_NAME, local_files_only=True, dtype=torch.float32)
    if checkpointing:
        encoder.gradient_checkpointing_enable()
    return ByT5Classifier(encoder).to(device)


class ByteDataset(Dataset):
    """Comments as byte ids (ByT5 tokenizer, cut to max_len incl. the end token) and labels."""

    def __init__(self, texts, labels, tokenizer, max_len=MAX_BYTES):
        self.ids = tokenizer(list(texts), truncation=True, max_length=max_len)["input_ids"]
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def collate(batch, pad_id=0):
    """Pad each batch only to its longest comment."""
    ids, labels = zip(*batch)
    longest = max(len(x) for x in ids)
    input_ids = torch.full((len(ids), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids), longest), dtype=torch.long)
    for i, x in enumerate(ids):
        input_ids[i, : len(x)] = torch.tensor(x)
        mask[i, : len(x)] = 1
    return input_ids, mask, torch.tensor(labels)


def make_loader(texts, labels, tokenizer, batch_size, shuffle, seed=42, max_len=MAX_BYTES):
    return DataLoader(ByteDataset(texts, labels, tokenizer, max_len), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=torch.Generator().manual_seed(seed))


def train_one_epoch(model, loader, loss_fn, optimizer, scheduler, accum, device, log_every=500):
    """One pass with bf16 autocast and gradient accumulation (one optimizer step per `accum`
    micro-batches; the last group may be smaller). Returns the average training loss."""
    model.train()
    total, n_seen = 0.0, 0
    optimizer.zero_grad()
    for step, (ids, mask, y) in enumerate(loader, 1):
        ids, mask, y = ids.to(device), mask.to(device), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(ids, mask)
        loss = loss_fn(logits.float(), y)
        (loss / accum).backward()
        total += loss.item() * len(y)
        n_seen += len(y)
        if step % accum == 0 or step == len(loader):
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        if step % log_every == 0:
            print(f"  step {step}/{len(loader)}  loss {loss.item():.4f}", flush=True)
    return total / n_seen


@torch.no_grad()
def predict_proba(model, loader, device):
    """P(hate) for every comment in the loader, in order (argmax = P > 0.5)."""
    model.eval()
    probs = []
    for ids, mask, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(ids.to(device), mask.to(device))
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def save_byt5(model, out_dir, settings):
    """Weights (safetensors, encoder + head) and the settings used."""
    from safetensors.torch import save_model

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_model(model, str(out_dir / "model.safetensors"))
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=1))


def load_byt5(out_dir, device):
    """A saved ByT5 classifier (architecture from the local base config, weights from out_dir)."""
    from safetensors.torch import load_model
    from transformers import T5Config, T5EncoderModel

    encoder = T5EncoderModel(T5Config.from_pretrained(BYT5_NAME, local_files_only=True))
    model = ByT5Classifier(encoder)
    load_model(model, str(Path(out_dir) / "model.safetensors"))
    return model.to(device).eval()


def fine_tune_byt5(train_texts, train_labels, val_texts, val_labels, out_dir, seed, device, micro_batch=4,
                   effective_batch=16, lr=1e-4, warmup=0.1, schedule_epochs=7, max_epochs=4, patience=1,
                   checkpointing=False, history_path=None):
    """Fine-tune ByT5-small with schedule B (as fine_tune_xlmr). The best epoch (val macro-F1) is saved
    to out_dir. history_path: rewritten after every epoch. Returns the history."""
    from sklearn.metrics import f1_score
    import pandas as pd

    from src.config import set_seed
    from src.xlmr import linear_warmup_schedule, memory_status

    byt5_name(Path(out_dir).name)
    assert effective_batch % micro_batch == 0
    accum = effective_batch // micro_batch
    set_seed(seed)
    tokenizer = load_tokenizer()
    train_loader = make_loader(train_texts, train_labels, tokenizer, micro_batch, shuffle=True, seed=seed)
    val_loader = make_loader(val_texts, val_labels, tokenizer, PRED_BATCH, shuffle=False)
    model = new_classifier(device, checkpointing)
    counts = np.bincount(np.asarray(train_labels))
    weights = torch.tensor(len(train_labels) / (2 * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = -(-len(train_loader) // accum)
    total_steps = schedule_epochs * steps_per_epoch
    scheduler = linear_warmup_schedule(optimizer, int(warmup * total_steps), total_steps)
    settings = {"base": BYT5_NAME, "seed": seed, "lr": lr, "micro_batch": micro_batch, "accum": accum,
                "schedule_epochs": schedule_epochs, "max_epochs": max_epochs, "patience": patience,
                "max_bytes": MAX_BYTES, "precision": "bf16 autocast", "checkpointing": checkpointing}

    history, best_f1, bad_epochs = [], 0.0, 0
    for epoch in range(1, max_epochs + 1):
        ram, gpu = memory_status(device)
        print(f"epoch {epoch} start: {ram} GB RAM free, {gpu} MB GPU free", flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer, scheduler, accum, device)
        train_peak_reserved = torch.cuda.max_memory_reserved()
        free_cache()
        val_pred = (predict_proba(model, val_loader, device) > 0.5).astype(int)
        val_f1 = f1_score(list(val_labels), val_pred, average="macro")
        row = {"epoch": epoch, "train_loss": round(loss, 4), "val_macro_f1": round(val_f1, 4),
               "val_hate_pct": round(100 * val_pred.mean(), 1), "minutes": round((time.time() - start) / 60, 1),
               "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20),
               "gpu_peak_reserved_train_mb": round(train_peak_reserved / 2**20), "ram_free_gb_start": ram}
        history.append(row)
        print(f"seed {seed}", row, flush=True)
        if history_path is not None:
            pd.DataFrame(history).to_csv(history_path, index=False)
        gc.collect()
        torch.cuda.empty_cache()
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            save_byt5(model, out_dir, settings | {"best_epoch": epoch, "val_macro_f1": round(val_f1, 4)})
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return history
