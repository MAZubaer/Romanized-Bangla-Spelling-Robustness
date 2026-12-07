"""Fine-tuning helpers for XLM-RoBERTa: a plain PyTorch loop with fp16 mixed precision."""

import re

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import DataCollatorWithPadding


class EncodedDataset(Dataset):
    """Tokenized comments (not padded yet) and their labels."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {key: values[i] for key, values in self.encodings.items()}
        item["labels"] = self.labels[i]
        return item


class SampledEncoder:
    """M5 version 1 (models sr_*; kept because a reported run used it): subword regularization with
    the sentencepiece library's own sampling. NOT reproducible: its random seed has no effect here.
    Use UnigramSampler (version 2) for new runs.
    Every call splits a text with a newly sampled segmentation of XLM-R's SentencePiece unigram model
    and returns XLM-R input ids (<s> ... </s>, cut to max_len). alpha=None gives the normal split.
    (In transformers 5 the XLM-R tokenizer ignores sp_model_kwargs, so it cannot sample.)"""

    def __init__(self, tokenizer, alpha=None, max_len=128, nbest_size=-1):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=tokenizer.vocab_file)
        self.tokenizer, self.alpha, self.max_len, self.nbest_size = tokenizer, alpha, max_len, nbest_size

    def pieces(self, text):
        if self.alpha is None:
            return self.sp.encode(text, out_type=str)
        return self.sp.encode(text, out_type=str, enable_sampling=True, nbest_size=self.nbest_size, alpha=self.alpha)

    def __call__(self, text):
        ids = self.tokenizer.convert_tokens_to_ids(self.pieces(text))[: self.max_len - 2]
        return [self.tokenizer.cls_token_id] + ids + [self.tokenizer.sep_token_id]


class UnigramSampler:
    """M5 version 2 (models sr2_*): subword regularization (Kudo 2018, all segmentations, i.e.
    nbest_size -1), reproducible with a numpy random generator.

    Each word (XLM-R pieces never cross a word boundary) gets a lattice of every way to cut it into
    pieces of XLM-R's unigram vocabulary (score = log-probability; an unknown character gets the
    lowest score - 10, as in sentencepiece). A split is sampled with probability proportional to
    exp(alpha * total score): forward pass (sum over all paths), then backward sampling.
    alpha=None gives the most likely split, the same ids as the XLM-R tokenizer. Lower alpha = more
    varied splits. A run of unknown characters becomes one <unk>, as in the tokenizer."""

    def __init__(self, tokenizer, alpha=None, max_len=128, seed=42):
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=tokenizer.vocab_file)
        self.tokenizer, self.alpha, self.max_len = tokenizer, alpha, max_len
        normal = [i for i in range(self.sp.get_piece_size())
                  if not (self.sp.is_unknown(i) or self.sp.is_control(i) or self.sp.is_unused(i))]
        self.score = {self.sp.id_to_piece(i): self.sp.get_score(i) for i in normal}
        self.unk_score = min(self.score.values()) - 10.0
        self.max_piece = max(len(p) for p in self.score)
        self.cache = {}
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def _lattice(self, word):
        """For every end position j: the pieces word[i:j] that can end there (starts, pieces,
        cumulative sampling probabilities) and the most likely piece ending there."""
        if word in self.cache:
            return self.cache[word]
        n, theta = len(word), (self.alpha if self.alpha is not None else 1.0)
        ends = [[] for _ in range(n + 1)]
        for i in range(n):
            has_single = False
            for j in range(i + 1, min(n, i + self.max_piece) + 1):
                if word[i:j] in self.score:
                    ends[j].append((i, word[i:j], self.score[word[i:j]]))
                    has_single |= j == i + 1
            if not has_single:
                ends[i + 1].append((i, word[i], self.unk_score))
        forward, best_score = np.full(n + 1, -np.inf), np.full(n + 1, -np.inf)
        forward[0] = best_score[0] = 0.0
        table, best = [None] * (n + 1), [None] * (n + 1)
        for j in range(1, n + 1):
            logw = np.array([forward[i] + theta * s for i, _, s in ends[j]])
            forward[j] = np.logaddexp.reduce(logw)
            table[j] = (np.array([i for i, _, _ in ends[j]]), [p for _, p, _ in ends[j]], np.cumsum(np.exp(logw - forward[j])))
            path = [best_score[i] + s for i, _, s in ends[j]]
            best[j] = int(np.argmax(path))
            best_score[j] = path[best[j]]
        self.cache[word] = (table, best)
        return self.cache[word]

    def _word_pieces(self, word):
        table, best = self._lattice(word)
        out, j = [], len(word)
        while j > 0:
            starts, pieces, cum = table[j]
            if self.alpha is None:
                k = best[j]
            else:
                k = min(int(np.searchsorted(cum, self.rng.random() * cum[-1])), len(pieces) - 1)
            out.append(pieces[k])
            j = int(starts[k])
        return out[::-1]

    def pieces(self, text):
        normalized = "".join(self.sp.encode(text, out_type=str))
        out = []
        for word in re.findall("▁[^▁]*|[^▁]+", normalized):
            for p in self._word_pieces(word):
                if out and p not in self.score and out[-1] not in self.score:
                    out[-1] += p
                else:
                    out.append(p)
        return out

    def __call__(self, text):
        ids = self.tokenizer.convert_tokens_to_ids(self.pieces(text))[: self.max_len - 2]
        return [self.tokenizer.cls_token_id] + ids + [self.tokenizer.sep_token_id]


class SampledDataset(Dataset):
    """Training comments encoded again every time an item is read, so every epoch sees new subword splits."""

    def __init__(self, texts, labels, encoder):
        self.texts, self.labels, self.encoder = list(texts), list(labels), encoder

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        ids = self.encoder(self.texts[i])
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": self.labels[i]}


def make_xlmr_loader(texts, labels, tokenizer, max_len, batch_size, shuffle, seed=42):
    """Tokenize once, then pad each batch only to its longest comment (faster than padding to max_len)."""
    encodings = tokenizer(list(texts), truncation=True, max_length=max_len)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(EncodedDataset(encodings, labels), batch_size=batch_size, shuffle=shuffle,
                      collate_fn=DataCollatorWithPadding(tokenizer), generator=generator)


def linear_warmup_schedule(optimizer, warmup_steps, total_steps):
    """Learning rate rises linearly during warmup, then falls linearly to 0."""

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_one_epoch_xlmr(model, loader, loss_fn, optimizer, scheduler, scaler, device, log_every=300):
    """One pass over the training data with fp16 autocast. Returns the average loss."""
    model.train()
    use_fp16 = device == "cuda"
    total = 0.0
    for step, batch in enumerate(loader, 1):
        batch = {key: value.to(device) for key, value in batch.items()}
        labels = batch.pop("labels")
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(**batch).logits
        loss = loss_fn(logits.float(), labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * len(labels)
        if step % log_every == 0:
            print(f"  step {step}/{len(loader)}  loss {loss.item():.4f}")
    return total / len(loader.dataset)


@torch.no_grad()
def predict_xlmr(model, loader, device):
    """Predicted class (0/1) for every comment in the loader, in order."""
    model.eval()
    use_fp16 = device == "cuda"
    preds = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        batch.pop("labels")
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            preds.append(model(**batch).logits.argmax(dim=1).cpu())
    return torch.cat(preds).numpy()


@torch.no_grad()
def predict_proba_xlmr(model, loader, device):
    """Probability of 'hate' for every comment in the loader, in order (argmax = probability > 0.5)."""
    model.eval()
    use_fp16 = device == "cuda"
    probs = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        batch.pop("labels")
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(**batch).logits
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    return torch.cat(probs).numpy()

LOW_RAM_GB = 5.0  # below this much free system RAM, training uses its low-RAM mode (same results)


def memory_status(device):
    """Free system RAM (GB) and free GPU memory (MB) right now."""
    import psutil

    ram = psutil.virtual_memory().available / 2**30
    gpu = torch.cuda.mem_get_info()[0] / 2**20 if device == "cuda" else float("nan")
    return round(ram, 2), round(gpu)


def save_xlmr(model, tokenizer, out_dir, sharded):
    """Save model and tokenizer. sharded=True writes the same weights in 200 MB files (lower memory peak
    while saving). Weight files of an earlier save are removed first, so old and new files never mix."""
    from pathlib import Path

    out_dir = Path(out_dir)
    if out_dir.exists():
        for f in [*out_dir.glob("model*.safetensors"), *out_dir.glob("model*.safetensors.index.json")]:
            f.unlink()
    if sharded:
        model.save_pretrained(out_dir, max_shard_size="200MB")
    else:
        model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)


def fine_tune_xlmr(model_name, tokenizer, train_texts, train_labels, val_texts, val_labels, out_dir, seed,
                   device, max_len=128, batch_size=16, lr=2e-5, warmup=0.1, schedule_epochs=7, max_epochs=4,
                   patience=1, train_encoder=None, history_path=None):
    """Fine-tune XLM-R as in Section 6 (schedule B): the learning rate schedule is planned for
    `schedule_epochs`, but training stops after `max_epochs`, or earlier when val macro-F1 has not
    improved for `patience` epochs. Class weights come from train_labels. The best epoch is saved
    to out_dir. Returns the history (one dict per epoch).
    train_encoder (optional, M5): a UnigramSampler (version 2) or SampledEncoder (version 1) used for
    the TRAIN texts only (new subword splits every epoch), seeded with `seed`; val always uses the
    normal tokenizer, and the normal tokenizer is saved.
    history_path (optional): the history CSV is rewritten after EVERY epoch, so a crash keeps the
    finished epochs. Python and GPU caches are freed after every epoch.
    Free RAM and GPU memory are logged at the start of every epoch and before every save. Low-RAM mode
    (free RAM below LOW_RAM_GB) only clears the sampler's word cache and saves in 200 MB shards; neither
    changes the model (training batch, seed, sampler draws and schedule are the same). The val batch size
    is never changed, because a different batch shape changes fp16 outputs slightly."""
    import gc
    import time

    import pandas as pd

    import numpy as np
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification

    from src.config import set_seed

    set_seed(seed)
    if train_encoder is None:
        train_loader = make_xlmr_loader(train_texts, train_labels, tokenizer, max_len, batch_size, shuffle=True, seed=seed)
    else:
        if hasattr(train_encoder, "reseed"):
            train_encoder.reseed(seed)
        else:
            import sentencepiece as spm

            spm.set_random_generator_seed(seed)
        train_loader = DataLoader(SampledDataset(train_texts, train_labels, train_encoder), batch_size=batch_size,
                                  shuffle=True, collate_fn=DataCollatorWithPadding(tokenizer),
                                  generator=torch.Generator().manual_seed(seed), num_workers=0, pin_memory=False)
    val_loader = make_xlmr_loader(val_texts, val_labels, tokenizer, max_len, batch_size, shuffle=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    counts = np.bincount(np.asarray(train_labels))
    weights = torch.tensor(len(train_labels) / (2 * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = schedule_epochs * len(train_loader)
    scheduler = linear_warmup_schedule(optimizer, int(warmup * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    history, best_f1, bad_epochs = [], 0, 0
    for epoch in range(1, max_epochs + 1):
        ram_start, gpu_start = memory_status(device)
        print(f"epoch {epoch} start: {ram_start} GB RAM free, {gpu_start} MB GPU free", flush=True)
        start = time.time()
        loss = train_one_epoch_xlmr(model, train_loader, loss_fn, optimizer, scheduler, scaler, device)
        val_f1 = f1_score(list(val_labels), predict_xlmr(model, val_loader, device), average="macro")
        row = {"epoch": epoch, "train_loss": round(loss, 4), "val_macro_f1": round(val_f1, 4),
               "minutes": round((time.time() - start) / 60, 1), "ram_free_gb_start": ram_start,
               "gpu_free_mb_start": gpu_start}
        low_ram = min(ram_start, memory_status(device)[0]) < LOW_RAM_GB
        if low_ram and hasattr(train_encoder, "cache"):
            train_encoder.cache.clear()
        gc.collect()
        torch.cuda.empty_cache()
        improved = val_f1 > best_f1
        if improved:
            ram_save, gpu_save = memory_status(device)
            row |= {"ram_free_gb_before_save": ram_save, "gpu_free_mb_before_save": gpu_save,
                    "sharded_save": low_ram or ram_save < LOW_RAM_GB}
        row["low_ram_mode"] = low_ram
        history.append(row)
        print(f"seed {seed}", history[-1], flush=True)
        if history_path is not None:
            pd.DataFrame(history).to_csv(history_path, index=False)
        if improved:
            best_f1, bad_epochs = val_f1, 0
            save_xlmr(model, tokenizer, out_dir, sharded=row["sharded_save"])
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return history


# ---------------------------------------------------------------- M4: consistency training
class PairEncodedDataset(Dataset):
    """Each item: an original comment's ids, its re-spelled copy's ids (None if no copy), label."""

    def __init__(self, orig_ids, copy_ids, labels):
        self.orig, self.copy, self.labels = list(orig_ids), list(copy_ids), list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.orig[i], self.copy[i], self.labels[i]


def make_xlmr_pair_loader(orig_texts, copy_texts, labels, tokenizer, max_len, batch_size, seed=42, extra_views=()):
    """Shuffled batches of originals; the copies of the originals in a batch are added after them
    (copy_texts[i] is None when comment i has no copy). Tokenized once; each batch is padded to its
    longest row. Each batch is a dict with input_ids, attention_mask, labels and with_copy: with_copy[k]
    is the position of the original whose copy is row (number of originals) + k.
    extra_views (M10): more lists like copy_texts (e.g. the Section 9 copies next to keyed versions);
    their rows follow the copy_texts rows, view by view, and with_copy covers all of them. With no
    extra views the batches are exactly the M4 batches."""
    tokenize_ids = lambda texts: tokenizer(list(texts), truncation=True, max_length=max_len)["input_ids"]
    orig_ids = tokenize_ids(orig_texts)

    def encode_view(view):
        has = [i for i, c in enumerate(view) if c is not None]
        ids_list = [None] * len(orig_ids)
        for i, ids in zip(has, tokenize_ids([view[i] for i in has])):
            ids_list[i] = ids
        return ids_list

    views = [encode_view(v) for v in [copy_texts, *extra_views]]
    view_ids = views[0] if not extra_views else list(zip(*views))
    pad = DataCollatorWithPadding(tokenizer)

    def collate(batch):
        origs, partners, y = zip(*batch)
        partners = [partners] if not extra_views else list(zip(*partners))
        rows, labels_out, with_copy = [{"input_ids": ids} for ids in origs], list(y), []
        for view in partners:
            has = [i for i, c in enumerate(view) if c is not None]
            rows += [{"input_ids": view[i]} for i in has]
            labels_out += [y[i] for i in has]
            with_copy += has
        out = pad(rows)
        out["labels"] = torch.tensor(labels_out, dtype=torch.long)
        out["with_copy"] = torch.tensor(with_copy, dtype=torch.long)
        return out

    return DataLoader(PairEncodedDataset(orig_ids, view_ids, labels), batch_size=batch_size, shuffle=True,
                      collate_fn=collate, generator=torch.Generator().manual_seed(seed), num_workers=0, pin_memory=False)


def train_one_epoch_consistency(model, loader, class_weights, lam, optimizer, scheduler, scaler, device, log_every=500):
    """One pass with the consistency loss (src/bilstm.py consistency_loss) and fp16 autocast. Returns the
    mean loss and mean cross-entropy part per row, and the mean KL per pair."""
    from src.bilstm import consistency_loss

    model.train()
    use_fp16 = device == "cuda"
    total, total_ce, total_kl, rows, pairs = 0.0, 0.0, 0.0, 0, 0
    for step, batch in enumerate(loader, 1):
        batch = {key: value.to(device) for key, value in batch.items()}
        y, with_copy = batch.pop("labels"), batch.pop("with_copy")
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_fp16):
            logits = model(**batch).logits
        loss, ce, kl = consistency_loss(logits.float(), y, with_copy, class_weights, lam)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total, total_ce, total_kl = total + loss.item() * len(y), total_ce + ce.item() * len(y), total_kl + kl.item()
        rows, pairs = rows + len(y), pairs + len(with_copy)
        if step % log_every == 0:
            print(f"  step {step}/{len(loader)}  loss {loss.item():.4f}", flush=True)
    return total / rows, total_ce / rows, total_kl / max(pairs, 1)


def fine_tune_xlmr_consistency(model_name, tokenizer, orig_texts, copy_texts, labels, class_weights, lam, val_texts,
                               val_labels, out_dir, seed, device, max_len=128, pair_batch=9, lr=2e-5, warmup=0.1,
                               schedule_epochs=7, max_epochs=4, patience=1, history_path=None, extra_views=()):
    """M4 for XLM-R: fine_tune_xlmr (schedule B, early stopping on clean val macro-F1, best epoch saved,
    memory logging, history after every epoch) with pair batches (make_xlmr_pair_loader) and the
    consistency loss. class_weights: tensor from the augmented labels (as for the augmented XLM-R).
    History also has train_ce (cross-entropy part, used for the collapse rule) and train_kl.
    extra_views (M10): more partner views per original (see make_xlmr_pair_loader); none for M4."""
    import gc
    import time

    import pandas as pd
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification

    from src.config import set_seed

    set_seed(seed)
    train_loader = make_xlmr_pair_loader(orig_texts, copy_texts, labels, tokenizer, max_len, pair_batch, seed=seed,
                                         extra_views=extra_views)
    val_loader = make_xlmr_loader(val_texts, val_labels, tokenizer, max_len, 16, shuffle=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = schedule_epochs * len(train_loader)
    scheduler = linear_warmup_schedule(optimizer, int(warmup * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    history, best_f1, bad_epochs = [], 0, 0
    for epoch in range(1, max_epochs + 1):
        ram_start, gpu_start = memory_status(device)
        print(f"epoch {epoch} start: {ram_start} GB RAM free, {gpu_start} MB GPU free", flush=True)
        start = time.time()
        loss, ce, kl = train_one_epoch_consistency(model, train_loader, class_weights, lam, optimizer, scheduler, scaler, device)
        val_f1 = f1_score(list(val_labels), predict_xlmr(model, val_loader, device), average="macro")
        row = {"epoch": epoch, "train_loss": round(loss, 4), "train_ce": round(ce, 4), "train_kl": round(kl, 4),
               "val_macro_f1": round(val_f1, 4), "minutes": round((time.time() - start) / 60, 1),
               "ram_free_gb_start": ram_start, "gpu_free_mb_start": gpu_start}
        low_ram = min(ram_start, memory_status(device)[0]) < LOW_RAM_GB
        gc.collect()
        torch.cuda.empty_cache()
        improved = val_f1 > best_f1
        if improved:
            ram_save, gpu_save = memory_status(device)
            row |= {"ram_free_gb_before_save": ram_save, "gpu_free_mb_before_save": gpu_save,
                    "sharded_save": low_ram or ram_save < LOW_RAM_GB}
        row["low_ram_mode"] = low_ram
        history.append(row)
        print(f"seed {seed}", history[-1], flush=True)
        if history_path is not None:
            pd.DataFrame(history).to_csv(history_path, index=False)
        if improved:
            best_f1, bad_epochs = val_f1, 0
            save_xlmr(model, tokenizer, out_dir, sharded=row["sharded_save"])
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return history
