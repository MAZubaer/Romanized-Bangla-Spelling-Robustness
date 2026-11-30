"""Fine-tuning helpers for XLM-RoBERTa: a plain PyTorch loop with fp16 mixed precision."""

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

def fine_tune_xlmr(model_name, tokenizer, train_texts, train_labels, val_texts, val_labels, out_dir, seed,
                   device, max_len=128, batch_size=16, lr=2e-5, warmup=0.1, schedule_epochs=7, max_epochs=4,
                   patience=1):
    """Fine-tune XLM-R as in Section 6 (schedule B): the learning rate schedule is planned for
    `schedule_epochs`, but training stops after `max_epochs`, or earlier when val macro-F1 has not
    improved for `patience` epochs. Class weights come from train_labels. The best epoch is saved
    to out_dir. Returns the history (one dict per epoch)."""
    import time

    import numpy as np
    from sklearn.metrics import f1_score
    from transformers import AutoModelForSequenceClassification

    from src.config import set_seed

    set_seed(seed)
    train_loader = make_xlmr_loader(train_texts, train_labels, tokenizer, max_len, batch_size, shuffle=True, seed=seed)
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
        start = time.time()
        loss = train_one_epoch_xlmr(model, train_loader, loss_fn, optimizer, scheduler, scaler, device)
        val_f1 = f1_score(list(val_labels), predict_xlmr(model, val_loader, device), average="macro")
        history.append({"epoch": epoch, "train_loss": round(loss, 4), "val_macro_f1": round(val_f1, 4),
                        "minutes": round((time.time() - start) / 60, 1)})
        print(f"seed {seed}", history[-1], flush=True)
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    del model, optimizer, scheduler, scaler
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return history
