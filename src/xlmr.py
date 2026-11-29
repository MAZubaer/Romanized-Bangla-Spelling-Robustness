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
