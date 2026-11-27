"""BiLSTM classifier on top of frozen FastText word vectors.

There is no fixed vocabulary: every token is turned into its FastText vector when a
batch is built. FastText builds vectors from letter n-grams, so spellings never seen
in training (e.g. a re-spelled test word) still get a sensible vector instead of <UNK>.
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class FastTextLookup:
    """token -> FastText vector, with a cache so each token is computed once."""

    def __init__(self, wv):
        self.wv = wv
        self.dim = wv.vector_size
        self.cache = {}

    def __call__(self, token):
        if token not in self.cache:
            try:
                self.cache[token] = self.wv[token]
            except KeyError:  # no known letter n-gram at all
                self.cache[token] = np.zeros(self.dim, dtype=np.float32)
        return self.cache[token]


class CommentDataset(Dataset):
    def __init__(self, token_lists, labels):
        self.token_lists = list(token_lists)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.token_lists[i], self.labels[i]


def make_collate(lookup, max_len):
    """Builds a batch: (vectors [batch, longest, dim], lengths, labels).
    Comments are cut to max_len tokens and padded with zero vectors."""

    def collate(batch):
        token_lists, labels = zip(*batch)
        token_lists = [tokens[:max_len] for tokens in token_lists]
        lengths = [max(1, len(tokens)) for tokens in token_lists]  # empty comment -> one zero vector

        x = np.zeros((len(batch), max(lengths), lookup.dim), dtype=np.float32)
        for i, tokens in enumerate(token_lists):
            for j, token in enumerate(tokens):
                x[i, j] = lookup(token)
        return torch.from_numpy(x), torch.tensor(lengths), torch.tensor(labels)

    return collate


def make_loader(token_lists, labels, lookup, max_len, batch_size, shuffle, seed=42):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(CommentDataset(token_lists, labels), batch_size=batch_size,
                      shuffle=shuffle, collate_fn=make_collate(lookup, max_len),
                      generator=generator)


class BiLSTMClassifier(nn.Module):
    """FastText vectors -> dropout -> BiLSTM -> [last forward state, last backward state] -> linear."""

    def __init__(self, emb_dim=300, hidden=128, dropout=0.3, n_classes=2):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, x, lengths):
        # Packing tells the LSTM the real length of each comment, so padding is ignored.
        packed = nn.utils.rnn.pack_padded_sequence(self.dropout(x), lengths.cpu(),
                                                   batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        h = torch.cat([h[-2], h[-1]], dim=1)
        return self.out(self.dropout(h))


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """One pass over the training data. Returns the average loss."""
    model.train()
    total = 0.0
    for x, lengths, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x, lengths), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device):
    """Predicted class (0/1) for every comment in the loader, in order."""
    model.eval()
    preds = [model(x.to(device), lengths).argmax(dim=1).cpu() for x, lengths, _ in loader]
    return torch.cat(preds).numpy()
