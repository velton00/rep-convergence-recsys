"""Recommendation models trained from scratch and their evaluation.

* ``mf``: matrix factorisation with the BPR loss (Rendle et al., 2009);
* ``item2vec``: skip-gram with negative sampling over user histories (Barkan and
  Koenigstein, 2016); a user is scored by the mean of their items' vectors;
* ``sasrec``: SASRec (Kang and McAuley, 2018) trained with full softmax cross-entropy.

The item representation of every model is its item embedding matrix. Evaluation ranks
all items except those the user has already seen and reports Recall@K and NDCG@K of the
held-out item. Training stops early on validation NDCG@K and keeps the best epoch.
"""

import copy
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from repconv.movielens import SeqData

Scorer = Callable[[np.ndarray, str], torch.Tensor]


@dataclass
class TrainConfig:
    model: str = "sasrec"
    dim: int = 64
    seed: int = 0
    epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 128
    eval_every: int = 1
    patience: int = 10
    k: int = 10
    device: str = "cpu"
    max_len: int = 200  # sasrec
    n_blocks: int = 2
    n_heads: int = 1
    dropout: float = 0.2
    window: int = 5  # item2vec; with contexts > 0, window <= 0 means the whole history
    contexts: int = 0  # item2vec: 0 = all pairs of a word2vec window, else pairs per item
    negatives: int = 5
    profile_len: int = 50  # item2vec scores a user by the mean of their last items
    max_minutes: float = math.inf

    def as_dict(self) -> dict:
        return asdict(self)


# training settings of the experiments, per model
DEFAULTS = {
    "mf": {"lr": 5e-3, "batch_size": 4096, "epochs": 200, "patience": 5},
    "item2vec": {"lr": 5e-3, "batch_size": 4096, "epochs": 50, "patience": 3},
    "sasrec": {"lr": 1e-3, "batch_size": 128, "epochs": 300, "patience": 10, "eval_every": 2},
}


def left_pad(seqs: list[np.ndarray], max_len: int) -> torch.Tensor:
    """The last ``max_len`` items of every sequence, padded with zeros on the left."""
    out = np.zeros((len(seqs), max_len), dtype=np.int64)
    for row, s in enumerate(seqs):
        s = s[-max_len:]
        if len(s):
            out[row, -len(s) :] = s
    return torch.from_numpy(out)


@torch.no_grad()
def evaluate(
    score: Scorer, data: SeqData, split: str, k: int = 10, batch_size: int = 512
) -> dict[str, float]:
    """Recall@k and NDCG@k with full ranking; ``score(users, split)`` is (B, n_items + 1)."""
    history = [torch.tensor(h, dtype=torch.long) for h in data.history(split)]
    target = torch.tensor(data.target(split), dtype=torch.long)
    hits, gains = [], []
    for start in range(0, data.n_users, batch_size):
        users = np.arange(start, min(start + batch_size, data.n_users))
        s = score(users, split).float().cpu().clone()
        s[:, 0] = -math.inf
        for row, u in enumerate(users):
            s[row, history[u]] = -math.inf
        pos = s.gather(1, target[users].unsqueeze(1))
        rank = (s > pos).sum(dim=1) + 1
        hit = rank <= k
        hits.append(hit.float())
        gains.append(torch.where(hit, 1.0 / torch.log2(rank.float() + 1.0), 0.0))
    return {
        f"recall@{k}": torch.cat(hits).mean().item(),
        f"ndcg@{k}": torch.cat(gains).mean().item(),
    }


class MF(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int):
        super().__init__()
        self.users = nn.Embedding(n_users, dim)
        self.items = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.normal_(self.users.weight, std=0.1)
        nn.init.normal_(self.items.weight, std=0.1)

    def item_vectors(self) -> torch.Tensor:
        return self.items.weight[1:]


class Item2Vec(nn.Module):
    def __init__(self, n_items: int, dim: int):
        super().__init__()
        self.center = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.context = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.uniform_(self.center.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.context.weight)

    def item_vectors(self) -> torch.Tensor:
        return self.center.weight[1:]


class SASRec(nn.Module):
    def __init__(
        self, n_items: int, dim: int, max_len: int, n_blocks: int, n_heads: int, dropout: float
    ):
        super().__init__()
        self.items = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.positions = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                dim,
                n_heads,
                dim_feedforward=dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_blocks)
        )
        self.norm = nn.LayerNorm(dim)
        nn.init.normal_(self.items.weight, std=dim**-0.5)
        with torch.no_grad():
            self.items.weight[0].zero_()

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """Hidden state at every position of left-padded sequences, (B, T, D)."""
        t = seq.shape[1]
        keep = (seq > 0).unsqueeze(-1).float()
        x = self.items(seq) * math.sqrt(self.items.embedding_dim)
        x = self.dropout(x + self.positions(torch.arange(t, device=seq.device))) * keep
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=seq.device), diagonal=1)
        for block in self.blocks:
            x = block(x, src_mask=causal) * keep
        return self.norm(x)

    def item_vectors(self) -> torch.Tensor:
        return self.items.weight[1:]


def _seed_all(seed: int) -> torch.Generator:
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch.Generator().manual_seed(seed)


def _fit(
    model: nn.Module,
    step_epoch: Callable[[], float],
    scorer: Scorer,
    data: SeqData,
    cfg: TrainConfig,
    log: Callable | None,
) -> dict:
    """Train epochs with early stopping on validation NDCG and restore the best epoch."""
    key = f"ndcg@{cfg.k}"
    best, best_state, best_epoch, bad, epoch = -1.0, None, 0, 0, 0
    started = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        loss = step_epoch()
        if epoch % cfg.eval_every and epoch != cfg.epochs:
            continue
        model.eval()
        valid = evaluate(scorer, data, "valid", cfg.k)
        if log:
            log(
                f"{cfg.model} d={cfg.dim} seed={cfg.seed} epoch {epoch:3d} "
                f"loss {loss:.4f} valid {key} {valid[key]:.4f}"
            )
        if valid[key] > best:
            best, best_epoch, bad = valid[key], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if bad >= cfg.patience or (time.time() - started) / 60 > cfg.max_minutes:
            break
    model.load_state_dict(best_state)
    model.eval()
    valid = evaluate(scorer, data, "valid", cfg.k)
    test = evaluate(scorer, data, "test", cfg.k)
    return {
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "minutes": round((time.time() - started) / 60, 2),
        **{f"valid_{m}": v for m, v in valid.items()},
        **{f"test_{m}": v for m, v in test.items()},
    }


def train_mf(data: SeqData, cfg: TrainConfig, log: Callable | None = None):
    g = _seed_all(cfg.seed)
    dev = torch.device(cfg.device)
    model = MF(data.n_users, data.n_items, cfg.dim).to(dev)
    users = torch.from_numpy(np.concatenate([np.full(len(s), u) for u, s in enumerate(data.train)]))
    items = torch.from_numpy(np.concatenate(data.train))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    def step_epoch() -> float:
        order = torch.randperm(len(users), generator=g)
        total = 0.0
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            u, i = users[idx].to(dev), items[idx].to(dev)
            j = torch.randint(1, data.n_items + 1, (len(idx),), generator=g).to(dev)
            eu, ei, ej = model.users(u), model.items(i), model.items(j)
            diff = (eu * ei).sum(-1) - (eu * ej).sum(-1)
            loss = -F.logsigmoid(diff).mean()
            if cfg.weight_decay:
                loss = loss + cfg.weight_decay * (eu.pow(2) + ei.pow(2) + ej.pow(2)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        return total / len(order)

    def scorer(batch: np.ndarray, split: str) -> torch.Tensor:
        return model.users.weight[torch.from_numpy(batch).to(dev)] @ model.items.weight.T

    return model, _fit(model, step_epoch, scorer, data, cfg, log)


def skipgram_pairs(train: list[np.ndarray], window: int, rng: np.random.Generator) -> np.ndarray:
    """(center, context) pairs within a random window of at most ``window`` items."""
    pairs = []
    for seq in train:
        n = len(seq)
        reach = rng.integers(1, window + 1, size=n)
        for offset in range(1, min(window, n - 1) + 1):
            left = np.arange(n - offset)
            right = left + offset
            fwd = reach[left] >= offset
            bwd = reach[right] >= offset
            pairs.append(np.stack([seq[left[fwd]], seq[right[fwd]]], axis=1))
            pairs.append(np.stack([seq[right[bwd]], seq[left[bwd]]], axis=1))
    return np.concatenate(pairs)


def sampled_pairs(
    train: list[np.ndarray], window: int, contexts: int, rng: np.random.Generator
) -> np.ndarray:
    """``contexts`` (center, context) pairs for every item of every history, the context
    drawn uniformly among the items at most ``window`` positions away (``window <= 0``:
    anywhere in the same history). The number of pairs does not depend on the window, so
    runs with different windows differ only in which pairs count as positive."""
    seqs = [np.asarray(s) for s in train if len(s) >= 2]
    lens = np.array([len(s) for s in seqs])
    flat = np.concatenate(seqs)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    owner = np.repeat(np.arange(len(seqs)), lens)
    center = np.repeat(np.arange(len(flat)), contexts)
    user = owner[center]
    t = center - starts[user]
    n = lens[user]
    if window <= 0:
        lo, hi = np.zeros_like(t), n - 1
    else:
        lo, hi = np.maximum(t - window, 0), np.minimum(t + window, n - 1)
    other = lo + rng.integers(0, hi - lo)  # uniform over [lo, hi] without t
    other += other >= t
    return np.stack([flat[center], flat[starts[user] + other]], axis=1)


def train_item2vec(data: SeqData, cfg: TrainConfig, log: Callable | None = None):
    g = _seed_all(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device)
    model = Item2Vec(data.n_items, cfg.dim).to(dev)
    noise = torch.from_numpy(data.item_counts()).float().pow(0.75)
    noise[0] = 0.0
    noise /= noise.sum()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    histories = {
        split: [
            torch.tensor(h[-cfg.profile_len :], dtype=torch.long, device=dev)
            for h in data.history(split)
        ]
        for split in ("valid", "test")
    }

    if cfg.contexts <= 0 and cfg.window <= 0:
        raise ValueError("a word2vec window needs window >= 1; set contexts for longer reach")

    def step_epoch() -> float:
        if cfg.contexts > 0:
            pairs = sampled_pairs(data.train, cfg.window, cfg.contexts, rng)
        else:
            pairs = skipgram_pairs(data.train, cfg.window, rng)
        pairs = torch.from_numpy(pairs)
        order = torch.randperm(len(pairs), generator=g)
        total = 0.0
        for start in range(0, len(order), cfg.batch_size):
            batch = pairs[order[start : start + cfg.batch_size]].to(dev)
            neg = (
                torch.multinomial(noise, len(batch) * cfg.negatives, replacement=True, generator=g)
                .view(len(batch), cfg.negatives)
                .to(dev)
            )
            c = model.center(batch[:, 0])
            pos = (c * model.context(batch[:, 1])).sum(-1)
            negs = torch.einsum("bd,bnd->bn", c, model.context(neg))
            loss = -(F.logsigmoid(pos) + F.logsigmoid(-negs).sum(-1)).mean()
            if cfg.weight_decay:
                loss = loss + cfg.weight_decay * c.pow(2).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        return total / len(order)

    def scorer(batch: np.ndarray, split: str) -> torch.Tensor:
        vecs = F.normalize(model.center.weight, dim=-1)
        hist = histories[split]
        profile = torch.stack([vecs[hist[u]].mean(0) for u in batch])
        return profile @ vecs.T

    return model, _fit(model, step_epoch, scorer, data, cfg, log)


def train_sasrec(data: SeqData, cfg: TrainConfig, log: Callable | None = None):
    g = _seed_all(cfg.seed)
    dev = torch.device(cfg.device)
    model = SASRec(data.n_items, cfg.dim, cfg.max_len, cfg.n_blocks, cfg.n_heads, cfg.dropout).to(
        dev
    )
    inputs = left_pad([s[:-1] for s in data.train], cfg.max_len)
    targets = left_pad([s[1:] for s in data.train], cfg.max_len)
    opt = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, betas=(0.9, 0.98), weight_decay=cfg.weight_decay
    )
    histories = {split: left_pad(data.history(split), cfg.max_len) for split in ("valid", "test")}

    def step_epoch() -> float:
        order = torch.randperm(data.n_users, generator=g)
        total, count = 0.0, 0
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            x, y = inputs[idx].to(dev), targets[idx].to(dev)
            h = model(x)
            mask = y > 0
            logits = h[mask] @ model.items.weight.T
            loss = F.cross_entropy(logits, y[mask])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * mask.sum().item()
            count += mask.sum().item()
        return total / count

    def scorer(batch: np.ndarray, split: str) -> torch.Tensor:
        seq = histories[split][torch.from_numpy(batch)].to(dev)
        return model(seq)[:, -1] @ model.items.weight.T

    return model, _fit(model, step_epoch, scorer, data, cfg, log)


TRAINERS = {"mf": train_mf, "item2vec": train_item2vec, "sasrec": train_sasrec}


def train(data: SeqData, cfg: TrainConfig, log: Callable | None = None):
    """Train ``cfg.model``; returns the model, item vectors (n_items, dim) and metrics."""
    model, metrics = TRAINERS[cfg.model](data, cfg, log)
    with torch.no_grad():
        vectors = model.item_vectors().detach().float().cpu().clone()
    return model, vectors, metrics
