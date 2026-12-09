"""Item-item pointwise mutual information from training interactions.

P(i) is the share of users who interacted with item i and P(i, j) the share who
interacted with both. ``alpha < 1`` smooths the marginals the way negative sampling with a
unigram^alpha distribution does (Levy et al., 2015), which damps the bias towards rare
items.
"""

import numpy as np
import scipy.sparse as sp
import torch


def cooccurrence(train: list[np.ndarray], n_items: int) -> tuple[np.ndarray, np.ndarray]:
    """Users per item pair (n_items, n_items) and users per item (n_items,), items 1..n."""
    rows = np.concatenate([np.full(len(s), u) for u, s in enumerate(train)])
    cols = np.concatenate(train) - 1
    x = sp.csr_matrix(
        (np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(len(train), n_items)
    )
    x.data[:] = 1.0  # repeated interactions count once
    pairs = (x.T @ x).toarray()
    return pairs, np.diag(pairs).copy()


def window_cooccurrence(
    train: list[np.ndarray], n_items: int, window: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Times two items stand at most ``window`` positions apart in a history (symmetric),
    and the row sums: the (centre, context) pairs that skip-gram with this window sees."""
    # pairs are counted in chunks of flat indices, so that wide windows (hundreds of
    # positions, up to whole histories) fit in memory
    flat = np.zeros(n_items * n_items, dtype=np.float64)
    chunk, size = [], 0
    for seq in train:
        s = np.asarray(seq, dtype=np.int64) - 1
        for offset in range(1, min(window, len(s) - 1) + 1):
            chunk.append(s[:-offset] * n_items + s[offset:])
            size += len(s) - offset
        if size >= 10_000_000:
            flat += np.bincount(np.concatenate(chunk), minlength=flat.size)
            chunk, size = [], 0
    if chunk:
        flat += np.bincount(np.concatenate(chunk), minlength=flat.size)
    x = flat.reshape(n_items, n_items)
    pairs = x + x.T
    np.fill_diagonal(pairs, 0.0)
    return pairs, pairs.sum(1)


def pmi_from_counts(
    pairs: np.ndarray, counts: np.ndarray, total: float, alpha: float = 1.0
) -> torch.Tensor:
    """log P(i, j) / (P(i) P(j)) with P = count / total; marginals smoothed by ``alpha``."""
    counts = np.maximum(counts, 1.0)
    marginal = np.log(counts) * alpha + np.log(counts.mean()) * (1.0 - alpha)
    with np.errstate(divide="ignore"):
        pmi = np.log(pairs) + np.log(total) - marginal[:, None] - marginal[None, :]
    pmi[pairs == 0] = -np.inf
    np.fill_diagonal(pmi, -np.inf)
    return torch.from_numpy(pmi.astype(np.float32))


def pmi_matrix(train: list[np.ndarray], n_items: int, alpha: float = 1.0) -> torch.Tensor:
    """(n_items, n_items) PMI; -inf for pairs that never co-occur and on the diagonal."""
    pairs, counts = cooccurrence(train, n_items)
    return pmi_from_counts(pairs, counts, len(train), alpha)


def window_pmi_matrix(
    train: list[np.ndarray], n_items: int, window: int = 5, alpha: float = 1.0
) -> torch.Tensor:
    """PMI of items watched within ``window`` positions of each other, the matrix that
    skip-gram with negative sampling factorises (Levy & Goldberg, 2014)."""
    pairs, counts = window_cooccurrence(train, n_items, window)
    return pmi_from_counts(pairs, counts, counts.sum(), alpha)


def ppmi(pmi: torch.Tensor) -> torch.Tensor:
    """Positive part of PMI with zeros for unseen pairs and on the diagonal."""
    return pmi.clamp(min=0.0)
