"""Small analysis tools shared by the MovieLens scripts.

* ``truncate``: a representation reduced to its strongest principal directions, to test
  whether two models disagree only in weak, noisy directions;
* ``window_centre``: where a window fingerprint (similarity with PMI at windows
  1, 2, 3, 5, 10, 20, 50, 100, 200 and the whole history) has its mass;
* ``noise_corrected``: agreement of two models relative to the agreement of each with a
  copy of itself trained from another seed;
* ``r_squared``: share of variance explained by a least-squares fit.
"""

import numpy as np
import torch


def truncate(x: torch.Tensor, rank: int) -> torch.Tensor:
    """The mean of the rows plus their projection on the top ``rank`` principal directions."""
    x = x.double()
    mean = x.mean(dim=0, keepdim=True)
    u, s, vh = torch.linalg.svd(x - mean, full_matrices=False)
    return (mean + (u[:, :rank] * s[:rank]) @ vh[:rank]).float()


def window_centre(scores) -> float:
    """Centre of mass of a fingerprint over window positions 0, 1, ..., after subtracting
    its minimum: 0 for mass at the narrowest window, len - 1 at the widest."""
    s = np.asarray(scores, dtype=float)
    w = s - s.min()
    if w.sum() == 0:
        return float("nan")
    return float((np.arange(len(s)) * w).sum() / w.sum())


def noise_corrected(agreement, copies_a, copies_b):
    """agreement / sqrt(copies_a * copies_b): 1 when two models agree as much as each agrees
    with its own copy (the geometric mean of the two seed-to-seed agreements)."""
    return np.asarray(agreement) / np.sqrt(np.asarray(copies_a) * np.asarray(copies_b))


def r_squared(x: np.ndarray, y: np.ndarray) -> float:
    """R^2 of the least-squares fit of ``y`` on the columns of ``x`` (no intercept added)."""
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    residual = y - x @ coef
    return float(1 - (residual @ residual) / ((y - y.mean()) @ (y - y.mean())))
