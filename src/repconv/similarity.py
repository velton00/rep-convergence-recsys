"""Representational similarity measures with permutation calibration.

One measure from each family that did well in the ReSi benchmark (Klabunde et al., 2025):
neighbours (mutual k-NN, rank similarity), representational similarity matrices (linear
CKA) and alignment (orthogonal Procrustes). Definitions follow the ReSi code,
https://github.com/mklabunde/resi (CC BY 4.0); neighbours use cosine similarity, k = 10.

A representation is an (N, L, D) tensor of N paired items and L layers, or a single
(N, N) kernel such as PMI. The score of two representations is the maximum over all
layer pairs; the calibrated score subtracts the mean of that maximum after randomly
re-pairing the rows (Gröger et al., 2026).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

MEASURES = ("mknn", "ranksim", "cka", "procrustes")


def neighbours(x: torch.Tensor, k: int) -> torch.Tensor:
    """(N, k) indices of the k most cosine-similar rows, the row itself excluded."""
    x = F.normalize(x.float(), dim=-1)
    return kernel_neighbours(x @ x.T, k)


def kernel_neighbours(kernel: torch.Tensor, k: int) -> torch.Tensor:
    """(N, k) indices of the k largest off-diagonal entries of every row, best first."""
    sim = kernel.float().clone()
    sim.fill_diagonal_(-math.inf)
    return sim.topk(k, dim=1).indices


def mutual_knn(a: torch.Tensor, b: torch.Tensor) -> float:
    """Average fraction of shared neighbours of two (N, k) index tensors."""
    shared = (a.unsqueeze(2) == b.unsqueeze(1)).any(dim=2)
    return shared.float().mean().item()


def rank_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    """Rank similarity as implemented in ReSi: a shared neighbour counts more when it holds
    close and high ranks in both lists; 1 for identical lists, 0 without shared ones."""
    k = a.shape[1]
    ranks = torch.arange(1, k + 1, device=a.device, dtype=torch.float32)
    match = a.unsqueeze(2) == b.unsqueeze(1)  # rank i in a is rank j in b
    ra, rb = ranks.view(1, k, 1), ranks.view(1, 1, k)
    score = (2.0 / ((1.0 + (ra - rb).abs()) * (ra + rb)) * match).sum(dim=(1, 2))
    n_shared = match.sum(dim=(1, 2))
    harmonic = torch.cumsum(1.0 / ranks, dim=0)
    norm = torch.where(n_shared > 0, harmonic[(n_shared - 1).clamp(min=0)], 1.0)
    return (score / norm).mean().item()


def _center_kernel(k: torch.Tensor) -> torch.Tensor:
    k = k.float()
    return k - k.mean(0, keepdim=True) - k.mean(1, keepdim=True) + k.mean()


@dataclass
class Space:
    """Per-layer quantities the measures need, computed once.

    Feature spaces keep column-centred features; kernel spaces keep a double-centred
    kernel and have neither features nor Procrustes.
    """

    neighbours: list[torch.Tensor]
    centered: list[torch.Tensor] | None = None
    gram_norm: list[float] = field(default_factory=list)
    fro: list[float] = field(default_factory=list)
    kernel: torch.Tensor | None = None
    kernel_norm: float = 0.0

    @property
    def n_layers(self) -> int:
        return len(self.neighbours)

    @property
    def has_features(self) -> bool:
        return self.centered is not None

    def permuted(self, perm: torch.Tensor) -> "Space":
        """The same space with row i replaced by row perm[i]."""
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(len(perm), device=perm.device)
        return Space(
            neighbours=[inverse[idx[perm]] for idx in self.neighbours],
            centered=None if self.centered is None else [x[perm] for x in self.centered],
            gram_norm=self.gram_norm,
            fro=self.fro,
            kernel=None if self.kernel is None else self.kernel[perm][:, perm],
            kernel_norm=self.kernel_norm,
        )


def feature_space(feats: torch.Tensor, k: int = 10) -> Space:
    """Space of an (N, L, D) or (N, D) tensor with preprocessed rows."""
    if feats.dim() == 2:
        feats = feats.unsqueeze(1)
    nbrs, centered, gram_norm, fro = [], [], [], []
    for i in range(feats.shape[1]):
        x = feats[:, i].float()
        nbrs.append(neighbours(x, k))
        xc = x - x.mean(dim=0, keepdim=True)
        centered.append(xc)
        small = xc.T @ xc if xc.shape[1] <= xc.shape[0] else xc @ xc.T
        gram_norm.append(torch.linalg.matrix_norm(small.double()).item())
        fro.append(xc.double().norm().item())
    return Space(nbrs, centered, gram_norm, fro)


def kernel_space(
    kernel: torch.Tensor, k: int = 10, cka_kernel: torch.Tensor | None = None
) -> Space:
    """Space given by a similarity matrix: neighbours from ``kernel``, CKA on
    ``cka_kernel`` (the kernel itself by default)."""
    centered = _center_kernel(kernel if cka_kernel is None else cka_kernel)
    return Space(
        neighbours=[kernel_neighbours(kernel, k)],
        kernel=centered,
        kernel_norm=centered.double().norm().item(),
    )


def _cka(a: Space, i: int, b: Space, j: int) -> float:
    if a.has_features and b.has_features:
        cross = torch.linalg.matrix_norm((a.centered[i].T @ b.centered[j]).double()) ** 2
        return (cross / (a.gram_norm[i] * b.gram_norm[j])).item()
    if a.has_features or b.has_features:
        feat, fi, ker = (a, i, b) if a.has_features else (b, j, a)
        x = feat.centered[fi]
        hsic = (x * (ker.kernel @ x)).sum().double()
        return (hsic / (feat.gram_norm[fi] * ker.kernel_norm)).item()
    return ((a.kernel * b.kernel).sum().double() / (a.kernel_norm * b.kernel_norm)).item()


def _procrustes(a: Space, i: int, b: Space, j: int) -> float:
    """Nuclear norm of X'Y for centred, Frobenius-normalised X and Y, in [0, 1].
    The ReSi distance is sqrt(2 - 2 * similarity)."""
    cross = (a.centered[i].T @ b.centered[j]).double()
    return (torch.linalg.matrix_norm(cross, ord="nuc") / (a.fro[i] * b.fro[j])).item()


def pair_score(measure: str, a: Space, i: int, b: Space, j: int) -> float:
    if measure == "mknn":
        return mutual_knn(a.neighbours[i], b.neighbours[j])
    if measure == "ranksim":
        return rank_similarity(a.neighbours[i], b.neighbours[j])
    if measure == "cka":
        return _cka(a, i, b, j)
    if measure == "procrustes":
        return _procrustes(a, i, b, j)
    raise ValueError(f"unknown measure {measure}")


def available(measure: str, a: Space, b: Space) -> bool:
    if measure == "procrustes":
        return a.has_features and b.has_features
    return measure in MEASURES


def grid(measure: str, a: Space, b: Space) -> np.ndarray:
    """Score for every pair of layers."""
    return np.array(
        [[pair_score(measure, a, i, b, j) for j in range(b.n_layers)] for i in range(a.n_layers)]
    )


def compare(
    a: Space,
    b: Space,
    measures: tuple[str, ...] = MEASURES,
    n_perm: int = 10,
    seed: int = 0,
    progress: Callable | None = None,
) -> dict[str, dict]:
    """Best layer pair, raw score and permutation-calibrated score for each measure.

    The null re-pairs the rows of ``b`` and takes the maximum over the whole layer grid
    again, so the choice of the best layer pair is calibrated too.
    """
    g = torch.Generator().manual_seed(seed)
    n = a.neighbours[0].shape[0]
    measures = tuple(m for m in measures if available(m, a, b))
    observed = {m: grid(m, a, b) for m in measures}
    null = {m: [] for m in measures}
    for _ in range(n_perm):
        perm = torch.randperm(n, generator=g).to(a.neighbours[0].device)
        shuffled = b.permuted(perm)
        for m in measures:
            null[m].append(grid(m, a, shuffled).max())
        if progress is not None:
            progress()
    out = {}
    for m in measures:
        values = observed[m]
        i, j = np.unravel_index(values.argmax(), values.shape)
        null_values = np.array(null[m])
        null_mean = float(null_values.mean()) if n_perm else float("nan")
        null_std = float(null_values.std(ddof=1)) if n_perm > 1 else float("nan")
        score = float(values[i, j])
        out[m] = {
            "score": score,
            "null": null_mean,
            "null_std": null_std,
            "calibrated": score - null_mean,
            "z": (score - null_mean) / null_std if null_std > 0 else float("nan"),
            "layer_a": int(i),
            "layer_b": int(j),
        }
    return out
