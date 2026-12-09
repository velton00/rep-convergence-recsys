import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F

from repconv import similarity as sim


def _data(n=300, d=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = F.normalize(torch.randn(n, d, generator=g), dim=-1)
    y = F.normalize(
        x @ torch.randn(d, 16, generator=g) + 0.5 * torch.randn(n, 16, generator=g), dim=-1
    )
    return x, y


def test_neighbour_measures_match_brute_force():
    x, y = _data()
    a, b = sim.neighbours(x, 10), sim.neighbours(y, 10)
    sets = [(set(p.tolist()), set(q.tolist())) for p, q in zip(a, b, strict=True)]
    expected = np.mean([len(p & q) / 10 for p, q in sets])
    assert abs(sim.mutual_knn(a, b) - expected) < 1e-6
    assert all(i not in s for i, (s, _) in enumerate(sets))


def test_cka_and_procrustes_match_reference_formulas():
    x, y = _data()
    a, b = sim.feature_space(x), sim.feature_space(y)
    xc, yc = (x - x.mean(0)).double(), (y - y.mean(0)).double()
    kx, ky = xc @ xc.T, yc @ yc.T
    cka = (kx * ky).sum() / (kx.norm() * ky.norm())
    assert abs(sim.pair_score("cka", a, 0, b, 0) - cka.item()) < 1e-6
    xn, yn = (xc / xc.norm()).numpy(), (yc / yc.norm()).numpy()
    yp = np.pad(yn, ((0, 0), (0, xn.shape[1] - yn.shape[1])))
    _, nuc = scipy.linalg.orthogonal_procrustes(yp, xn)
    assert abs(sim.pair_score("procrustes", a, 0, b, 0) - nuc) < 1e-6


def test_kernel_cka_equals_feature_cka():
    x, y = _data()
    feature = sim.pair_score("cka", sim.feature_space(x), 0, sim.feature_space(y), 0)
    kernel = sim.pair_score("cka", sim.feature_space(x), 0, sim.kernel_space(y @ y.T), 0)
    assert abs(feature - kernel) < 1e-5


def test_rotation_gives_one_everywhere():
    x, _ = _data()
    q, _ = torch.linalg.qr(torch.randn(x.shape[1], x.shape[1]))
    a, b = sim.feature_space(x), sim.feature_space(x @ q)
    for m in sim.MEASURES:
        assert abs(sim.pair_score(m, a, 0, b, 0) - 1.0) < 1e-4, m


def test_rank_similarity_bounds():
    idx = torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    assert abs(sim.rank_similarity(idx, idx) - 1.0) < 1e-6
    swapped = idx[:, [1, 0, 2]]
    assert 0.0 < sim.rank_similarity(idx, swapped) < 1.0
    assert sim.rank_similarity(idx[:, :1], idx[:, 1:2]) == 0.0


def test_permuted_space_matches_recomputation():
    x, y = _data()
    space = sim.feature_space(y)
    perm = torch.randperm(len(y))
    moved, fresh = space.permuted(perm), sim.feature_space(y[perm])
    assert torch.equal(moved.neighbours[0].sort(1).values, fresh.neighbours[0].sort(1).values)
    a = sim.feature_space(x)
    for m in sim.MEASURES:
        assert abs(sim.pair_score(m, a, 0, moved, 0) - sim.pair_score(m, a, 0, fresh, 0)) < 1e-5


def test_calibration_removes_chance_level():
    g = torch.Generator().manual_seed(1)
    x = F.normalize(torch.randn(400, 32, generator=g), dim=-1)
    y = F.normalize(torch.randn(400, 32, generator=g), dim=-1)
    out = sim.compare(sim.feature_space(x), sim.feature_space(y), n_perm=8)
    for m, r in out.items():
        assert abs(r["calibrated"]) < 4 * r["null_std"] + 1e-3, m
    related = sim.compare(*(sim.feature_space(v) for v in _data()), n_perm=8)
    assert all(r["z"] > 5 for r in related.values())


def test_best_layer_is_found():
    x, y = _data()
    noise = F.normalize(torch.randn_like(x), dim=-1)
    layers = torch.stack([noise, x, noise], dim=1)
    out = sim.compare(sim.feature_space(layers), sim.feature_space(y), n_perm=2)
    assert all(r["layer_a"] == 1 for r in out.values())
