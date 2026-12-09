import numpy as np
import pytest
import torch

from repconv.analysis import noise_corrected, r_squared, truncate, window_centre


def test_truncate_keeps_mean_and_top_directions():
    g = torch.Generator().manual_seed(0)
    basis = torch.linalg.qr(torch.randn(8, 8, generator=g))[0]
    scales = torch.tensor([10.0, 5.0, 1.0, 0.5, 0.1, 0.1, 0.1, 0.1])
    z = torch.randn(500, 8, generator=g)
    z = (z - z.mean(0)) / z.std(0)
    x = 3.0 + (z * scales) @ basis.T
    full = truncate(x, 8)
    assert torch.allclose(full, x, atol=1e-4)
    two = truncate(x, 2)
    assert torch.allclose(two.mean(0), x.mean(0), atol=1e-4)
    centred = (two - two.mean(0)).double()
    _, s, vh = torch.linalg.svd(centred, full_matrices=False)
    assert s[2] < 1e-5 * s[0]  # rank two up to float32 rounding
    # the kept directions are the two strongest ones
    overlap = (vh[:2] @ basis[:, :2].double()).norm(dim=0)
    assert torch.allclose(overlap, torch.ones(2, dtype=torch.float64), atol=1e-2)


def test_window_centre():
    assert window_centre([0, 0, 1, 0, 0]) == 2.0
    assert window_centre([5, 1, 1, 1, 9]) == pytest.approx((0 * 4 + 4 * 8) / 12)
    assert window_centre([1.0, 2.0, 3.0]) == pytest.approx((1 * 1 + 2 * 2) / 3)
    assert np.isnan(window_centre([0.3, 0.3]))


def test_noise_corrected():
    assert noise_corrected(0.3, 0.4, 0.9) == pytest.approx(0.5)
    out = noise_corrected([0.2, 0.4], [0.4, 0.4], [0.4, 0.4])
    assert out.tolist() == pytest.approx([0.5, 1.0])


def test_r_squared():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(50), rng.normal(size=50)])
    y = 2 + 3 * x[:, 1]
    assert r_squared(x, y) == pytest.approx(1.0)
    assert r_squared(x[:, :1], y) == pytest.approx(0.0)
