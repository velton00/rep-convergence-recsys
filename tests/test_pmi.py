import math

import numpy as np
import torch

from repconv.pmi import cooccurrence, pmi_matrix, ppmi, window_cooccurrence, window_pmi_matrix

# four users over three items
TRAIN = [np.array([1, 2]), np.array([1, 2, 2]), np.array([1, 3]), np.array([3])]


def test_cooccurrence_counts_users_once():
    pairs, counts = cooccurrence(TRAIN, 3)
    assert counts.tolist() == [3, 2, 2]
    assert pairs[0, 1] == 2 and pairs[0, 2] == 1 and pairs[1, 2] == 0


def test_pmi_by_hand():
    pmi = pmi_matrix(TRAIN, 3)
    # P(1,2) = 2/4, P(1) = 3/4, P(2) = 2/4
    assert abs(pmi[0, 1].item() - math.log((2 / 4) / ((3 / 4) * (2 / 4)))) < 1e-6
    assert pmi[1, 2].item() == -math.inf
    assert torch.isinf(pmi.diagonal()).all()
    assert torch.allclose(pmi, pmi.T)


def test_window_counts_only_close_pairs():
    pairs, counts = window_cooccurrence([np.array([1, 2, 3])], 3, window=1)
    assert pairs.tolist() == [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
    assert counts.tolist() == [1, 2, 1]
    pairs, _ = window_cooccurrence([np.array([1, 2, 3]), np.array([2])], 3, window=2)
    assert pairs[0, 2] == 1 and pairs[2, 0] == 1


def test_window_pmi_by_hand():
    pmi = window_pmi_matrix(TRAIN, 3, window=1)
    # pairs (1,2) twice and (1,3) once: P(1,2) = 2/6, P(1) = 3/6, P(2) = 2/6
    assert abs(pmi[0, 1].item() - math.log((2 / 6) / ((3 / 6) * (2 / 6)))) < 1e-6
    assert pmi[1, 2].item() == -math.inf
    assert torch.allclose(pmi, pmi.T)


def test_ppmi_is_nonnegative_and_finite():
    k = ppmi(pmi_matrix(TRAIN, 3, alpha=0.75))
    assert torch.isfinite(k).all() and (k >= 0).all()
