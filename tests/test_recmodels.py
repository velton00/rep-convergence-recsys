import math

import numpy as np
import pytest
import torch

from repconv.movielens import SeqData
from repconv.recmodels import (
    TrainConfig,
    evaluate,
    left_pad,
    sampled_pairs,
    skipgram_pairs,
    train,
)


def _toy(n_users=40, n_items=12, length=8, seed=0):
    """Users walk through the items in a cycle, so the next item is predictable."""
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n_users):
        start = rng.integers(n_items)
        seqs.append(np.array([(start + t) % n_items + 1 for t in range(length)]))
    return SeqData(
        movie_ids=np.arange(1, n_items + 1),
        texts=[f"item {i}" for i in range(1, n_items + 1)],
        train=[s[:-2] for s in seqs],
        valid=np.array([s[-2] for s in seqs]),
        test=np.array([s[-1] for s in seqs]),
    )


def test_left_pad():
    out = left_pad([np.array([1, 2, 3]), np.array([4])], 2)
    assert out.tolist() == [[2, 3], [0, 4]]


def test_evaluate_with_oracle_and_constant_scores():
    data = _toy()

    def oracle(users, split):
        s = torch.zeros(len(users), data.n_items + 1)
        s[torch.arange(len(users)), torch.from_numpy(data.target(split)[users])] = 1.0
        return s

    assert evaluate(oracle, data, "test")["ndcg@10"] == pytest.approx(1.0)

    def worst(users, split):
        s = torch.ones(len(users), data.n_items + 1)
        s[torch.arange(len(users)), torch.from_numpy(data.target(split)[users])] = -1.0
        return s

    assert evaluate(worst, data, "valid", k=2)["recall@2"] == 0.0


def test_skipgram_pairs_stay_within_window():
    seq = np.array([1, 2, 3, 4, 5])
    pairs = skipgram_pairs([seq], window=2, rng=np.random.default_rng(0))
    pos = {v: i for i, v in enumerate(seq)}
    assert all(1 <= abs(pos[a] - pos[b]) <= 2 for a, b in pairs)


@pytest.mark.parametrize("model", ["mf", "item2vec", "sasrec"])
def test_training_runs_and_learns(model):
    data = _toy()
    cfg = TrainConfig(
        model=model,
        dim=16,
        epochs=30,
        lr=2e-2,
        batch_size=64,
        patience=30,
        max_len=8,
        window=2,
        dropout=0.0,
    )
    _, vectors, metrics = train(data, cfg)
    assert vectors.shape == (data.n_items, 16)
    assert torch.isfinite(vectors).all()
    for key in ("valid_ndcg@10", "test_ndcg@10", "test_recall@10"):
        assert 0.0 <= metrics[key] <= 1.0 and not math.isnan(metrics[key])
    if model == "sasrec":  # the cycle is learnable from the previous item
        assert metrics["test_ndcg@10"] > 0.5


def test_sampled_pairs_stay_in_window():
    rng = np.random.default_rng(0)
    seq = np.arange(1, 31)  # the item number tells its position
    pairs = sampled_pairs([seq, np.array([7])], window=2, contexts=50, rng=rng)
    assert len(pairs) == 30 * 50  # a history of one item gives no pairs
    assert set((pairs[:, 1] - pairs[:, 0]).tolist()) == {-2, -1, 1, 2}


def test_sampled_pairs_whole_history_stays_within_user():
    rng = np.random.default_rng(0)
    a, b = np.arange(1, 11), np.arange(101, 111)
    pairs = sampled_pairs([a, b], window=0, contexts=40, rng=rng)
    assert ((pairs[:, 0] <= 10) == (pairs[:, 1] <= 10)).all()
    assert (pairs[:, 0] != pairs[:, 1]).all()
    assert np.abs(pairs[:, 0] - pairs[:, 1]).max() == 9  # reaches the far end


def test_item2vec_with_whole_history_contexts_trains():
    data = _toy()
    cfg = TrainConfig(model="item2vec", dim=8, epochs=2, window=0, contexts=4, batch_size=64)
    _, vectors, metrics = train(data, cfg)
    assert vectors.shape == (data.n_items, 8)
    assert math.isfinite(metrics["test_ndcg@10"])
