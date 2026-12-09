import numpy as np

from repconv.movielens import (
    SeqData,
    load_ml1m,
    movie_text,
    readable_title,
    shuffle_train,
    split_users,
)

RATINGS = [
    # user, movie, rating, time
    (1, 10, 5, 3),
    (1, 20, 4, 1),
    (1, 30, 3, 2),
    (1, 40, 4, 4),
    (2, 10, 3, 1),
    (2, 30, 4, 2),
    (2, 20, 5, 3),
    (3, 20, 2, 5),
    (3, 10, 1, 6),
    (3, 30, 4, 7),
    (3, 50, 4, 8),
]
MOVIES = [
    (10, "Terminator, The (1984)", "Action|Sci-Fi"),
    (20, "Toy Story (1995)", "Animation|Children's"),
    (30, "Enfants du paradis, Les (1945)", "Drama"),
    (40, "Aliens (1986)", "Action"),
    (50, "Heat (1995)", "Crime"),
]


def _write(root):
    folder = root / "ml-1m"
    folder.mkdir()
    (folder / "ratings.dat").write_text("\n".join("::".join(map(str, r)) for r in RATINGS))
    (folder / "movies.dat").write_text(
        "\n".join("::".join(map(str, m)) for m in MOVIES), encoding="latin-1"
    )


def test_titles():
    assert readable_title("Terminator, The (1984)") == "The Terminator (1984)"
    assert readable_title("Enfants du paradis, Les (1945)") == "Les Enfants du paradis (1945)"
    assert readable_title("Toy Story (1995)") == "Toy Story (1995)"
    assert movie_text("Heat (1995)", "Action|Crime") == "Heat (1995). Genres: Action, Crime."


def test_leave_one_out_in_time_order(tmp_path):
    _write(tmp_path)
    data = load_ml1m(tmp_path, min_item_count=2)
    # movies 40 and 50 have one rating each and are dropped; 10, 20, 30 become 1, 2, 3
    assert data.movie_ids.tolist() == [10, 20, 30]
    assert data.texts[0] == "The Terminator (1984). Genres: Action, Sci-Fi."
    assert data.train[0].tolist() == [2] and data.valid[0] == 3 and data.test[0] == 1
    assert data.train[1].tolist() == [1] and data.valid[1] == 3 and data.test[1] == 2
    assert data.history("test")[0].tolist() == [2, 3]
    assert data.item_counts().tolist() == [0, 1, 2, 0]


def test_user_fraction_keeps_item_numbering(tmp_path):
    _write(tmp_path)
    full = load_ml1m(tmp_path, min_item_count=2)
    part = load_ml1m(tmp_path, min_item_count=2, user_fraction=0.5)
    assert part.movie_ids.tolist() == full.movie_ids.tolist()
    assert part.n_users < full.n_users


def _seq_data(n_users=10):
    """User u watched items 1+u..5+u, then 10+u (validation) and 11+u (test)."""
    return SeqData(
        movie_ids=np.arange(1, 21),
        texts=["x"] * 20,
        train=[np.arange(1, 6) + u for u in range(n_users)],
        valid=np.arange(n_users) + 10,
        test=np.arange(n_users) + 11,
    )


def test_shuffle_train_keeps_the_items():
    data = _seq_data()
    shuffled = shuffle_train(data, seed=0)
    assert [sorted(s.tolist()) for s in shuffled.train] == [s.tolist() for s in data.train]
    assert any((a != b).any() for a, b in zip(shuffled.train, data.train, strict=True))


def test_split_users_is_disjoint_and_keeps_targets():
    data = _seq_data()
    halves = split_users(data, parts=2, seed=0)
    assert [h.n_users for h in halves] == [5, 5]
    assert sorted(int(v) for h in halves for v in h.valid) == data.valid.tolist()
    for h in halves:
        for seq, valid, test in zip(h.train, h.valid, h.test, strict=True):
            assert valid == seq[0] + 9 and test == seq[0] + 10
