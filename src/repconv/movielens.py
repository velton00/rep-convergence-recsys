"""MovieLens-1M as time-ordered interaction sequences with a leave-one-out split.

Every rating counts as an interaction. Items are numbered 1..n_items (0 is padding);
for every user the last interaction goes to test, the one before it to validation and
the rest to training.
"""

import re
import urllib.request
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ARTICLES = ("The", "A", "An", "L'", "Le", "La", "Les", "Il", "El", "Das", "Der", "Die")


@dataclass
class SeqData:
    movie_ids: np.ndarray  # original MovieID of item i at position i - 1
    texts: list[str]  # description of item i at position i - 1
    train: list[np.ndarray]  # per user, items in time order
    valid: np.ndarray  # per user, the held-out validation item
    test: np.ndarray  # per user, the held-out test item

    @property
    def n_items(self) -> int:
        return len(self.movie_ids)

    @property
    def n_users(self) -> int:
        return len(self.train)

    def history(self, split: str) -> list[np.ndarray]:
        """Items a model may see before predicting the target of ``split``."""
        if split == "valid":
            return self.train
        return [np.append(seq, v) for seq, v in zip(self.train, self.valid, strict=True)]

    def target(self, split: str) -> np.ndarray:
        return self.valid if split == "valid" else self.test

    def item_counts(self) -> np.ndarray:
        """Training interactions per item, indexed like the items (position 0 is padding)."""
        return np.bincount(np.concatenate(self.train), minlength=self.n_items + 1)


def shuffle_train(data: SeqData, seed: int = 0) -> SeqData:
    """The same data with every training history in random order: what remains is which
    items a user took, not in which order."""
    rng = np.random.default_rng(seed)
    return replace(data, train=[rng.permutation(s) for s in data.train])


def split_users(data: SeqData, parts: int = 2, seed: int = 0) -> list[SeqData]:
    """Disjoint groups of users of about equal size; items keep their numbering."""
    group = np.random.default_rng(seed).permutation(data.n_users) % parts
    out = []
    for g in range(parts):
        idx = np.flatnonzero(group == g)
        train = [data.train[i] for i in idx]
        out.append(replace(data, train=train, valid=data.valid[idx], test=data.test[idx]))
    return out


def download(root: str | Path) -> Path:
    """Directory with ratings.dat and movies.dat, downloaded from GroupLens if missing."""
    root = Path(root)
    folder = root / "ml-1m"
    if (folder / "ratings.dat").exists():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "ml-1m.zip"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    return folder


def read_ratings(folder: Path) -> pd.DataFrame:
    return pd.read_csv(
        folder / "ratings.dat",
        sep="::",
        engine="python",
        names=["user", "movie", "rating", "ts"],
    )


def read_movies(folder: Path) -> pd.DataFrame:
    return pd.read_csv(
        folder / "movies.dat",
        sep="::",
        engine="python",
        names=["movie", "title", "genres"],
        encoding="latin-1",
    )


def readable_title(title: str) -> str:
    """'Terminator, The (1984)' -> 'The Terminator (1984)'."""
    pattern = r"^(.*?), (" + "|".join(re.escape(a) for a in ARTICLES) + r")(\s*\(.*)$"
    m = re.match(pattern, title)
    if not m:
        return title
    head, article, rest = m.groups()
    sep = "" if article.endswith("'") else " "
    return f"{article}{sep}{head}{rest}"


def movie_text(title: str, genres: str) -> str:
    return f"{readable_title(title)}. Genres: {', '.join(genres.split('|'))}."


def load_ml1m(
    root: str | Path, min_item_count: int = 5, user_fraction: float = 1.0, seed: int = 0
) -> SeqData:
    """Leave-one-out split of MovieLens-1M.

    Items with fewer than ``min_item_count`` ratings are dropped. ``user_fraction`` keeps a
    random subset of users; subsets for the same seed are nested, and the item numbering
    is the same for every fraction.
    """
    folder = download(root)
    ratings = read_ratings(folder)
    counts = ratings["movie"].value_counts()
    ratings = ratings[ratings["movie"].map(counts) >= min_item_count]

    movies = read_movies(folder).set_index("movie")
    movie_ids = np.sort(ratings["movie"].unique())
    index = {m: i + 1 for i, m in enumerate(movie_ids)}
    texts = [movie_text(movies.at[m, "title"], movies.at[m, "genres"]) for m in movie_ids]

    if user_fraction < 1.0:
        users = np.sort(ratings["user"].unique())
        order = np.random.default_rng(seed).permutation(users)
        keep = order[: max(1, round(user_fraction * len(users)))]
        ratings = ratings[ratings["user"].isin(keep)]

    ratings = ratings.sort_values(["user", "ts"], kind="stable")
    train, valid, test = [], [], []
    for _, group in ratings.groupby("user", sort=True):
        items = group["movie"].map(index).to_numpy()
        if len(items) < 3:
            continue
        train.append(items[:-2])
        valid.append(items[-2])
        test.append(items[-1])
    return SeqData(movie_ids, texts, train, np.array(valid), np.array(test))
