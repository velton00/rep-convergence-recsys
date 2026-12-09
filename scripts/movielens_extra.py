"""Extra comparisons from the saved item embeddings of the MovieLens run; CPU, minutes.

Usage:
    python scripts/movielens_extra.py --data data --results results/movielens [--groups ...]

The main run (scripts/run_movielens.py) leaves several questions open; this script adds
the comparisons that answer them and writes similarity_extra.csv next to similarity.csv,
with the same columns plus ``group``. ``--groups`` recomputes only the named groups and
keeps the rows of the others.

``fractions``    models trained on 10-100 % of users compared with each other on the
                 items every share has seen at least 5 times: do architectures agree
                 more when they see more data?
``baselines``    representations of the movie descriptions built without any network:
                 multi-hot genres and TF-IDF of the words (title, year, genres). Compared
                 with PMI and every recommendation run, they show how much of the
                 language model alignment the description words alone explain.
``window``       PMI of films watched within 5 positions of each other, the statistic
                 that Item2Vec with window 5 factorises (Levy & Goldberg, 2014), next to
                 the user-level PMI of the main run.
``fingerprint``  every full-data run against PMI over windows of 1 to 200 positions and
                 the whole history (alpha = 0.75): which co-viewing window a model
                 reproduces best.
``truncation``   runs of width d reduced to their top 16 or 32 principal directions
                 (plus the mean) and compared again across architectures and seeds: do
                 wide models disagree only in weak directions?
"""

import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from tqdm import tqdm

from repconv import similarity as sim
from repconv.analysis import truncate
from repconv.metrics import chance_level
from repconv.movielens import download, load_ml1m, read_movies
from repconv.pmi import pmi_matrix, ppmi, window_pmi_matrix

GROUPS = ("fractions", "window", "baselines", "fingerprint", "truncation")
PMI_ALPHAS = (1.0, 0.75)
WINDOW = 5
WHOLE = 0  # window value that means the whole history
FINGERPRINT_WINDOWS = (1, 2, 3, 5, 10, 20, 50, 100, 200, WHOLE)
FINGERPRINT_ALPHA = 0.75
TRUNCATION_RANKS = (16, 32)
MODELS = ("mf", "item2vec", "sasrec")


def window_name(window: int, alpha: float) -> str:
    return f"pmi_w{'all' if window == WHOLE else window}_a{alpha:g}"


def genre_vectors(movie_ids: np.ndarray, folder: Path, seed: int = 0) -> torch.Tensor:
    """Multi-hot genres. Many films share a genre set, so a 1e-4 jitter breaks the ties
    at random instead of by item index."""
    movies = read_movies(folder).set_index("movie")
    sets = [movies.at[m, "genres"].split("|") for m in movie_ids]
    names = sorted({g for s in sets for g in s})
    x = torch.zeros(len(sets), len(names))
    for i, s in enumerate(sets):
        x[i, [names.index(g) for g in s]] = 1.0
    g = torch.Generator().manual_seed(seed)
    return x + 1e-4 * torch.randn(x.shape, generator=g)


def tfidf_vectors(texts: list[str]) -> torch.Tensor:
    """TF-IDF of lower-case words with idf = log(N / df): words shared by every
    description ('genres') get zero weight."""
    docs = [re.findall(r"[a-z0-9]+", t.lower()) for t in texts]
    vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in d}))}
    rows = np.concatenate([np.full(len(d), i) for i, d in enumerate(docs)])
    cols = np.array([vocab[w] for d in docs for w in d])
    tf = sp.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(docs), len(vocab)))
    tf.sum_duplicates()
    df = np.asarray((tf > 0).sum(0)).ravel()
    x = tf.multiply(np.log(len(docs) / df)[None, :]).tocsr()
    keep = np.flatnonzero(np.asarray(x.sum(0)).ravel() > 0)
    return torch.from_numpy(x[:, keep].toarray().astype(np.float32))


def write(rows: list[dict], groups: tuple[str, ...], path: Path) -> pd.DataFrame:
    """Replace the rows of ``groups`` in ``path`` and keep the others."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["group"].isin(groups)], new], ignore_index=True)
    order = {g: i for i, g in enumerate(GROUPS)}
    new = new.sort_values("group", key=lambda s: s.map(order), kind="stable")
    new.to_csv(path, index=False)
    return new


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", default="data")
    p.add_argument("--results", default="results/movielens")
    p.add_argument("--groups", nargs="+", default=list(GROUPS), choices=GROUPS)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--n-perm", type=int, default=10)
    p.add_argument("--fraction-dim", type=int, default=64)
    args = p.parse_args()
    results, k, groups = Path(args.results), args.k, tuple(args.groups)

    data = load_ml1m(args.data)
    runs = {
        path.stem: torch.load(path, weights_only=True)
        for path in sorted((results / "embeddings").glob("*.pt"))
    }
    meta = pd.DataFrame([r["metrics"] for r in runs.values()]).set_index("run")
    full_runs = meta.index[meta["fraction"] == 1.0].tolist()

    def space(x: torch.Tensor, items=None) -> sim.Space:
        x = F.normalize(x.float(), dim=-1)
        return sim.feature_space(x if items is None else x[items], k)

    rows = []

    def record(group, a, b, sa, sb, measures=sim.MEASURES) -> None:
        n = sa.neighbours[0].shape[0]
        for measure, r in sim.compare(sa, sb, measures=measures, n_perm=args.n_perm).items():
            rows.append(
                {
                    "group": group,
                    "a": a,
                    "b": b,
                    "measure": measure,
                    "n_items": n,
                    "k": k,
                    "chance": chance_level(n, k),
                    **r,
                }
            )

    rec_spaces = {name: space(runs[name]["vectors"]) for name in full_runs}

    # --- fractions: recommendation runs against each other on the shared items
    fractions = sorted(meta["fraction"].unique())
    small = load_ml1m(args.data, user_fraction=fractions[0]).item_counts()[1:]
    subset = torch.from_numpy(np.flatnonzero(small >= 5))
    frac = meta[meta["dim"] == args.fraction_dim]
    frac_spaces = {}
    if {"fractions", "baselines"} & set(groups):
        frac_spaces = {name: space(runs[name]["vectors"], subset) for name in frac.index}
    if "fractions" in groups:
        pairs = [
            (a, b)
            for f in fractions
            for a, b in itertools.combinations(frac.index[frac["fraction"] == f], 2)
        ]
        for a, b in tqdm(pairs, desc="fractions"):
            record("fractions", f"{a}@subset", f"{b}@subset", frac_spaces[a], frac_spaces[b])

    # --- references: user-level PMI of the main run and windowed PMI
    refs = {}
    if {"window", "baselines"} & set(groups):
        for alpha in PMI_ALPHAS:
            m = pmi_matrix(data.train, data.n_items, alpha=alpha)
            refs[f"pmi_a{alpha:g}"] = sim.kernel_space(m, k, cka_kernel=ppmi(m))
            w = window_pmi_matrix(data.train, data.n_items, window=WINDOW, alpha=alpha)
            refs[window_name(WINDOW, alpha)] = sim.kernel_space(w, k, cka_kernel=ppmi(w))
    if "window" in groups:
        for alpha in PMI_ALPHAS:
            name = window_name(WINDOW, alpha)
            record("window", name, f"pmi_a{alpha:g}", refs[name], refs[f"pmi_a{alpha:g}"])
            for run in tqdm(full_runs, desc=name):
                record("window", run, name, rec_spaces[run], refs[name])

    # --- baselines from the descriptions alone
    if "baselines" in groups:
        baselines = {
            "genres": genre_vectors(data.movie_ids, download(args.data)),
            "tfidf": tfidf_vectors(data.texts),
        }
        base_spaces = {name: space(x) for name, x in baselines.items()}
        record("baselines", "genres", "tfidf", base_spaces["genres"], base_spaces["tfidf"])
        for name, bspace in base_spaces.items():
            for ref, rspace in refs.items():
                record("baselines", name, ref, bspace, rspace)
            for run in tqdm(full_runs, desc=name):
                record("baselines", name, run, bspace, rec_spaces[run])
            sub_space = space(baselines[name], subset)
            for run in tqdm(frac.index, desc=f"{name} fractions"):
                record("baselines", name, f"{run}@subset", sub_space, frac_spaces[run])

    # --- fingerprint: every full-data run against PMI over windows of growing width
    if "fingerprint" in groups:
        longest = max(len(s) for s in data.train)
        for w in FINGERPRINT_WINDOWS:
            m = window_pmi_matrix(
                data.train, data.n_items, window=w if w != WHOLE else longest,
                alpha=FINGERPRINT_ALPHA,
            )  # fmt: skip
            ref = sim.Space([sim.kernel_neighbours(m, k)])
            name = window_name(w, FINGERPRINT_ALPHA)
            for run in tqdm(full_runs, desc=name):
                record("fingerprint", run, name, rec_spaces[run], ref, ("mknn", "ranksim"))

    # --- truncation: wide runs reduced to their strongest directions
    if "truncation" in groups:
        dims = sorted(meta.loc[full_runs, "dim"].unique())
        seeds = sorted(meta.loc[full_runs, "seed"].unique())
        for rank in TRUNCATION_RANKS:
            for d in (d for d in dims if d > rank):
                cut = {
                    (m, s): space(truncate(runs[f"{m}_d{d}_f1_s{s}"]["vectors"], rank))
                    for m in MODELS
                    for s in seeds
                }
                pairs = [
                    ((a, sa), (b, sb))
                    for a, b in itertools.combinations(MODELS, 2)
                    for sa in seeds
                    for sb in seeds
                ]
                pairs += [
                    ((m, sa), (m, sb))
                    for m in MODELS
                    for sa, sb in itertools.combinations(seeds, 2)
                ]
                for (a, sa), (b, sb) in tqdm(pairs, desc=f"rank {rank}, d {d}"):
                    record(
                        "truncation",
                        f"{a}_d{d}_f1_s{sa}@r{rank}",
                        f"{b}_d{d}_f1_s{sb}@r{rank}",
                        cut[(a, sa)],
                        cut[(b, sb)],
                        ("mknn",),
                    )

    out = write(rows, groups, results / "similarity_extra.csv")
    print(f"{len(rows)} new rows, {len(out)} in {results / 'similarity_extra.csv'}")


if __name__ == "__main__":
    main()
