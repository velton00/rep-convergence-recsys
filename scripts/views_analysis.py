"""Comparisons for the window experiments (scripts/run_views.py); CPU, minutes.

Usage:
    python scripts/views_analysis.py --data data --views results/views \
        --main results/movielens [--groups ...]

Writes results/views/similarity.csv with the columns of similarity_extra.csv
(``group``, ``a``, ``b``, ``measure``, scores). ``--groups`` recomputes only the named
groups and keeps the rows of the others.

``fingerprint``  Item2Vec with every training window and SASRec on short or shuffled
                 histories against PMI over windows of 1 to 200 positions and the whole
                 history (alpha = 0.75), as the fingerprint group of the main run.
``families``     the same runs against MF, Item2Vec and SASRec of the main run (d = 64,
                 all users), with all four measures.
``pairs``        seed copies within every family of the window and order runs, the
                 denominator of the noise correction.
``halves``       MF, Item2Vec and SASRec trained on two disjoint halves of the users,
                 compared with each other within and across halves, and with PMI of each
                 half and of all users, on the items both halves rated at least 5 times.
``reference``    the main runs trained on 50 % and 100 % of the users on the same items,
                 for scale.
"""

import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from repconv import similarity as sim
from repconv.metrics import chance_level
from repconv.movielens import load_ml1m, split_users
from repconv.pmi import pmi_matrix, window_pmi_matrix

GROUPS = ("fingerprint", "families", "pairs", "halves", "reference")
WHOLE = 0
WINDOWS = (1, 2, 3, 5, 10, 20, 50, 100, 200, WHOLE)
ALPHA = 0.75
HALF_WINDOW = 20
MAIN_D64 = re.compile(r"^(?:mf|item2vec|sasrec)_d64_f1_s\d+$")
HALF = re.compile(r"_half\d_s\d+$")


def window_name(window: int) -> str:
    return f"pmi_w{'all' if window == WHOLE else window}_a{ALPHA:g}"


def family(run: str) -> str:
    return re.sub(r"_s\d+$", "", run)


def load_runs(folder: Path) -> dict[str, torch.Tensor]:
    return {
        path.stem: torch.load(path, weights_only=False, map_location="cpu")["vectors"]
        for path in sorted((folder / "embeddings").glob("*.pt"))
    }


def write(rows: list[dict], groups: tuple[str, ...], path: Path) -> pd.DataFrame:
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
    p.add_argument("--views", default="results/views")
    p.add_argument("--main", default="results/movielens")
    p.add_argument("--groups", nargs="+", default=list(GROUPS), choices=GROUPS)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--n-perm", type=int, default=10)
    p.add_argument("--min-count", type=int, default=5, help="ratings per half to keep an item")
    args = p.parse_args()
    views, k, groups = Path(args.views), args.k, tuple(args.groups)

    data = load_ml1m(args.data)
    view_runs = load_runs(views)
    main_runs = load_runs(Path(args.main))
    windows_order = [r for r in view_runs if not HALF.search(r)]
    halves = [r for r in view_runs if HALF.search(r)]
    main_d64 = [r for r in main_runs if MAIN_D64.match(r)]

    def space(x: torch.Tensor, items=None) -> sim.Space:
        x = F.normalize(x.float(), dim=-1)
        return sim.feature_space(x if items is None else x[items], k)

    rows = []

    def record(group, a, b, sa, sb, measures=("mknn",)) -> None:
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

    spaces = {r: space(view_runs[r]) for r in windows_order}

    if "fingerprint" in groups:
        longest = max(len(s) for s in data.train)
        for w in WINDOWS:
            m = window_pmi_matrix(data.train, data.n_items, w if w != WHOLE else longest, ALPHA)
            ref = sim.Space([sim.kernel_neighbours(m, k)])
            for run in tqdm(windows_order, desc=window_name(w)):
                record("fingerprint", run, window_name(w), spaces[run], ref, ("mknn", "ranksim"))

    if "families" in groups:
        main_spaces = {r: space(main_runs[r]) for r in main_d64}
        for run in tqdm(windows_order, desc="families"):
            for ref in main_d64:
                record("families", run, ref, spaces[run], main_spaces[ref], sim.MEASURES)

    if "pairs" in groups:
        for fam in sorted({family(r) for r in windows_order}):
            members = sorted(r for r in windows_order if family(r) == fam)
            for a, b in itertools.combinations(members, 2):
                record("pairs", a, b, spaces[a], spaces[b], ("mknn", "cka"))

    if {"halves", "reference"} & set(groups):
        parts = split_users(data, parts=2, seed=0)
        counts = np.stack([part.item_counts()[1:] for part in parts])
        items = torch.from_numpy(np.flatnonzero((counts >= args.min_count).all(axis=0)))
        print(f"{len(items)} items rated at least {args.min_count} times in both halves")

    if "halves" in groups:
        half_spaces = {r: space(view_runs[r], items) for r in halves}
        for a, b in tqdm(list(itertools.combinations(sorted(halves), 2)), desc="halves"):
            record("halves", a, b, half_spaces[a], half_spaces[b])
        rows_idx = items
        sources = {"half0": parts[0].train, "half1": parts[1].train, "all": data.train}
        for source, train in sources.items():
            user = pmi_matrix(train, data.n_items, ALPHA)[rows_idx][:, rows_idx]
            near = window_pmi_matrix(train, data.n_items, HALF_WINDOW, ALPHA)[rows_idx][:, rows_idx]
            refs = {
                f"pmi_user_{source}": sim.Space([sim.kernel_neighbours(user, k)]),
                f"pmi_w{HALF_WINDOW}_{source}": sim.Space([sim.kernel_neighbours(near, k)]),
            }
            for ref, ref_space in refs.items():
                for run in halves:
                    record("halves", run, ref, half_spaces[run], ref_space)

    if "reference" in groups:
        names = sorted(
            r for r in main_runs if re.match(r"^(?:mf|item2vec|sasrec)_d64_f(?:0\.5|1)_s\d+$", r)
        )
        ref_spaces = {r: space(main_runs[r], items) for r in names}
        for a, b in tqdm(list(itertools.combinations(names, 2)), desc="reference"):
            record("reference", a, b, ref_spaces[a], ref_spaces[b])

    out = write(rows, groups, views / "similarity.csv")
    print(f"{len(rows)} new rows, {len(out)} in {views / 'similarity.csv'}")


if __name__ == "__main__":
    main()
