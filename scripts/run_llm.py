"""Language models on the window ruler: which co-viewing window the text representation
of a film matches, and how that depends on how the model is read, on the text it gets and
on its size. GPU, a few hours on a Kaggle T4 x2 with internet on.

Usage:
    python scripts/run_llm.py --data data --movies-dataset <folder with links.csv and
        movies_metadata.csv> --previous <folders with the earlier embeddings> --out results/llm

1. Texts. Every film gets five descriptions (repconv.texts.VARIANTS): title with year
   alone, plus genres, plus the average rating of the training split, plus a plot
   overview from The Movies Dataset, plus plot and rating. Only films with a plot are
   compared, so that every description and every baseline has the same n.
2. Reading. Each Qwen2.5 size reads each description inside the PromptEOL prompt; for
   every layer we keep the state of the last token ("last") and the mean over the tokens
   of the film text ("mean", the pooling of the earlier BLOOMZ run).
3. Ruler. Each reading is compared, layer by layer, with PMI of the training histories
   at windows 1..200 and the whole history, with user-level PMI, with MF, Item2Vec and
   SASRec of the main run (d = 64) and with the Item2Vec window and SASRec order models
   of the views run. Mutual k-NN for every target, linear CKA for the main recommenders;
   the score is that of the best layer, calibrated by re-pairing the films with the
   maximum over layers taken again. Baselines without a neural network (genres, TF-IDF
   of the plot, rating statistics) and the recommenders themselves are put on the same
   ruler.

Outputs in --out: films.csv, similarity.csv (best layer of every comparison), layers.csv
(every layer), copies.csv (seed copies of the recommenders, for the noise correction),
models.csv, log.txt and summary.json. A rerun skips the language models already done.
"""

import argparse
import itertools
import json
import platform
import re
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm.auto import tqdm

from repconv import similarity as sim
from repconv.features import PROMPT, NonFiniteFeatures, load_language_model, prompt_features
from repconv.metrics import chance_level, prepare_features
from repconv.movielens import download, load_ml1m
from repconv.pmi import pmi_matrix, window_pmi_matrix
from repconv.texts import VARIANTS, film_table, load_plots, title_year, variant_texts
from repconv.utils import drop_hf_cache, free_gpu, slug

LANGUAGE_MODELS = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-1.5B",
    "Qwen/Qwen2.5-3B",
    "Qwen/Qwen2.5-7B",
    "Qwen/Qwen2.5-14B",
]
WHOLE = 0  # window value that means the whole history
READINGS = ("last", "mean")
# recommenders on the ruler: the main run at d = 64 and the window / order runs
RECOMMENDERS = re.compile(
    r"^(?:(?:mf|item2vec|sasrec)_d64_f1|item2vec_d64_w(?:\d+|all)|sasrec_d64_(?:len\d+|shuffled))"
    r"_s\d+$"
)
MAIN = re.compile(r"^(?:mf|item2vec|sasrec)_d64_f1_s\d+$")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data", help="folder for ml-1m (downloaded if missing)")
    p.add_argument(
        "--movies-dataset",
        default=None,
        help="folder with links.csv and movies_metadata.csv; searched in /kaggle/input if unset",
    )
    p.add_argument(
        "--previous",
        nargs="*",
        default=None,
        help="folders with the embeddings of the main and views runs; /kaggle if unset",
    )
    p.add_argument("--out", default="results/llm")
    p.add_argument("--llm", nargs="*", default=LANGUAGE_MODELS)
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--readings", nargs="+", default=list(READINGS), choices=READINGS)
    p.add_argument(
        "--windows",
        nargs="+",
        type=int,
        default=[1, 2, 3, 5, 10, 20, 50, 100, 200, WHOLE],
        help=f"PMI windows of the ruler; {WHOLE} = the whole history",
    )
    p.add_argument("--alpha", type=float, default=0.75, help="PMI smoothing of the marginals")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--n-perm", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-words", type=int, default=120, help="plots are cut to this length")
    p.add_argument("--max-hours", type=float, default=10.0, help="no new model after this")
    p.add_argument("--scratch", default="/tmp/llm_features", help="features that do not fit RAM")
    p.add_argument("--keep-weights", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------------------
# inputs


def find_movies_dataset(folder: str | None) -> Path:
    if folder:
        return Path(folder)
    found = next(Path("/kaggle/input").rglob("movies_metadata.csv"), None)
    if found is None or not (found.parent / "links.csv").exists():
        raise FileNotFoundError(
            "The Movies Dataset not found: add it as an input or pass --movies-dataset"
        )
    return found.parent


def find_runs(folders: Iterable[str]) -> dict[str, Path]:
    runs = {}
    for folder in folders:
        for path in sorted(Path(folder).rglob("*.pt")):
            if RECOMMENDERS.match(path.stem):
                runs.setdefault(path.stem, path)
    return dict(sorted(runs.items()))


def family(run: str) -> str:
    return re.sub(r"_s\d+$", "", run)


def billions(name: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)[bB]\b", name)
    return float(m.group(1)) if m else 1.0


def fits_fp32(name: str) -> bool:
    """Room for float32 weights on all GPUs and two thirds of the free RAM."""
    gpu = sum(torch.cuda.mem_get_info(i)[1] for i in range(torch.cuda.device_count()))
    room = 0.9 * gpu + 0.66 * psutil.virtual_memory().available
    return billions(name) * 1e9 * 4 < room


# ---------------------------------------------------------------------------------------
# the ruler


def space_to(space: sim.Space, device: torch.device) -> sim.Space:
    return sim.Space(
        neighbours=[x.to(device) for x in space.neighbours],
        centered=None if space.centered is None else [x.to(device) for x in space.centered],
        gram_norm=space.gram_norm,
        fro=space.fro,
        kernel=None if space.kernel is None else space.kernel.to(device),
        kernel_norm=space.kernel_norm,
    )


class Ruler:
    """Fixed targets and their re-paired copies; a candidate is scored layer by layer, so
    that only one layer of a language model is in memory at a time.

    The same permutations are used for every layer, so the null of the best layer is the
    maximum over layers of re-paired scores, as in ``similarity.compare``.
    """

    def __init__(self, targets: dict[str, sim.Space], cka: set[str], n_perm: int, seed=0):
        self.n = targets[next(iter(targets))].neighbours[0].shape[0]
        g = torch.Generator().manual_seed(seed)
        self.perms = [torch.randperm(self.n, generator=g) for _ in range(n_perm)]
        self.targets = targets
        self.measures = {t: ("mknn", "cka") if t in cka else ("mknn",) for t in targets}
        self.device = None
        self.placed = {}

    def to(self, device: torch.device) -> "Ruler":
        if device != self.device:
            self.placed = {}
            for t, space in self.targets.items():
                s = space_to(space, device)
                self.placed[t] = (s, [s.permuted(p.to(device)) for p in self.perms])
            self.device = device
        return self

    def score(self, layers: Iterable[sim.Space | None]) -> tuple[dict, dict]:
        """Scores of every layer, observed[t][m] (L,) and re-paired null[t][m] (L, n_perm);
        NaN for a layer given as None (one that is the same for every film)."""
        observed = {t: {m: [] for m in ms} for t, ms in self.measures.items()}
        null = {t: {m: [] for m in ms} for t, ms in self.measures.items()}
        for a in layers:
            for t, (space, shuffled) in self.placed.items():
                for m in self.measures[t]:
                    if a is None:
                        observed[t][m].append(float("nan"))
                        null[t][m].append([float("nan")] * len(shuffled))
                        continue
                    observed[t][m].append(sim.pair_score(m, a, 0, space, 0))
                    null[t][m].append([sim.pair_score(m, a, 0, s, 0) for s in shuffled])
        return observed, null


def summarize(observed: dict, null: dict, n: int, k: int) -> tuple[list[dict], list[dict]]:
    """Best-layer rows (calibrated as ``similarity.compare``) and per-layer rows; layers
    without a score (NaN) are left out of the maximum."""
    best_rows, layer_rows = [], []
    for t in observed:
        for m, values in observed[t].items():
            values = np.asarray(values, dtype=float)
            perms = np.asarray(null[t][m], dtype=float)  # (L, n_perm)
            if np.isnan(values).all():
                continue
            null_max = np.nanmax(perms, axis=0)
            mean = float(null_max.mean())
            std = float(null_max.std(ddof=1)) if len(null_max) > 1 else float("nan")
            best = int(np.nanargmax(values))
            score = float(values[best])
            best_rows.append(
                {
                    "b": t,
                    "measure": m,
                    "n_items": n,
                    "k": k,
                    "chance": chance_level(n, k),
                    "score": score,
                    "null": mean,
                    "null_std": std,
                    "calibrated": score - mean,
                    "z": (score - mean) / std if std > 0 else float("nan"),
                    "layer_a": best,
                    "n_layers": len(values),
                }
            )
            for layer, (v, p) in enumerate(zip(values, perms, strict=True)):
                if np.isnan(v):
                    continue
                layer_rows.append(
                    {"b": t, "measure": m, "layer": layer, "score": float(v), "null": p.mean()}
                )
    return best_rows, layer_rows


def layer_spaces(feats: torch.Tensor, k: int, device: torch.device) -> Iterator[sim.Space | None]:
    """One space per layer of an (N, L, D) tensor: outliers clamped, rows L2-normalised.

    A layer that is (nearly) the same for every film gives None: the input embedding of
    the last prompt token, which is the same token for every text, is such a layer.
    """
    for layer in range(feats.shape[1]):
        x = prepare_features(feats[:, layer : layer + 1].float(), device)[:, 0]
        spread = (x - x.mean(dim=0, keepdim=True)).norm(dim=1).mean().item()
        yield sim.feature_space(x, k) if spread > 1e-3 else None


def compare_device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
    best = int(np.argmax(free))
    return torch.device(f"cuda:{best}") if free[best] > 3 * 2**30 else torch.device("cpu")


# ---------------------------------------------------------------------------------------
# targets and baselines


def pmi_targets(data, idx: np.ndarray, windows, alpha: float, k: int, log) -> dict:
    """Neighbours by PMI at every window ('all': the whole history, counted like a
    window) and by user-level PMI, among the compared films."""
    longest = max(len(s) for s in data.train)
    rows = torch.from_numpy(idx)
    out = {}
    for w in windows:
        m = window_pmi_matrix(data.train, data.n_items, w if w != WHOLE else longest, alpha)
        name = f"pmi_w{w if w != WHOLE else 'all'}"
        out[name] = sim.Space([sim.kernel_neighbours(m[rows][:, rows], k)])
        log(name)
    user = pmi_matrix(data.train, data.n_items, alpha)[rows][:, rows]
    out["pmi_user"] = sim.Space([sim.kernel_neighbours(user, k)])
    return out


def rec_spaces(runs: dict[str, Path], idx: np.ndarray, n_items: int, k: int) -> dict:
    spaces = {}
    for name, path in runs.items():
        vectors = torch.load(path, weights_only=False, map_location="cpu")["vectors"]
        if vectors.shape[0] != n_items:
            raise ValueError(f"{path}: {vectors.shape[0]} items, the data has {n_items}")
        v = F.normalize(vectors.float(), dim=-1)[torch.from_numpy(idx)]
        spaces[name] = sim.feature_space(v, k)
    return spaces


def baseline_spaces(films: pd.DataFrame, k: int) -> dict[str, sim.Space]:
    """Representations without a neural network, on the compared films."""
    genres = films["genres"].str.get_dummies(sep=", ").to_numpy(dtype=np.float32)
    tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2)
    x = tfidf.fit_transform(films["plot"])
    plot_kernel = torch.from_numpy((x @ x.T).toarray().astype(np.float32))
    z = np.stack([films["rating_mean"], np.log1p(films["rating_count"])], axis=1)
    z = torch.from_numpy(((z - z.mean(0)) / z.std(0)).astype(np.float32))
    rating_kernel = -(torch.cdist(z, z) ** 2)  # nearest films in (rating, log count)
    return {
        "genres": sim.feature_space(F.normalize(torch.from_numpy(genres), dim=-1), k),
        "tfidf_plot": sim.kernel_space(plot_kernel, k),
        "rating": sim.kernel_space(rating_kernel, k),
    }


# ---------------------------------------------------------------------------------------
# language models


class FeatureStore:
    """Features of one model, in RAM while it has room, on disk otherwise."""

    def __init__(self, scratch: Path):
        self.scratch = scratch
        self.items = {}

    def put(self, key: tuple[str, str], feats: torch.Tensor) -> None:
        need = feats.numel() * feats.element_size()
        if psutil.virtual_memory().available - need < 6 * 2**30:
            self.scratch.mkdir(parents=True, exist_ok=True)
            path = self.scratch / f"{key[0]}__{key[1]}.pt"
            torch.save(feats, path)
            self.items[key] = path
        else:
            self.items[key] = feats

    def get(self, key: tuple[str, str]) -> torch.Tensor:
        value = self.items[key]
        return torch.load(value) if isinstance(value, Path) else value

    def clear(self) -> None:
        for value in self.items.values():
            if isinstance(value, Path):
                value.unlink(missing_ok=True)
        self.items = {}


def extract_with_retry(model, tokenizer, texts: list[str], batch_size: int, log):
    """Prompt features, halving the batch on running out of GPU memory."""
    while True:
        try:
            return prompt_features(model, tokenizer, texts, PROMPT, batch_size)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            free_gpu()
            log(f"out of memory, batch size {batch_size}")


def extract_model(name: str, texts: dict[str, list[str]], args, store: FeatureStore, log):
    """Features of every variant in float16, falling back to float32 on overflow when the
    weights fit. Returns the model description, or None if no dtype worked."""
    dtypes = [torch.float16] + ([torch.float32] if fits_fp32(name) else [])
    for dtype in dtypes:
        start = time.time()
        try:
            model, tokenizer = load_language_model(name, dtype)
        except (OSError, ValueError, RuntimeError) as e:
            log(f"{name}: cannot load in {dtype}: {e}")
            continue
        if not args.keep_weights:
            # the weights are in GPU memory or RAM now; the disk is needed for features
            drop_hf_cache(name)
        info = {
            "llm": slug(name),
            "num_params": sum(p.numel() for p in model.parameters()),
            "dtype": str(dtype),
        }
        try:
            for variant, items in texts.items():
                last, mean = extract_with_retry(model, tokenizer, items, args.batch_size, log)
                store.put((variant, "last"), last)
                store.put((variant, "mean"), mean)
                info["n_layers"], info["dim"] = last.shape[1], last.shape[2]
                log(f"{name} {variant}: features {tuple(last.shape)} in {dtype}")
        except NonFiniteFeatures as e:
            log(f"{name}: {e} in {dtype}")
            store.clear()
            continue
        except RuntimeError as e:  # out of memory at batch size 1 and the like
            log(f"{name}: failed in {dtype}: {e}")
            store.clear()
            return None
        finally:
            del model
            free_gpu()
        info["minutes_extract"] = round((time.time() - start) / 60, 2)
        return info
    return None


# ---------------------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "log.txt").open("a", encoding="utf-8")
    started = time.time()

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    # films and texts -------------------------------------------------------------------
    data = load_ml1m(args.data)
    folder = download(args.data)
    plots = load_plots(find_movies_dataset(args.movies_dataset), data.movie_ids, args.max_words)
    table = film_table(data, folder, plots)
    table["year_gap"] = (table["plot_year"] - table["title"].map(title_year)).abs()
    films = table[table["has_plot"]].reset_index(drop=True)
    idx = films["item"].to_numpy() - 1
    texts = {v: variant_texts(films, v) for v in args.variants}
    for v, items in texts.items():
        films[f"text_{v}"] = items
    films.to_csv(out / "films.csv", index=False)
    n, k = len(films), args.k
    log(
        f"{n} of {data.n_items} films have a plot; "
        f"{(films['year_gap'] > 1).mean():.1%} of them differ from the title year by > 1"
    )

    # the ruler ---------------------------------------------------------------------------
    runs = find_runs(args.previous if args.previous is not None else ["/kaggle"])
    log(f"{len(runs)} recommender runs: {sorted({family(r) for r in runs})}")
    targets = pmi_targets(data, idx, args.windows, args.alpha, k, log)
    recs = rec_spaces(runs, idx, data.n_items, k)
    targets.update(recs)
    ruler = Ruler(targets, cka={r for r in recs if MAIN.match(r)}, n_perm=args.n_perm)

    def labels(kind: str, a: str, llm="", variant="", reading="") -> dict:
        return {"a": a, "a_kind": kind, "llm": llm, "variant": variant, "reading": reading}

    def b_info(b: str) -> dict:
        kind = "pmi" if b.startswith("pmi_") else "rec"
        return {"b_kind": kind, "b_family": family(b) if kind == "rec" else b}

    sim_path, layer_path = out / "similarity.csv", out / "layers.csv"
    done = set()
    if sim_path.exists():
        old = pd.read_csv(sim_path, keep_default_na=False)
        done = set(old.loc[old["a_kind"] == "llm", "llm"])
    else:
        # recommenders and baselines, once
        device = compare_device()
        ruler.to(device)
        rows, layer_rows = [], []
        named = [("rec", r, space) for r, space in recs.items()]
        named += [("baseline", b, s) for b, s in baseline_spaces(films, k).items()]
        for kind, a, space in tqdm(named, desc="recommenders and baselines"):
            observed, null = ruler.score([space_to(space, device)])
            best, layers = summarize(observed, null, n, k)
            rows += [labels(kind, a) | b_info(r["b"]) | r for r in best]
            layer_rows += [labels(kind, a) | r for r in layers]
        pd.DataFrame(rows).to_csv(sim_path, index=False)
        pd.DataFrame(layer_rows).to_csv(layer_path, index=False)

        copies = []
        for fam in sorted({family(r) for r in recs}):
            members = [r for r in recs if family(r) == fam]
            for a, b in itertools.combinations(members, 2):
                result = sim.compare(
                    space_to(recs[a], device),
                    space_to(recs[b], device),
                    measures=("mknn", "cka"),
                    n_perm=args.n_perm,
                )
                copies += [
                    {"family": fam, "a": a, "b": b, "measure": m, **r} for m, r in result.items()
                ]
        pd.DataFrame(copies).to_csv(out / "copies.csv", index=False)
        log("recommenders, baselines and seed copies on the ruler")

    # language models ---------------------------------------------------------------------
    models_path = out / "models.csv"
    models = pd.read_csv(models_path).to_dict("records") if models_path.exists() else []
    store = FeatureStore(Path(args.scratch))
    for name in args.llm:
        if slug(name) in done:
            continue
        if (time.time() - started) / 3600 > args.max_hours:
            log(f"time budget of {args.max_hours} h reached, {name} and later skipped")
            break
        info = extract_model(name, texts, args, store, log)
        if not args.keep_weights:
            drop_hf_cache(name)
        if info is None:
            log(f"{name}: no features")
            continue
        start = time.time()
        device = compare_device()
        ruler.to(device)
        rows, layer_rows = [], []
        for variant in texts:
            for reading in args.readings:
                feats = store.get((variant, reading))
                a = f"{slug(name)}|{variant}|{reading}"
                observed, null = ruler.score(layer_spaces(feats, k, device))
                best, layers = summarize(observed, null, n, k)
                tag = labels("llm", a, slug(name), variant, reading)
                rows += [tag | b_info(r["b"]) | r for r in best]
                layer_rows += [tag | r for r in layers]
                del feats
        store.clear()
        free_gpu()
        pd.DataFrame(rows).to_csv(sim_path, mode="a", header=False, index=False)
        pd.DataFrame(layer_rows).to_csv(layer_path, mode="a", header=False, index=False)
        info["minutes_compare"] = round((time.time() - start) / 60, 2)
        models.append(info)
        pd.DataFrame(models).to_csv(models_path, index=False)
        log(f"{name}: compared in {info['minutes_compare']} min on {device}")

    summary = {
        "args": vars(args),
        "prompt": PROMPT,
        "n_films": n,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "hours": round((time.time() - started) / 3600, 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
