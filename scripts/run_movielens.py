"""Main experiment on MovieLens-1M.

1. Train MF, Item2Vec and SASRec from scratch for every embedding size, share of users
   and seed; keep their item vectors and Recall@10 / NDCG@10.
2. Encode the movie descriptions with language models (every hidden layer).
3. Compare representations: recommender vs recommender (including seed copies),
   recommender vs PMI, recommender vs language model, language model vs PMI. Every
   comparison reports mutual k-NN, rank similarity, linear CKA and orthogonal Procrustes,
   raw and calibrated by permutations.

Every stage resumes from what is already on disk.
"""

import argparse
import itertools
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from repconv import similarity as sim
from repconv.features import language_features, load_language_model
from repconv.metrics import chance_level, prepare_features
from repconv.movielens import load_ml1m
from repconv.pmi import pmi_matrix, ppmi
from repconv.recmodels import DEFAULTS, TrainConfig, train
from repconv.utils import drop_hf_cache, free_gpu, slug

LANGUAGE_MODELS = [
    "bigscience/bloomz-560m",
    "bigscience/bloomz-1b1",
    "bigscience/bloomz-1b7",
    "bigscience/bloomz-3b",
    "bigscience/bloomz-7b1",
]
# settings per model, tuned on the validation split of the pilot
PMI_ALPHAS = (1.0, 0.75)
SUBSET_SIZES = (500, 1000, 2000)  # robustness to the number of items
SUBSET_REPEATS = 3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data", help="folder for ml-1m (downloaded if missing)")
    p.add_argument("--out", default="results/movielens")
    p.add_argument("--models", nargs="+", default=["mf", "item2vec", "sasrec"])
    p.add_argument("--dims", nargs="+", type=int, default=[16, 32, 64, 128, 256])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=[1.0],
        help="shares of users used for training",
    )
    p.add_argument(
        "--fraction-dim", type=int, default=64, help="embedding size of the runs with fewer users"
    )
    p.add_argument("--max-len", type=int, default=200, help="SASRec sequence length")
    p.add_argument("--max-minutes", type=float, default=60.0, help="time limit per run")
    p.add_argument("--epochs", type=int, default=None, help="override the epoch limit")
    p.add_argument("--llm", nargs="*", default=LANGUAGE_MODELS)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--n-perm", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--keep-weights",
        action="store_true",
        help="keep downloaded language models in the Hugging Face cache",
    )
    p.add_argument(
        "--stages",
        nargs="+",
        default=["train", "llm", "similarity"],
        choices=["train", "llm", "similarity"],
    )
    return p.parse_args()


def run_name(model: str, dim: int, fraction: float, seed: int) -> str:
    return f"{model}_d{dim}_f{fraction:g}_s{seed}"


def planned_runs(args) -> list[tuple[str, int, float, int]]:
    runs = [(m, d, 1.0, s) for m in args.models for d in args.dims for s in args.seeds]
    runs += [
        (m, args.fraction_dim, f, s)
        for m in args.models
        for f in args.fractions
        if f < 1.0
        for s in args.seeds
    ]
    return runs


def train_stage(args, out: Path, log) -> None:
    folder = out / "embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for model, dim, fraction, seed in tqdm(planned_runs(args), desc="train"):
        name = run_name(model, dim, fraction, seed)
        path = folder / f"{name}.pt"
        if path.exists():
            continue
        if fraction not in datasets:
            datasets[fraction] = load_ml1m(args.data, user_fraction=fraction)
        settings = dict(DEFAULTS[model])
        if args.epochs is not None:
            settings["epochs"] = args.epochs
        cfg = TrainConfig(
            model=model,
            dim=dim,
            seed=seed,
            device=args.device,
            max_len=args.max_len,
            max_minutes=args.max_minutes,
            **settings,
        )
        _, vectors, metrics = train(datasets[fraction], cfg, log=log)
        row = {
            "run": name,
            "model": model,
            "dim": dim,
            "fraction": fraction,
            "seed": seed,
            **metrics,
        }
        torch.save({"vectors": vectors, "metrics": row, "config": cfg.as_dict()}, path)
        log(json.dumps(row))
    rows = [torch.load(p, weights_only=False)["metrics"] for p in sorted(folder.glob("*.pt"))]
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)


def extract_with_retry(model, tokenizer, texts: list[str], batch_size: int, log):
    """Language model features, halving the batch on running out of GPU memory."""
    while True:
        try:
            return language_features(model, tokenizer, texts, batch_size)
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
            free_gpu()
            log(f"out of memory, batch size {batch_size}")


def llm_stage(args, out: Path, texts: list[str], log) -> None:
    folder = out / "llm"
    folder.mkdir(parents=True, exist_ok=True)
    for name in args.llm:
        path = folder / f"{slug(name)}.pt"
        if path.exists():
            continue
        # T4 has no bf16; smaller models get a second try in fp32 if fp16 overflows
        dtypes = [torch.float16] if "7b" in name else [torch.float16, torch.float32]
        for dtype in dtypes:
            model, tokenizer = load_language_model(name, dtype)
            n_params = sum(p.numel() for p in model.parameters())
            try:
                feats, bpb = extract_with_retry(model, tokenizer, texts, 16, log)
            finally:
                del model
                free_gpu()
            if torch.isfinite(feats).all():
                record = {
                    "feats": feats,
                    "bpb": float(np.mean(bpb)),
                    "num_params": n_params,
                    "dtype": str(dtype),
                }
                torch.save(record, path)
                log(f"{name}: features {tuple(feats.shape)} in {dtype}")
                break
            log(f"{name}: non-finite features in {dtype}")
        if not args.keep_weights:
            drop_hf_cache(name)
    rows = []
    for path in sorted(folder.glob("*.pt")):
        saved = torch.load(path, weights_only=False)
        n, layers, dim = saved["feats"].shape
        rows.append(
            {
                "llm": path.stem,
                "num_params": saved["num_params"],
                "bpb": saved["bpb"],
                "n_layers": layers,
                "dim": dim,
            }
        )
    pd.DataFrame(rows).to_csv(out / "llm.csv", index=False)


def item_subset(args, out: Path) -> torch.Tensor:
    """Items compared across runs trained on fewer users: those with at least 5 training
    interactions in the smallest share. With full data only, all items."""
    smallest = min(args.fractions)
    full = load_ml1m(args.data)
    if smallest >= 1.0:
        return torch.arange(full.n_items)
    counts = load_ml1m(args.data, user_fraction=smallest).item_counts()[1:]
    return torch.from_numpy(np.flatnonzero(counts >= 5))


def similarity_stage(args, out: Path, log) -> None:
    dev = torch.device(args.device)
    data = load_ml1m(args.data)
    k = args.k
    runs = {
        p.stem: torch.load(p, weights_only=False) for p in sorted((out / "embeddings").glob("*.pt"))
    }
    subset = item_subset(args, out).to(dev)

    def rec_space(name: str, items: torch.Tensor | None = None) -> sim.Space:
        v = F.normalize(runs[name]["vectors"].to(dev).float(), dim=-1)
        return sim.feature_space(v if items is None else v[items], k)

    pmi = {a: pmi_matrix(data.train, data.n_items, alpha=a).to(dev) for a in PMI_ALPHAS}
    pmi_spaces = {f"pmi_a{a:g}": sim.kernel_space(m, k, cka_kernel=ppmi(m)) for a, m in pmi.items()}

    rows = []

    def record(a: str, b: str, result: dict, n: int) -> None:
        for measure, r in result.items():
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "measure": measure,
                    "n_items": n,
                    "k": k,
                    "chance": chance_level(n, k),
                    **r,
                }
            )

    full_runs = [n for n in runs if runs[n]["metrics"]["fraction"] == 1.0]
    spaces = {n: rec_space(n) for n in full_runs}
    for name in tqdm(full_runs, desc="vs PMI"):
        for pname, pspace in pmi_spaces.items():
            record(name, pname, sim.compare(spaces[name], pspace, n_perm=args.n_perm), data.n_items)
    for a, b in tqdm(list(itertools.combinations(full_runs, 2)), desc="rec vs rec"):
        record(a, b, sim.compare(spaces[a], spaces[b], n_perm=args.n_perm), data.n_items)

    # mutual k-NN on random subsets of items, for one run per model (Koepke et al., 2026)
    g = torch.Generator().manual_seed(0)
    subsets = [
        (size, rep, torch.randperm(data.n_items, generator=g)[:size].to(dev))
        for size in SUBSET_SIZES
        if size < data.n_items
        for rep in range(SUBSET_REPEATS)
    ]
    probes = [
        n
        for n in full_runs
        if runs[n]["metrics"]["dim"] == args.fraction_dim
        and runs[n]["metrics"]["seed"] == args.seeds[0]
    ]
    probe_spaces = {(n, size, rep): rec_space(n, idx) for n in probes for size, rep, idx in subsets}
    sub_pmi = {
        (size, rep): sim.kernel_space(pmi[0.75][idx][:, idx], k, ppmi(pmi[0.75][idx][:, idx]))
        for size, rep, idx in subsets
    }

    def record_subset(a: str, b: str, result: dict, size: int, rep: int) -> None:
        r = result["mknn"]
        rows.append(
            {
                "a": a,
                "b": b,
                "measure": "mknn",
                "n_items": size,
                "k": k,
                "chance": chance_level(size, k),
                "subset": rep,
                **r,
            }
        )

    for n in probes:
        for size, rep, _ in subsets:
            result = sim.compare(
                probe_spaces[(n, size, rep)],
                sub_pmi[(size, rep)],
                measures=("mknn",),
                n_perm=args.n_perm,
            )
            record_subset(n, "pmi_a0.75", result, size, rep)

    # runs trained on fewer users, compared on the items all of them have seen enough
    fraction_runs = [n for n in runs if runs[n]["metrics"]["dim"] == args.fraction_dim]
    frac_spaces = {}
    if len({runs[n]["metrics"]["fraction"] for n in fraction_runs}) > 1:
        sub = subset
        frac_pmi = {
            f"pmi_a{a:g}": sim.kernel_space(m[sub][:, sub], k, ppmi(m[sub][:, sub]))
            for a, m in pmi.items()
        }
        frac_spaces = {name: rec_space(name, sub) for name in fraction_runs}
        for name in tqdm(fraction_runs, desc="fractions vs PMI"):
            for pname, pspace in frac_pmi.items():
                record(
                    f"{name}@subset",
                    pname,
                    sim.compare(frac_spaces[name], pspace, n_perm=args.n_perm),
                    len(sub),
                )

    for path in sorted((out / "llm").glob("*.pt")):
        llm = path.stem
        raw = torch.load(path, weights_only=False)["feats"]
        lspace = sim.feature_space(prepare_features(raw.float(), dev), k)
        for pname, pspace in pmi_spaces.items():
            record(llm, pname, sim.compare(lspace, pspace, n_perm=args.n_perm), data.n_items)
        for name in tqdm(full_runs, desc=f"{llm} vs rec"):
            record(llm, name, sim.compare(lspace, spaces[name], n_perm=args.n_perm), data.n_items)
        del lspace
        for size, rep, idx in subsets:
            sub_space = sim.feature_space(prepare_features(raw[idx.cpu()].float(), dev), k)
            record_subset(
                llm,
                "pmi_a0.75",
                sim.compare(
                    sub_space, sub_pmi[(size, rep)], measures=("mknn",), n_perm=args.n_perm
                ),
                size,
                rep,
            )
            for n in probes:
                record_subset(
                    llm,
                    n,
                    sim.compare(
                        sub_space,
                        probe_spaces[(n, size, rep)],
                        measures=("mknn",),
                        n_perm=args.n_perm,
                    ),
                    size,
                    rep,
                )
        if frac_spaces:
            lsub = sim.feature_space(prepare_features(raw[subset.cpu()].float(), dev), k)
            for name, space in frac_spaces.items():
                record(
                    llm,
                    f"{name}@subset",
                    sim.compare(lsub, space, n_perm=args.n_perm),
                    len(subset),
                )
            del lsub
        del raw
        free_gpu()
        pd.DataFrame(rows).to_csv(out / "similarity.csv", index=False)

    pd.DataFrame(rows).to_csv(out / "similarity.csv", index=False)
    log(f"similarity: {len(rows)} rows")


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_file = (out / "log.txt").open("a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    if "train" in args.stages:
        train_stage(args, out, log)
    if "llm" in args.stages and args.llm:
        llm_stage(args, out, load_ml1m(args.data).texts, log)
    if "similarity" in args.stages:
        similarity_stage(args, out, log)

    summary = {
        "args": vars(args),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
