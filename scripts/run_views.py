"""Training runs for the window experiments: which pairs of items a recommender treats as
positive, and whether models trained on different users still agree. GPU, about two
hours on a Kaggle T4.

Usage:
    python scripts/run_views.py --data data --out results/views

Three groups of runs at d = 64 with three seeds each, saved like the main run
(embeddings/{name}.pt and runs.csv); the comparisons are made afterwards on CPU.

windows   Item2Vec whose positive pairs are drawn uniformly within w positions
          (w = 1, 2, 5, 10, 20, 50 and the whole history), with the same number of
          pairs per epoch, so that only the window changes
order     SASRec that sees only the last 10 or 50 items, and SASRec trained on histories
          in random order (which items a user took, not in which order)
halves    MF, Item2Vec and SASRec trained on two disjoint halves of the users
"""

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from repconv.movielens import load_ml1m, shuffle_train, split_users
from repconv.recmodels import DEFAULTS, TrainConfig, train

WHOLE = 0  # window value that means the whole history


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", default="data", help="folder for ml-1m (downloaded if missing)")
    p.add_argument("--out", default="results/views")
    p.add_argument("--stages", nargs="+", default=["windows", "order", "halves"])
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument(
        "--windows",
        nargs="+",
        type=int,
        default=[1, 2, 5, 10, 20, 50, WHOLE],
        help=f"Item2Vec windows; {WHOLE} = the whole history",
    )
    p.add_argument("--contexts", type=int, default=6, help="Item2Vec pairs per item and epoch")
    p.add_argument("--sasrec-lens", nargs="+", type=int, default=[10, 50])
    p.add_argument("--max-len", type=int, default=200, help="SASRec history length otherwise")
    p.add_argument("--max-minutes", type=float, default=20.0, help="time limit per run")
    p.add_argument("--epochs", type=int, default=None, help="override, for quick checks")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def planned_runs(args) -> list[tuple[str, str, str, int, dict]]:
    """(name, model, data variant, seed, config overrides) for every run."""
    d, runs = args.dim, []
    if "windows" in args.stages:
        for w in args.windows:
            tag = "all" if w == WHOLE else str(w)
            for s in args.seeds:
                extra = {"window": w, "contexts": args.contexts}
                runs.append((f"item2vec_d{d}_w{tag}_s{s}", "item2vec", "full", s, extra))
    if "order" in args.stages:
        for length in args.sasrec_lens:
            for s in args.seeds:
                runs.append(
                    (f"sasrec_d{d}_len{length}_s{s}", "sasrec", "full", s, {"max_len": length})
                )
        for s in args.seeds:
            runs.append((f"sasrec_d{d}_shuffled_s{s}", "sasrec", "shuffled", s, {}))
    if "halves" in args.stages:
        for half in (0, 1):
            for model in ("mf", "item2vec", "sasrec"):
                for s in args.seeds:
                    runs.append((f"{model}_d{d}_half{half}_s{s}", model, f"half{half}", s, {}))
    return runs


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    folder = out / "embeddings"
    folder.mkdir(parents=True, exist_ok=True)
    log_file = (out / "log.txt").open("a", encoding="utf-8")

    def log(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    full = load_ml1m(args.data)
    variants = {"full": full, "shuffled": shuffle_train(full, seed=0)}
    for half, part in enumerate(split_users(full, parts=2, seed=0)):
        variants[f"half{half}"] = part

    for name, model, variant, seed, extra in tqdm(planned_runs(args), desc="train"):
        path = folder / f"{name}.pt"
        if path.exists():
            continue
        settings = {
            **DEFAULTS[model],
            "model": model,
            "dim": args.dim,
            "seed": seed,
            "device": args.device,
            "max_len": args.max_len,
            "max_minutes": args.max_minutes,
            **extra,
        }
        if args.epochs is not None:
            settings["epochs"] = args.epochs
        cfg = TrainConfig(**settings)
        _, vectors, metrics = train(variants[variant], cfg, log=log)
        row = {
            "run": name,
            "model": model,
            "data": variant,
            "dim": args.dim,
            "seed": seed,
            "window": cfg.window if model == "item2vec" else None,
            "contexts": cfg.contexts if model == "item2vec" else None,
            "max_len": cfg.max_len if model == "sasrec" else None,
            **metrics,
        }
        torch.save({"vectors": vectors, "metrics": row, "config": cfg.as_dict()}, path)
        log(json.dumps(row))

    rows = [torch.load(p, weights_only=True)["metrics"] for p in sorted(folder.glob("*.pt"))]
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    summary = {
        "args": vars(args),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "halves_users": [variants["half0"].n_users, variants["half1"].n_users],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
