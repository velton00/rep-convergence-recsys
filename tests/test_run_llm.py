"""End-to-end run of scripts/run_llm.py on synthetic MovieLens files, synthetic plots,
random recommender vectors and a tiny random Qwen2 model, on the CPU."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_llm.py"
N_MOVIES, N_USERS = 40, 60
GENRES = ["Action", "Comedy", "Drama", "Horror", "Sci-Fi"]
WORDS = [
    "space",
    "war",
    "love",
    "crime",
    "ghost",
    "robot",
    "city",
    "family",
    "heist",
    "alien",
    "journey",
    "storm",
]
RUNS = [
    *(f"{m}_d64_f1" for m in ("mf", "item2vec", "sasrec")),
    "item2vec_d64_w1",
    "item2vec_d64_wall",
    "sasrec_d64_shuffled",
    "mf_d64_half0",  # not on the ruler
]


def write_inputs(root: Path) -> dict[str, Path]:
    rng = np.random.default_rng(0)
    ml = root / "data" / "ml-1m"
    ml.mkdir(parents=True)
    ratings = []
    for user in range(1, N_USERS + 1):
        movies = rng.choice(np.arange(1, N_MOVIES + 1), size=rng.integers(12, 21), replace=False)
        for t, movie in enumerate(movies):
            ratings.append(f"{user}::{movie}::{rng.integers(1, 6)}::{1000 + t}")
    (ml / "ratings.dat").write_text("\n".join(ratings))
    movies = [
        f"{m}::Film {m} (19{50 + m})::{'|'.join(rng.choice(GENRES, size=2, replace=False))}"
        for m in range(1, N_MOVIES + 1)
    ]
    (ml / "movies.dat").write_text("\n".join(movies), encoding="latin-1")

    tmdb = root / "tmdb"
    tmdb.mkdir()
    pd.DataFrame(
        {
            "movieId": range(1, N_MOVIES + 1),
            "imdbId": range(1001, N_MOVIES + 1001),
            "tmdbId": range(2001, N_MOVIES + 2001),
        }
    ).to_csv(tmdb / "links.csv", index=False)
    with_plot = range(1, N_MOVIES - 3)  # the last four films have no plot
    pd.DataFrame(
        {
            "id": [str(2000 + m) for m in with_plot],
            "imdb_id": [f"tt{1000 + m:07d}" for m in with_plot],
            "title": [f"Film {m}" for m in with_plot],
            "overview": [" ".join(rng.choice(WORDS, size=12)) for _ in with_plot],
            "release_date": [f"19{50 + m}-01-01" for m in with_plot],
        }
    ).to_csv(tmdb / "movies_metadata.csv", index=False)

    emb = root / "previous" / "embeddings"
    emb.mkdir(parents=True)
    for run in RUNS:
        for seed in (0, 1):
            vectors = torch.randn(N_MOVIES, 8, generator=torch.Generator().manual_seed(seed))
            torch.save({"vectors": vectors, "metrics": {}, "config": {}}, emb / f"{run}_s{seed}.pt")

    # tiny Qwen2 with a byte-level BPE tokenizer trained on the synthetic texts
    backend = Tokenizer(models.BPE(unk_token=None))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = movies + WORDS + ['This movie: "', '" means in one word:"', "Average rating"]
    backend.train_from_iterator(corpus, trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<|endoftext|>", eos_token="<|endoftext|>"
    )
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(tokenizer),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
    )
    llm = root / "tiny-qwen-0.1B"
    model.save_pretrained(llm)
    tokenizer.save_pretrained(llm)
    return {"data": root / "data", "tmdb": tmdb, "previous": root / "previous", "llm": llm}


def run(paths: dict[str, Path], out: Path, scratch: Path) -> None:
    command = [
        sys.executable,
        str(SCRIPT),
        "--data", str(paths["data"]),
        "--movies-dataset", str(paths["tmdb"]),
        "--previous", str(paths["previous"]),
        "--out", str(out),
        "--llm", str(paths["llm"]),
        "--variants", "title", "title_plot_rating",
        "--windows", "1", "2", "0",
        "--n-perm", "2",
        "--batch-size", "4",
        "--max-words", "8",
        "--scratch", str(scratch),
    ]  # fmt: skip
    subprocess.run(command, check=True, capture_output=True, text=True)


def load_script():
    spec = importlib.util.spec_from_file_location("run_llm", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summarize_skips_constant_layers():
    script = load_script()
    nan = float("nan")
    observed = {"pmi_w1": {"mknn": [nan, 0.30, 0.50]}}
    null = {"pmi_w1": {"mknn": [[nan, nan], [0.01, 0.03], [0.02, 0.04]]}}
    best, layers = script.summarize(observed, null, n=101, k=10)
    (row,) = best
    assert row["layer_a"] == 2 and row["score"] == 0.5
    assert row["null"] == pytest.approx(0.03)  # mean over permutations of the layer maximum
    assert row["calibrated"] == pytest.approx(0.47)
    assert [r["layer"] for r in layers] == [1, 2]


@pytest.mark.slow
def test_run_llm_end_to_end(tmp_path):
    paths = write_inputs(tmp_path)
    out = tmp_path / "out"
    run(paths, out, tmp_path / "scratch")

    films = pd.read_csv(out / "films.csv")
    assert len(films) == N_MOVIES - 4
    assert films["text_title_plot_rating"].str.contains("Average rating").all()

    simi = pd.read_csv(out / "similarity.csv", keep_default_na=False)
    # 2 + 2 + 2 seeds of 3 main families and 3 view families on the ruler, halves excluded
    recs = set(simi.loc[simi["a_kind"] == "rec", "a"])
    assert len(recs) == 12 and not any("half" in r for r in recs)
    assert set(simi.loc[simi["a_kind"] == "baseline", "a"]) == {"genres", "tfidf_plot", "rating"}
    llm = simi[simi["a_kind"] == "llm"]
    # PMI at 3 windows and user level, 12 recommenders; CKA for the 6 main ones
    assert len(llm) == 2 * 2 * (3 + 1 + 12 + 6)
    assert set(llm["b"]) >= {"pmi_w1", "pmi_w2", "pmi_wall", "pmi_user"}
    assert llm["n_items"].eq(N_MOVIES - 4).all()
    assert llm["layer_a"].between(0, 2).all() and llm["n_layers"].eq(3).all()
    assert np.isfinite(llm["calibrated"]).all()

    # the last-token state of layer 0 is the same for every film and is left out
    assert llm.loc[llm["reading"] == "last", "layer_a"].ge(1).all()
    layers = pd.read_csv(out / "layers.csv", keep_default_na=False)
    per_reading = layers[layers["a_kind"] == "llm"].groupby("reading")["layer"]
    assert per_reading.min().to_dict() == {"last": 1, "mean": 0}
    assert per_reading.size().to_dict() == {"last": len(llm) // 2 * 2, "mean": len(llm) // 2 * 3}

    copies = pd.read_csv(out / "copies.csv")
    assert len(copies) == 6 * 2  # one seed pair per family, two measures
    model_rows = pd.read_csv(out / "models.csv")
    assert len(model_rows) == 1 and model_rows["n_layers"].iloc[0] == 3

    # a rerun skips the finished model and adds nothing
    run(paths, out, tmp_path / "scratch")
    assert len(pd.read_csv(out / "similarity.csv")) == len(simi)
