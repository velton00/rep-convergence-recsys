"""Figures and summary tables of the MovieLens experiment.

Usage: python scripts/movielens_figures.py results/movielens results/movielens/figures

Reads runs.csv, similarity.csv and, if present, llm.csv and similarity_extra.csv (from
scripts/movielens_extra.py); skips figures whose data is missing. Similarity is the
calibrated mutual k-NN unless the axis says otherwise.
"""

import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

from repconv.analysis import r_squared, window_centre
from repconv.plotting import AXIS, BLUES, GRID, INK, INK_SOFT, MUTED, _comma, _font, _spread

MODELS = {"mf": "MF", "item2vec": "Item2Vec", "sasrec": "SASRec"}
# categorical slots 1-3 of the reference palette, distinct for every pair under CVD
COLORS = {"mf": "#2a78d6", "item2vec": "#eb6834", "sasrec": "#1baf7a"}
# pairs of models: slots 7, 8 and 4, distinct from the model colours and from each other
# under CVD for every pair; yellow is below 3:1, so every line carries a direct label
PAIRS = {
    "item2vec–sasrec": ("Item2Vec – SASRec", "#6250d6"),
    "item2vec–mf": ("MF – Item2Vec", "#eda100"),
    "mf–sasrec": ("MF – SASRec", "#e34948"),
}
RUN = re.compile(r"^(?P<model>[a-z0-9]+)_d(?P<dim>\d+)_f(?P<fraction>[\d.]+)_s(?P<seed>\d+)$")
PMI = "pmi_a0.75"


def parse(name: str) -> dict | None:
    m = RUN.match(name)
    if not m:
        return None
    return {
        "model": m["model"],
        "dim": int(m["dim"]),
        "fraction": float(m["fraction"]),
        "seed": int(m["seed"]),
    }


def style_axes(ax) -> None:
    ax.tick_params(colors=INK_SOFT, length=2.5, width=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def new_axes(figsize=(4.6, 3.0), margins=None):
    fig = Figure(figsize=figsize)
    fig.subplots_adjust(**(margins or {"left": 0.14, "right": 0.82, "top": 0.96, "bottom": 0.16}))
    ax = fig.subplots()
    style_axes(ax)
    return fig, ax


def dims_axis(ax, dims) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xlim(min(dims) / 1.35, max(dims) * 1.35)
    ax.xaxis.set_major_locator(FixedLocator(sorted(dims)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("Размер представления $d$", color=INK)


def comma_axis(ax, digits=2) -> None:
    # steps without 2.5, so that ticks never need more digits than the labels show
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, digits)))


def lines_by_model(ax, table: pd.DataFrame, x: str, y: str) -> None:
    """Mean over seeds with min-max whiskers, one line per model, labelled at its end."""
    lines_by(ax, table, "model", x, y, {m: (MODELS[m], c) for m, c in COLORS.items()})


def lines_by(ax, table: pd.DataFrame, key: str, x: str, y: str, styles: dict) -> None:
    """Mean with min-max whiskers for every value of ``key`` in ``styles``
    (value -> (label, colour)), each line labelled at its end."""
    ends = []
    for value, (label, color) in styles.items():
        d = table[table[key] == value]
        if d.empty:
            continue
        g = d.groupby(x)[y].agg(["mean", "min", "max"]).reset_index()
        ax.errorbar(
            g[x],
            g["mean"],
            yerr=[g["mean"] - g["min"], g["max"] - g["mean"]],
            color=color,
            lw=1.4,
            marker="o",
            ms=4,
            mec="white",
            mew=0.7,
            elinewidth=0.8,
            capsize=1.5,
            zorder=3,
        )
        ends.append((float(g["mean"].iloc[-1]), float(g[x].iloc[-1]), label))
    label_ends(ax, ends)


def label_ends(ax, ends: list[tuple[float, float, str]]) -> None:
    """Direct labels right of the last point of each line, pushed apart so they never overlap."""
    if not ends:
        return
    ax.relim()
    ax.autoscale_view()
    low, high = ax.get_ylim()
    low = min(low, 0.0)  # every figure here starts its value axis at zero
    ends = sorted(ends)
    shift = matplotlib.transforms.ScaledTranslation(6 / 72, 0, ax.figure.dpi_scale_trans)
    positions = _spread([e[0] for e in ends], 0.06 * (high - low))
    for (_, x, label), y_text in zip(ends, positions, strict=True):
        ax.text(
            x,
            y_text,
            label,
            transform=ax.transData + shift,
            va="center",
            color=INK_SOFT,
            fontsize=8,
            clip_on=False,
        )


def save(fig, out: Path, name: str) -> None:
    for fmt in ("pdf", "png"):
        fig.savefig(out / f"{name}.{fmt}", dpi=200)


def load(results: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    runs = pd.read_csv(results / "runs.csv")
    simi = pd.read_csv(results / "similarity.csv")
    llm = pd.read_csv(results / "llm.csv") if (results / "llm.csv").exists() else None
    return runs, simi, llm


def load_extra(results: Path) -> pd.DataFrame | None:
    path = results / "similarity_extra.csv"
    return pd.read_csv(path) if path.exists() else None


def fraction_axis(ax, fractions) -> None:
    fractions = sorted(fractions)
    ax.set_xscale("log")
    ax.set_xlim(fractions[0] / 1.3, fractions[-1] * 1.35)
    ax.xaxis.set_major_locator(FixedLocator(fractions))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:g} %"))
    ax.set_xlabel("Доля пользователей в обучении", color=INK)


def rec_vs_reference(
    simi: pd.DataFrame, runs: pd.DataFrame, reference: str, measure: str = "mknn"
) -> pd.DataFrame:
    """Rows comparing a full-data run with ``reference`` (PMI or a language model)."""
    rows = simi[
        (simi["measure"] == measure)
        & simi.get("subset", pd.Series(np.nan, index=simi.index)).isna()
    ]
    a_is_run = rows["a"].isin(runs["run"]) & (rows["b"] == reference)
    b_is_run = rows["b"].isin(runs["run"]) & (rows["a"] == reference)
    out = pd.concat([rows[a_is_run].assign(run=rows["a"]), rows[b_is_run].assign(run=rows["b"])])
    return out.merge(runs, on="run")


def figure_quality(runs: pd.DataFrame, out: Path) -> None:
    full = runs[runs["fraction"] == 1.0]
    fig, ax = new_axes()
    lines_by_model(ax, full, "dim", "test_ndcg@10")
    dims_axis(ax, full["dim"].unique())
    comma_axis(ax, 2)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("NDCG@10 на тесте", color=INK)
    save(fig, out, "quality_vs_dim")


def figure_pmi(simi, runs, out: Path) -> pd.DataFrame:
    table = rec_vs_reference(simi, runs, PMI)
    table = table[table["fraction"] == 1.0]
    fig, ax = new_axes()
    lines_by_model(ax, table, "dim", "calibrated")
    dims_axis(ax, table["dim"].unique())
    comma_axis(ax, 2)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Сходство с PMI, mutual $k$-NN", color=INK)
    save(fig, out, "pmi_vs_dim")
    return table


def pair_table(simi: pd.DataFrame, measure: str = "mknn") -> pd.DataFrame:
    """Rec-vs-rec comparisons of full-data runs with parsed names."""
    rows = simi[simi["measure"] == measure].copy()
    pa, pb = rows["a"].map(parse), rows["b"].map(parse)
    keep = pa.notna() & pb.notna()
    rows, pa, pb = rows[keep], pa[keep], pb[keep]
    for side, parsed in (("a", pa), ("b", pb)):
        for field in ("model", "dim", "fraction", "seed"):
            rows[f"{side}_{field}"] = parsed.map(lambda p, f=field: p[f])
    return rows[(rows["a_fraction"] == 1.0) & (rows["b_fraction"] == 1.0)]


def figure_pairs(simi: pd.DataFrame, out: Path, dim: int = 64) -> pd.DataFrame | None:
    """Mean calibrated mutual k-NN between model types at one size; the diagonal holds
    copies of the same model trained with different seeds."""
    pairs = pair_table(simi)
    present = set(pairs["a_model"]) | set(pairs["b_model"])
    at_dim = pairs[(pairs["a_dim"] == dim) & (pairs["b_dim"] == dim)]
    name = f"pairs_d{dim}"
    if present - (set(at_dim["a_model"]) | set(at_dim["b_model"])):
        # not every model was trained at this size: average over all sizes instead
        name = "pairs_all"
        at_dim = pairs[(pairs["a_model"] != pairs["b_model"]) | (pairs["a_dim"] == pairs["b_dim"])]
    pairs = at_dim
    if pairs.empty:
        return None
    models = [m for m in MODELS if m in set(pairs["a_model"]) | set(pairs["b_model"])]
    matrix = pd.DataFrame(np.nan, index=models, columns=models)
    for a in models:
        for b in models:
            sel = pairs[
                ((pairs["a_model"] == a) & (pairs["b_model"] == b))
                | ((pairs["a_model"] == b) & (pairs["b_model"] == a))
            ]
            if a == b:
                sel = sel[sel["a_seed"] != sel["b_seed"]]
            if len(sel):
                matrix.loc[a, b] = sel["calibrated"].mean()
    fig = Figure(figsize=(3.3, 2.7))
    fig.subplots_adjust(left=0.24, right=0.97, top=0.97, bottom=0.14)
    ax = fig.subplots()
    values = matrix.to_numpy(dtype=float)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#f4f8fd", BLUES[2]])
    ax.imshow(values, cmap=cmap, vmin=0, vmax=np.nanmax(values) * 1.05)
    for i in range(len(models)):
        for j in range(len(models)):
            if np.isfinite(values[i, j]):
                dark = values[i, j] > 0.6 * np.nanmax(values)
                ax.text(
                    j,
                    i,
                    _comma(values[i, j], 3),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if dark else INK,
                )
    labels = [MODELS[m] for m in models]
    ax.set_xticks(range(len(models)), labels, color=INK_SOFT)
    ax.set_yticks(range(len(models)), labels, color=INK_SOFT)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, out, name)
    return matrix


def figure_quality_vs_alignment(pmi_table: pd.DataFrame, out: Path) -> None:
    fig, ax = new_axes()
    for model, color in COLORS.items():
        d = pmi_table[pmi_table["model"] == model]
        if d.empty:
            continue
        ax.scatter(
            d["calibrated"],
            d["test_ndcg@10"],
            s=18,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
            label=MODELS[model],
        )
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    comma_axis(ax, 2)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, 2)))
    ax.set_xlabel("Сходство с PMI, mutual $k$-NN", color=INK)
    ax.set_ylabel("NDCG@10 на тесте", color=INK)
    save(fig, out, "quality_vs_pmi")


def figure_subsets(simi: pd.DataFrame, runs: pd.DataFrame, out: Path) -> None:
    """Raw mutual k-NN with PMI on random subsets of items and on all of them."""
    if "subset" not in simi:
        return
    sub = simi[simi["subset"].notna() & (simi["b"] == PMI) & simi["a"].isin(runs["run"])]
    if sub.empty:
        return
    probes = sub["a"].unique()
    whole = simi[
        simi["subset"].isna()
        & (simi["measure"] == "mknn")
        & (simi["b"] == PMI)
        & simi["a"].isin(probes)
    ]
    table = pd.concat([sub, whole]).merge(runs, left_on="a", right_on="run")
    fig, ax = new_axes()
    ends = []
    for model, color in COLORS.items():
        d = table[table["model"] == model]
        if d.empty:
            continue
        g = d.groupby("n_items")["score"].mean()
        ax.plot(g.index, g.values, color=color, lw=1.4, marker="o", ms=4, mec="white", mew=0.7)
        ends.append((float(g.values[-1]), float(g.index[-1]), MODELS[model]))
    chance = table.groupby("n_items")["chance"].first()
    ax.plot(chance.index, chance.values, color=MUTED, lw=0.9, ls=(0, (4, 3)))
    ax.text(
        chance.index[0],
        chance.values[0] * 1.6 + 0.005,
        "случайный уровень $k/(n-1)$",
        color=INK_SOFT,
        fontsize=7.5,
        va="bottom",
    )
    label_ends(ax, ends)
    ax.set_xscale("log")
    ax.set_xlim(chance.index.min() / 1.2, chance.index.max() * 1.2)
    ax.xaxis.set_major_locator(FixedLocator(sorted(chance.index)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    comma_axis(ax, 2)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Число фильмов в выборке $n$", color=INK)
    ax.set_ylabel("Сходство с PMI, mutual $k$-NN (сырое)", color=INK)
    save(fig, out, "pmi_vs_items")


def figure_fractions(simi: pd.DataFrame, runs: pd.DataFrame, out: Path) -> None:
    """Similarity with PMI against the share of users used for training."""
    rows = simi[
        (simi["measure"] == "mknn") & simi["a"].str.endswith("@subset") & (simi["b"] == PMI)
    ].copy()
    if rows.empty or rows["a"].nunique() < 2:
        return
    rows["run"] = rows["a"].str.removesuffix("@subset")
    table = rows.merge(runs, on="run")
    fig, ax = new_axes()
    lines_by_model(ax, table, "fraction", "calibrated")
    fraction_axis(ax, table["fraction"].unique())
    comma_axis(ax, 2)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Сходство с PMI, mutual $k$-NN", color=INK)
    save(fig, out, "pmi_vs_fraction")


def genre_baseline(extra: pd.DataFrame, runs: pd.DataFrame, dim: int) -> pd.Series | None:
    """Calibrated mutual k-NN of multi-hot genres with every model at size ``dim``."""
    rows = extra[
        (extra["group"] == "baselines")
        & (extra["a"] == "genres")
        & (extra["measure"] == "mknn")
        & extra["b"].isin(runs["run"])
    ]
    rows = rows.assign(run=rows["b"]).merge(runs, on="run")
    rows = rows[(rows["fraction"] == 1.0) & (rows["dim"] == dim)]
    return rows.groupby("model")["calibrated"].mean() if len(rows) else None


def figure_llm(simi, runs, llm, out: Path, extra=None, dim: int = 64) -> pd.DataFrame | None:
    if llm is None or llm.empty:
        return None
    rows = []
    for _, model in llm.iterrows():
        t = rec_vs_reference(simi, runs, model["llm"])
        t = t[(t["fraction"] == 1.0) & (t["dim"] == dim)]
        rows.append(t.assign(llm=model["llm"], llm_params_b=model["num_params"] / 1e9))
    table = pd.concat(rows)
    if table.empty:
        return None
    fig, ax = new_axes()
    genres = None if extra is None else genre_baseline(extra, runs, dim)
    if genres is not None:
        # the same comparison for multi-hot genres, a representation without any network
        sizes = sorted(table["llm_params_b"].unique())
        for model, value in genres.items():
            # stops at the last point, so that it never runs under the line labels
            ax.hlines(
                value,
                sizes[0] / 1.25,
                sizes[-1],
                color=COLORS[model],
                lw=1.0,
                ls=(0, (4, 3)),
                zorder=2,
            )
    lines_by_model(ax, table, "llm_params_b", "calibrated")
    if genres is not None:
        handles = [
            Line2D([], [], color=INK_SOFT, lw=1.4, marker="o", ms=4, mec="white", mew=0.7),
            Line2D([], [], color=INK_SOFT, lw=1.0, ls=(0, (4, 3))),
        ]
        ax.legend(
            handles,
            ["BLOOMZ: название, год, жанры", "только жанры, без нейросети"],
            frameon=False,
            fontsize=7.5,
            loc="lower right",
        )
    sizes = sorted(table["llm_params_b"].unique())
    ax.set_xscale("log")
    ax.set_xlim(sizes[0] / 1.25, sizes[-1] * 1.3)
    ax.xaxis.set_major_locator(FixedLocator(sizes))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2g}".replace(".", ",")))
    comma_axis(ax, 3)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Размер языковой модели BLOOMZ, млрд параметров", color=INK)
    ax.set_ylabel("Сходство с BLOOMZ, mutual $k$-NN", color=INK)
    save(fig, out, f"llm_vs_size_d{dim}")
    return table


def fraction_pairs(extra: pd.DataFrame, measure: str = "mknn") -> pd.DataFrame:
    """Runs trained on the same share of users compared with each other; ``model`` is set
    for two seeds of one model, ``pair`` for two different models."""
    rows = extra[(extra["group"] == "fractions") & (extra["measure"] == measure)].copy()
    pa = [parse(n.removesuffix("@subset")) for n in rows["a"]]
    pb = [parse(n.removesuffix("@subset")) for n in rows["b"]]
    rows["fraction"] = [p["fraction"] for p in pa]
    rows["model"] = [
        x["model"] if x["model"] == y["model"] else "" for x, y in zip(pa, pb, strict=True)
    ]
    rows["pair"] = [
        "–".join(sorted((x["model"], y["model"]))) if x["model"] != y["model"] else ""
        for x, y in zip(pa, pb, strict=True)
    ]
    return rows


def figure_agreement_fractions(extra, out: Path) -> pd.DataFrame | None:
    """Agreement of seed copies (left) and of different architectures (right) against the
    share of users the models were trained on, on the items every share has seen."""
    if extra is None or not (extra["group"] == "fractions").any():
        return None
    table = fraction_pairs(extra)
    fig = Figure(figsize=(7.4, 3.0))
    fig.subplots_adjust(left=0.085, right=0.855, top=0.9, bottom=0.16, wspace=0.5)
    left, right = fig.subplots(1, 2, sharey=True)
    left.set_ylim(0, table["calibrated"].max() * 1.06)
    for ax, title in ((left, "Копии одной модели (разные сиды)"), (right, "Разные архитектуры")):
        style_axes(ax)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
    lines_by_model(left, table[table["model"] != ""], "fraction", "calibrated")
    lines_by(right, table[table["pair"] != ""], "pair", "fraction", "calibrated", PAIRS)
    for ax in (left, right):
        fraction_axis(ax, table["fraction"].unique())
    comma_axis(left, 1)
    left.set_ylabel("Согласие моделей, mutual $k$-NN", color=INK)
    save(fig, out, "agreement_vs_fraction")
    return table.groupby(["model", "pair", "fraction"])["calibrated"].mean().unstack()


def figure_pmi_kinds(simi, extra, runs, out: Path, dim: int = 64) -> pd.DataFrame | None:
    """Similarity of every model with user-level PMI and with PMI over a window of 5."""
    if extra is None or not (extra["group"] == "window").any():
        return None
    user = rec_vs_reference(simi, runs, PMI)
    window = extra[
        (extra["group"] == "window")
        & (extra["measure"] == "mknn")
        & (extra["b"] == "pmi_w5_a0.75")
        & extra["a"].isin(runs["run"])
    ]
    window = window.assign(run=window["a"]).merge(runs, on="run")
    table = pd.concat([user.assign(ref=0), window.assign(ref=1)])
    table = table[(table["fraction"] == 1.0) & (table["dim"] == dim)]
    fig, ax = new_axes(
        figsize=(3.4, 3.0), margins={"left": 0.2, "right": 0.75, "top": 0.96, "bottom": 0.16}
    )
    lines_by_model(ax, table, "ref", "calibrated")
    names = {0: "по пользователям", 1: "по окну из 5"}
    ax.set_xlim(-0.3, 1.3)
    ax.xaxis.set_major_locator(FixedLocator([0, 1]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: names.get(round(v), "")))
    ax.set_xlabel("Эталон PMI", color=INK)
    comma_axis(ax, 2)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(f"Сходство с PMI ($d={dim}$), mutual $k$-NN", color=INK)
    save(fig, out, f"pmi_user_vs_window_d{dim}")
    return table.groupby(["model", "ref"])["calibrated"].mean().unstack()


WINDOWS = ["1", "2", "3", "5", "10", "20", "50", "100", "200", "all"]
WINDOW_LABELS = ["1", "2", "3", "5", "10", "20", "50", "100", "200", "вся"]
SASREC_DIMS = {16: "#5dcaa5", 64: "#1d9e75", 256: "#04342c"}


def window_axis(ax) -> None:
    ax.set_xticks(range(len(WINDOWS)), WINDOW_LABELS)
    ax.set_xlim(-0.4, len(WINDOWS) - 0.6)
    ax.set_xlabel("Окно PMI $w$, фильмов", color=INK)


def fingerprint_table(extra: pd.DataFrame, measure: str = "mknn") -> pd.DataFrame:
    """Every full-data run against PMI at every window, with parsed names and the window
    position 0..9 (1, 2, ..., 200 positions, whole history)."""
    rows = extra[(extra["group"] == "fingerprint") & (extra["measure"] == measure)].copy()
    rows["w"] = rows["b"].str.extract(r"^pmi_w(\w+?)_a")[0]
    rows["pos"] = rows["w"].map({w: i for i, w in enumerate(WINDOWS)})
    parsed = rows["a"].map(parse)
    for field in ("model", "dim", "seed"):
        rows[field] = parsed.map(lambda p, f=field: p[f])
    return rows


def figure_fingerprint(extra, out: Path) -> pd.DataFrame | None:
    """Left: MF, Item2Vec and SASRec at d = 64 on the window ruler. Right: SASRec at
    d = 16, 64, 256; the big dot marks the peak of each line."""
    if extra is None or not (extra["group"] == "fingerprint").any():
        return None
    table = fingerprint_table(extra)
    fig = Figure(figsize=(7.4, 3.0))
    fig.subplots_adjust(left=0.08, right=0.89, top=0.9, bottom=0.16, wspace=0.3)
    left, right = fig.subplots(1, 2, sharey=True)
    for ax, title in ((left, "Три модели, $d=64$"), (right, "SASRec при разном $d$")):
        style_axes(ax)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
    lines_by_model(left, table[table["dim"] == 64], "pos", "calibrated")
    sasrec = table[table["model"] == "sasrec"]
    starts = []
    for dim, color in SASREC_DIMS.items():
        g = sasrec[sasrec["dim"] == dim].groupby("pos")["calibrated"].mean()
        right.plot(g.index, g, color=color, lw=1.4, marker="o", ms=3.5, mec="white", mew=0.6)
        peak = g.idxmax()
        right.plot(peak, g[peak], "o", color=color, ms=7, mec="white", mew=0.8, zorder=5)
        starts.append((float(g.iloc[0]), dim))
    starts.sort()
    for y, (_, dim) in zip(_spread([s for s, _ in starts], 0.025), starts, strict=True):
        right.text(-0.55, y, f"$d={dim}$", ha="right", va="center", color=INK_SOFT, fontsize=8)
    for ax in (left, right):
        window_axis(ax)
    left.set_ylim(0, 0.45)
    comma_axis(left, 1)
    left.set_ylabel("Сходство с PMI, mutual $k$-NN", color=INK)
    save(fig, out, "window_fingerprint")
    return table.groupby(["model", "dim", "w"])["calibrated"].mean().unstack()[WINDOWS]


def window_prediction(simi: pd.DataFrame, extra) -> dict | None:
    """How well the window centres of two runs predict their agreement: least squares of
    the calibrated mutual k-NN of every cross-architecture pair of full-data runs on the
    pair type alone, and on the pair type plus |centre_a - centre_b|."""
    if extra is None or not (extra["group"] == "fingerprint").any():
        return None
    table = fingerprint_table(extra)
    centre = {
        run: window_centre(g.sort_values("pos")["calibrated"].to_numpy())
        for run, g in table.groupby("a")
    }
    pairs = pair_table(simi)
    pairs = pairs[pairs["a_model"] != pairs["b_model"]].copy()
    pairs["type"] = [
        "–".join(sorted(p)) for p in zip(pairs["a_model"], pairs["b_model"], strict=True)
    ]
    pairs["delta"] = (pairs["a"].map(centre) - pairs["b"].map(centre)).abs()
    types = pd.get_dummies(pairs["type"]).to_numpy(float)
    y = pairs["calibrated"].to_numpy()
    with_delta = np.column_stack([types, pairs["delta"].to_numpy()])
    coef = np.linalg.lstsq(with_delta, y, rcond=None)[0]
    return {
        "pairs": len(pairs),
        "r2_type": r_squared(types, y),
        "r2_type_delta": r_squared(with_delta, y),
        "slope_delta": float(coef[-1]),
        "centres": pd.Series(centre)
        .groupby(lambda r: parse(r)["model"] + f"_d{parse(r)['dim']}")
        .mean()
        .round(2)
        .to_dict(),
    }


def truncation_table(extra) -> pd.DataFrame | None:
    """Agreement of runs reduced to their top 16 or 32 directions, by pair and width."""
    if extra is None or not (extra["group"] == "truncation").any():
        return None
    rows = extra[(extra["group"] == "truncation") & (extra["measure"] == "mknn")].copy()
    pattern = r"^(?P<model>[a-z0-9]+)_d(?P<dim>\d+)_f1_s\d+@r(?P<rank>\d+)$"
    a, b = rows["a"].str.extract(pattern), rows["b"].str.extract(pattern)
    rows["pair"] = [
        "–".join(sorted(p)) if p[0] != p[1] else f"копии {p[0]}"
        for p in zip(a["model"], b["model"], strict=True)
    ]
    rows["rank"], rows["dim"] = a["rank"].astype(int), a["dim"].astype(int)
    return rows.groupby(["pair", "rank", "dim"])["calibrated"].mean().unstack()


def main() -> None:
    results, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    runs, simi, llm = load(results)
    extra = load_extra(results)
    rc = {
        "font.family": _font("CMU Serif"),
        "font.size": 9.5,
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
    }
    with matplotlib.rc_context(rc):
        figure_quality(runs, out)
        pmi_table = figure_pmi(simi, runs, out)
        figure_quality_vs_alignment(pmi_table, out)
        matrix = figure_pairs(simi, out)
        figure_subsets(simi, runs, out)
        figure_fractions(simi, runs, out)
        llm_table = figure_llm(simi, runs, llm, out, extra)
        agreement = figure_agreement_fractions(extra, out)
        kinds = figure_pmi_kinds(simi, extra, runs, out)
        fingerprint = figure_fingerprint(extra, out)
    prediction = window_prediction(simi, extra)
    truncation = truncation_table(extra)

    summary = (
        pmi_table.groupby(["model", "dim"])
        .agg(ndcg=("test_ndcg@10", "mean"), pmi_mknn=("calibrated", "mean"))
        .reset_index()
    )
    pairs = pair_table(simi)
    same = pairs[(pairs["a_model"] == pairs["b_model"]) & (pairs["a_dim"] == pairs["b_dim"])]
    seeds = same.groupby(["a_model", "a_dim"])["calibrated"].mean().rename("seed_mknn")
    summary = summary.merge(seeds, left_on=["model", "dim"], right_index=True, how="left")
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    if matrix is not None:
        print(matrix.round(4).to_string())
    if llm_table is not None:
        print(llm_table.groupby(["llm", "model"])["calibrated"].mean().round(4).to_string())
    for table in (agreement, kinds, fingerprint, truncation):
        if table is not None:
            print(table.round(3).to_string())
    if prediction is not None:
        print(
            f"window centres predict agreement of {prediction['pairs']} cross-architecture "
            f"pairs: R2 {prediction['r2_type']:.3f} (pair type) -> "
            f"{prediction['r2_type_delta']:.3f} (type + |centre difference|), "
            f"slope {prediction['slope_delta']:.4f}"
        )
        print("window centres:", prediction["centres"])


if __name__ == "__main__":
    main()
