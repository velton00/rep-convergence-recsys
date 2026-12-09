"""Figures of the window experiments.

Usage: python scripts/views_figures.py results/views results/movielens results/views/figures

Reads results/views/similarity.csv (scripts/views_analysis.py) and, for the main runs,
results/movielens/similarity.csv and similarity_extra.csv; prints the numbers behind
every figure.

views_windows  Item2Vec trained with growing windows: its fingerprint on the window
               ruler, and its noise-corrected agreement with MF and SASRec.
views_order    SASRec on the last 200, 50 or 10 films and on shuffled histories, on the
               window ruler next to MF.
views_halves   agreement of models trained on the same or on disjoint halves of users.
"""

import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

from repconv.analysis import noise_corrected
from repconv.plotting import AXIS, GRID, INK, INK_SOFT, _comma, _font

WINDOWS = ["1", "2", "3", "5", "10", "20", "50", "100", "200", "all"]
WINDOW_LABELS = ["1", "2", "3", "5", "10", "20", "50", "100", "200", "вся"]
TRAIN_WINDOWS = ["1", "2", "5", "10", "20", "50", "all"]
I2V_SHOWN = {  # training window: (label, colour), a sequential ramp of the Item2Vec hue
    "1": ("обучен с окном 1", "#f4b58f"),
    "5": ("обучен с окном 5", "#eb6834"),
    "50": ("обучен с окном 50", "#b04212"),
    "all": ("обучен на всей истории", "#5f2105"),
}
TARGETS = {"mf_d64_f1": ("с MF", "#2a78d6"), "sasrec_d64_f1": ("с SASRec", "#1baf7a")}
ORDER = {  # series: (label, colour)
    "sasrec_d64_f1": ("200 последних", "#04342c"),
    "sasrec_d64_len50": ("50 последних", "#1d9e75"),
    "sasrec_d64_len10": ("10 последних", "#5dcaa5"),
    "sasrec_d64_shuffled": ("случайный порядок", "#6250d6"),
    "mf_d64_f1": ("MF", "#2a78d6"),
}
HALF_ROWS = {
    "item2vec-sasrec": "Item2Vec – SASRec",
    "mf-sasrec": "MF – SASRec",
    "item2vec-mf": "MF – Item2Vec",
    "copies item2vec": "копии Item2Vec",
    "copies sasrec": "копии SASRec",
    "copies mf": "копии MF",
}
SAME, DIFFERENT = "#3d3d3a", "#b4b2a9"


def family(run: str) -> str:
    return re.sub(r"_s\d+$", "", run)


def style(ax) -> None:
    ax.tick_params(colors=INK_SOFT, length=2.5, width=0.6, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def comma(ax, digits: int, axis: str = "y") -> None:
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    target.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, digits)))


def soft_legend(legend) -> None:
    for text in legend.get_texts():
        text.set_color(INK_SOFT)
    if legend.get_title():
        legend.get_title().set_color(INK_SOFT)


def fingerprints(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean calibrated mutual k-NN with PMI per family (rows) and window (columns)."""
    fp = rows[rows["b"].str.startswith("pmi_w") & (rows["measure"] == "mknn")].copy()
    fp["w"] = fp["b"].str.extract(r"^pmi_w(\w+?)_a")[0]
    fp["family"] = fp["a"].map(family)
    return fp.groupby(["family", "w"])["calibrated"].mean().unstack()[WINDOWS]


def copies(views: pd.DataFrame, main: pd.DataFrame) -> pd.Series:
    """Mean calibrated mutual k-NN of seed copies for every family."""
    v = views[(views["group"] == "pairs") & (views["measure"] == "mknn")]
    m = main[
        (main["measure"] == "mknn")
        & main["a"].str.match(r"^(mf|item2vec|sasrec)_d64_f1_s\d$")
        & main["b"].str.match(r"^(mf|item2vec|sasrec)_d64_f1_s\d$")
    ]
    m = m[m["a"].map(family) == m["b"].map(family)]
    both = pd.concat([v, m])
    return both.groupby(both["a"].map(family))["calibrated"].mean()


def draw_fingerprint(ax, values, color, label, lw=1.4):
    x = np.arange(len(values))
    (line,) = ax.plot(x, values, color=color, lw=lw, marker="o", ms=3.5, mec="white", mew=0.6)
    peak = int(np.nanargmax(values))
    ax.plot(x[peak], values[peak], "o", color=color, ms=6.5, mec="white", mew=0.8, zorder=5)
    return line, label


def window_ruler(ax) -> None:
    ax.set_xticks(np.arange(len(WINDOWS)), WINDOW_LABELS)
    ax.set_xlim(-0.4, len(WINDOWS) - 0.6)
    ax.set_xlabel("Окно PMI $w$, позиций", color=INK)


def figure_windows(views, main, out: Path) -> pd.DataFrame:
    fp = fingerprints(views[views["group"] == "fingerprint"])
    fig = Figure(figsize=(7.4, 3.0))
    fig.subplots_adjust(left=0.08, right=0.9, top=0.9, bottom=0.16, wspace=0.35)
    left, right = fig.subplots(1, 2)
    handles = [
        draw_fingerprint(left, fp.loc[f"item2vec_d64_w{w}"].to_numpy(), color, label)
        for w, (label, color) in I2V_SHOWN.items()
    ]
    legend = left.legend(
        [h for h, _ in handles],
        [t for _, t in handles],
        fontsize=7.5,
        frameon=False,
        loc="lower right",
        handlelength=1.8,
    )
    soft_legend(legend)
    left.set_ylim(0, 0.4)
    window_ruler(left)
    left.set_ylabel("Сходство с PMI, mutual $k$-NN", color=INK)
    left.set_title("Item2Vec с разным окном обучения", loc="left", fontsize=9, color=INK)

    cp = copies(views, main)
    fam = views[(views["group"] == "families") & (views["measure"] == "mknn")].copy()
    fam["fa"], fam["fb"] = fam["a"].map(family), fam["b"].map(family)
    fam["corrected"] = noise_corrected(fam["calibrated"], fam["fa"].map(cp), fam["fb"].map(cp))
    x = np.arange(len(TRAIN_WINDOWS))
    rows = []
    for target, (label, color) in TARGETS.items():
        g = fam[fam["fb"] == target]
        stats = (
            g.groupby("fa")["corrected"]
            .agg(["mean", "min", "max"])
            .reindex([f"item2vec_d64_w{w}" for w in TRAIN_WINDOWS])
        )
        right.errorbar(
            x,
            stats["mean"],
            yerr=[stats["mean"] - stats["min"], stats["max"] - stats["mean"]],
            color=color,
            lw=1.4,
            marker="o",
            ms=4,
            mec="white",
            mew=0.7,
            elinewidth=0.8,
            capsize=1.5,
        )
        right.text(
            x[-1] + 0.25, stats["mean"].iloc[-1], label, va="center", color=INK_SOFT, fontsize=8
        )
        rows.append(stats["mean"].rename(label))
    right.set_xticks(x, [w if w != "all" else "вся" for w in TRAIN_WINDOWS])
    right.set_xlim(-0.4, len(x) - 0.6)
    right.set_ylim(0, 1.0)
    right.set_xlabel("Окно обучения Item2Vec", color=INK)
    right.set_ylabel("Согласие с поправкой на шум", color=INK)
    right.set_title("Согласие Item2Vec с MF и SASRec", loc="left", fontsize=9, color=INK)
    for ax in (left, right):
        style(ax)
        comma(ax, 1)
    save(fig, out, "views_windows")
    return pd.concat(rows, axis=1)


def figure_order(views, main_extra, out: Path) -> pd.DataFrame:
    fp = pd.concat(
        [
            fingerprints(views[views["group"] == "fingerprint"]),
            fingerprints(main_extra[main_extra["group"] == "fingerprint"]),
        ]
    )
    fig = Figure(figsize=(4.6, 3.0))
    fig.subplots_adjust(left=0.14, right=0.69, top=0.96, bottom=0.16)
    ax = fig.subplots()
    style(ax)
    x = np.arange(len(WINDOWS))
    handles = {}
    for series, (label, color) in ORDER.items():
        y = fp.loc[series].to_numpy()
        if series == "mf_d64_f1":
            (line,) = ax.plot(x, y, color=color, lw=1.0, ls=(0, (4, 3)), zorder=2)
        else:
            (line,) = ax.plot(
                x, y, color=color, lw=1.4, marker="o", ms=4, mec="white", mew=0.7, zorder=3
            )
        handles[series] = (line, label)
    window_ruler(ax)
    ax.set_ylim(0, 0.42)
    comma(ax, 1)
    ax.set_ylabel("Сходство с PMI, mutual $k$-NN", color=INK)
    sasrec = [handles[s] for s in ORDER if s != "mf_d64_f1"]
    common = {"frameon": False, "fontsize": 8, "handlelength": 1.8, "borderaxespad": 0}
    first = fig.legend(
        [h for h, _ in sasrec],
        [t for _, t in sasrec],
        title="SASRec, история:",
        title_fontsize=8,
        alignment="left",
        loc="upper left",
        bbox_to_anchor=(0.71, 0.96),
        **common,
    )
    fig.draw_without_rendering()
    box = first.get_window_extent().transformed(fig.transFigure.inverted())
    second = fig.legend(
        [handles["mf_d64_f1"][0]],
        ["MF"],
        loc="upper left",
        bbox_to_anchor=(0.71, box.y0 - 0.035),
        **common,
    )
    soft_legend(first)
    soft_legend(second)
    save(fig, out, "views_order")
    return fp.loc[list(ORDER)]


def halves_table(views: pd.DataFrame) -> pd.DataFrame:
    h = views[
        (views["group"] == "halves")
        & ~views["b"].str.startswith("pmi")
        & (views["measure"] == "mknn")
    ].copy()
    pattern = r"^(?P<m>[a-z0-9]+)_d64_half(?P<h>\d)_s\d+$"
    a, b = h["a"].str.extract(pattern), h["b"].str.extract(pattern)
    same_model = a["m"] == b["m"]
    pair = ["-".join(sorted(p)) for p in zip(a["m"], b["m"], strict=True)]
    h["kind"] = np.where(same_model, "copies " + a["m"], pair)
    h["people"] = np.where(a["h"] == b["h"], "same", "different")
    return h.groupby(["kind", "people"])["calibrated"].mean().unstack()


def figure_halves(views, out: Path) -> pd.DataFrame:
    table = halves_table(views).reindex(list(HALF_ROWS))
    fig = Figure(figsize=(4.6, 3.0))
    fig.subplots_adjust(left=0.27, right=0.95, top=0.88, bottom=0.16)
    ax = fig.subplots()
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.5)
    y = np.arange(len(table))[::-1]
    height = 0.36
    bars = {}
    for offset, people, color, label in (
        (height / 2, "same", SAME, "одна группа"),
        (-height / 2, "different", DIFFERENT, "разные группы"),
    ):
        bars[label] = ax.barh(y + offset, table[people], height=height, color=color)
        for yy, value in zip(y + offset, table[people], strict=True):
            ax.text(value + 0.006, yy, _comma(value, 2), va="center", fontsize=6.5, color=INK_SOFT)
    ax.set_yticks(y, list(HALF_ROWS.values()), fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.68)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, 1)))
    ax.set_xlabel("Калиброванная доля общих соседей", color=INK)
    legend = fig.legend(
        list(bars.values()),
        list(bars),
        loc="upper center",
        bbox_to_anchor=(0.6, 0.99),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        handlelength=1.4,
    )
    soft_legend(legend)
    save(fig, out, "views_halves")
    return table


def save(fig, out: Path, name: str) -> None:
    for fmt in ("pdf", "png"):
        fig.savefig(out / f"{name}.{fmt}", dpi=220)


def main() -> None:
    views_dir, main_dir, out = (Path(a) for a in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    views = pd.read_csv(views_dir / "similarity.csv")
    main = pd.read_csv(main_dir / "similarity.csv")
    main = main[main["subset"].isna()] if "subset" in main else main
    extra = pd.read_csv(main_dir / "similarity_extra.csv")
    rc = {"font.family": _font("CMU Serif"), "font.size": 9.5, "mathtext.fontset": "cm",
          "pdf.fonttype": 42}  # fmt: skip
    with matplotlib.rc_context(rc):
        windows = figure_windows(views, main, out)
        order = figure_order(views, extra, out)
        halves = figure_halves(views, out)
    print("noise-corrected agreement of Item2Vec by training window:")
    print(windows.round(3).to_string())
    print("fingerprints of the order runs:")
    print(order.round(3).to_string())
    halves["ratio"] = halves["different"] / halves["same"]
    print(halves.round(3).to_string())


if __name__ == "__main__":
    main()
