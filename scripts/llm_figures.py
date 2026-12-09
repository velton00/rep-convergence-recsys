"""Figures of the language model run (scripts/run_llm.py): agreement of Qwen2.5 with
the recommenders by model size and text, and the window ruler of Qwen next to MF, Item2Vec
and SASRec.

Usage: python scripts/llm_figures.py results/llm results/llm/figures
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from repconv.plotting import _font

INK, INK_SOFT, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MODEL_COLORS = {"mf_d64_f1": "#2a78d6", "item2vec_d64_f1": "#eb6834", "sasrec_d64_f1": "#1baf7a"}
MODEL_NAMES = {"mf_d64_f1": "MF", "item2vec_d64_f1": "Item2Vec", "sasrec_d64_f1": "SASRec"}
SIZES = {
    "Qwen__Qwen2.5-0.5B": 0.5,
    "Qwen__Qwen2.5-1.5B": 1.5,
    "Qwen__Qwen2.5-3B": 3,
    "Qwen__Qwen2.5-7B": 7,
    "Qwen__Qwen2.5-14B": 14,
}
TEXTS = {  # variant: (label, colour)
    "title_genres": ("название, год, жанры", "#eda100"),
    "title_rating": ("название, год,\nстатистика оценок", "#6250d6"),
    "title": ("название и год", "#0d366b"),
    "title_plot": ("название, год, сюжет", "#e34948"),
}
SIZE_RAMP = ["#c6bff1", "#9e92e6", "#7a69d9", "#5440bd", "#2f1f86"]
WINDOWS = ["1", "2", "3", "5", "10", "20", "50", "100", "200", "all"]
WINDOW_LABELS = ["1", "2", "3", "5", "10", "20", "50", "100", "200", "вся"]
MAIN = list(MODEL_COLORS)


def comma(digits: int) -> FuncFormatter:
    return FuncFormatter(lambda v, _: f"{v:.{digits}f}".replace(".", ","))


def style(ax) -> None:
    ax.tick_params(colors=INK_SOFT, length=2.5, width=0.6, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))


def size_figure(s: pd.DataFrame, out: Path) -> None:
    llm = s[(s.a_kind == "llm") & (s.measure == "mknn") & (s.reading == "mean")]
    llm = llm[llm.b_family.isin(MAIN)].assign(size=lambda d: d.llm.map(SIZES))
    base = s[(s.a_kind == "baseline") & (s.measure == "mknn") & s.b_family.isin(MAIN)]
    genres = base[base.a == "genres"]["calibrated"].mean()

    fig = Figure(figsize=(4.6, 3.0))
    fig.subplots_adjust(left=0.15, right=0.64, top=0.96, bottom=0.16)
    ax = fig.subplots()
    style(ax)
    sizes = sorted(SIZES.values())
    x = np.log(sizes)
    handles = []
    for variant, (label, color) in TEXTS.items():
        y = llm[llm.variant == variant].groupby("size")["calibrated"].mean().reindex(sizes)
        (line,) = ax.plot(x, y, color=color, lw=1.4, marker="o", ms=4, mec="white", mew=0.7)
        handles.append((line, label))
    ax.axhline(genres, color=TEXTS["title_genres"][1], lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(x, [f"{v:g}".replace(".", ",") for v in sizes])
    ax.set_xlim(x[0] - 0.25, x[-1] + 0.25)
    ax.set_ylim(0, 0.12)
    ax.yaxis.set_major_formatter(comma(2))
    ax.set_xlabel("Размер Qwen2.5, млрд параметров", color=INK)
    ax.set_ylabel("Сходство с MF, Item2Vec, SASRec", color=INK)

    common = {"frameon": False, "fontsize": 8, "handlelength": 1.8, "borderaxespad": 0}
    first = fig.legend(
        [h for h, _ in handles],
        [t for _, t in handles],
        title="Описание фильма:",
        title_fontsize=8,
        alignment="left",
        loc="upper left",
        bbox_to_anchor=(0.66, 0.96),
        **common,
    )
    fig.draw_without_rendering()
    box = first.get_window_extent().transformed(fig.transFigure.inverted())
    dashed = Line2D([], [], color=TEXTS["title_genres"][1], lw=1.0, ls=(0, (4, 3)))
    second = fig.legend(
        [dashed],
        ["вектор жанров,\nбез нейросети"],
        loc="upper left",
        bbox_to_anchor=(0.66, box.y0 - 0.04),
        **common,
    )
    for legend in (first, second):
        legend.get_title().set_color(INK_SOFT)
        for text in legend.get_texts():
            text.set_color(INK_SOFT)
    fig.savefig(out / "qwen_size.pdf")
    fig.savefig(out / "qwen_size.png", dpi=220)


def ruler_figure(s: pd.DataFrame, out: Path) -> None:
    pmi = s[(s.measure == "mknn") & s.b.str.startswith("pmi_w")].copy()
    pmi["w"] = pmi.b.str.removeprefix("pmi_w")
    llm = pmi[(pmi.a_kind == "llm") & (pmi.variant == "title") & (pmi.reading == "mean")]
    rec = pmi[pmi.a_kind == "rec"].assign(
        family=lambda d: d.a.str.replace(r"_s\d+$", "", regex=True)
    )

    fig = Figure(figsize=(7.4, 3.0))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.16, wspace=0.28)
    left, right = fig.subplots(1, 2)
    x = np.arange(len(WINDOWS))

    def draw(ax, y, color, label, lw=1.4):
        (line,) = ax.plot(x, y, color=color, lw=lw, marker="o", ms=3.5, mec="white", mew=0.6)
        peak = int(np.nanargmax(y))
        ax.plot(x[peak], y[peak], "o", color=color, ms=7, mec="white", mew=0.8, zorder=5)
        return line, label

    handles = []
    for (name, size), color in zip(
        sorted(SIZES.items(), key=lambda kv: kv[1]), SIZE_RAMP, strict=True
    ):
        y = llm[llm.llm == name].set_index("w")["calibrated"].reindex(WINDOWS).to_numpy()
        handles.append(draw(left, y, color, f"{size:g}".replace(".", ",")))
    left.set_ylim(0, 0.14)
    left.set_title("Qwen2.5: название и год", loc="left", fontsize=9, color=INK)
    left.legend(
        [h for h, _ in handles],
        [t for _, t in handles],
        title="млрд параметров",
        title_fontsize=7.5,
        fontsize=7.5,
        frameon=False,
        loc="upper left",
        ncol=5,
        columnspacing=0.9,
        handlelength=1.4,
        handletextpad=0.4,
    )

    handles = []
    for family, color in MODEL_COLORS.items():
        y = rec[rec.family == family].groupby("w")["calibrated"].mean().reindex(WINDOWS).to_numpy()
        handles.append(draw(right, y, color, MODEL_NAMES[family]))
    right.set_ylim(0, 0.45)
    right.set_title("Рекомендательные модели, $d = 64$", loc="left", fontsize=9, color=INK)
    right.legend(
        [h for h, _ in handles],
        [t for _, t in handles],
        fontsize=8,
        frameon=False,
        loc="lower right",
        handlelength=1.8,
    )
    for ax in (left, right):
        style(ax)
        ax.set_xticks(x, WINDOW_LABELS)
        ax.set_xlim(-0.4, len(x) - 0.6)
        ax.yaxis.set_major_formatter(comma(2))
        ax.set_xlabel("Окно PMI $w$, позиций", color=INK)
        legend = ax.get_legend()
        if legend.get_title():
            legend.get_title().set_color(INK_SOFT)
        for text in legend.get_texts():
            text.set_color(INK_SOFT)
    left.set_ylabel("Сходство с PMI, mutual $k$-NN", color=INK)
    fig.savefig(out / "qwen_ruler.pdf")
    fig.savefig(out / "qwen_ruler.png", dpi=220)


def main() -> None:
    s = pd.read_csv(Path(sys.argv[1]) / "similarity.csv", keep_default_na=False)
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rc = {
        "font.family": _font("CMU Serif"),
        "font.size": 9.5,
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
    }
    with matplotlib.rc_context(rc):
        size_figure(s, out)
        ruler_figure(s, out)


if __name__ == "__main__":
    main()
