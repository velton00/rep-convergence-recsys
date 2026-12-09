"""Film descriptions for the language model run.

A film is described by its title with the year, its MovieLens genres, a plot overview
from The Movies Dataset (Banik, 2017, Kaggle; linked to MovieLens through links.csv) and
the average rating and number of ratings in the training split. ``VARIANTS`` combine
these parts into the texts the language models read.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from repconv.movielens import SeqData, read_movies, read_ratings, readable_title

VARIANTS = {
    "title": "{title}",
    "title_genres": "{title}. Genres: {genres}.",
    "title_rating": "{title}. {rating}",
    "title_plot": "{title}. {plot}",
    "title_plot_rating": "{title}. {plot} {rating}",
}
NO_PLOT = {"", "no overview found.", "no movie overview available.", "no overview"}


def clean_plot(text, max_words: int = 120) -> str:
    """One line of at most ``max_words`` words; empty for placeholders and missing values."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    if text.lower() in NO_PLOT:
        return ""
    words = text.split(" ")
    if len(words) > max_words:
        text = " ".join(words[:max_words]).rstrip(",;:") + "..."
    return text


def load_plots(folder: str | Path, movie_ids: np.ndarray, max_words: int = 120) -> pd.DataFrame:
    """Plot overview of every MovieLens id: matched through TMDB id first, IMDB id second.

    ``folder`` holds links.csv and movies_metadata.csv of The Movies Dataset. Returns
    columns movie, plot, plot_title, plot_year (empty strings and NaN where not found).
    """
    folder = Path(folder)
    links = pd.read_csv(folder / "links.csv")
    meta = pd.read_csv(folder / "movies_metadata.csv", low_memory=False)
    meta["tmdb"] = pd.to_numeric(meta["id"], errors="coerce")
    meta["imdb"] = pd.to_numeric(
        meta["imdb_id"].astype(str).str.removeprefix("tt"), errors="coerce"
    )
    meta["plot"] = meta["overview"].map(lambda t: clean_plot(t, max_words))
    meta["plot_year"] = pd.to_datetime(meta["release_date"], errors="coerce").dt.year
    meta = meta[meta["plot"] != ""]
    by_tmdb = meta.dropna(subset=["tmdb"]).drop_duplicates("tmdb").set_index("tmdb")
    by_imdb = meta.dropna(subset=["imdb"]).drop_duplicates("imdb").set_index("imdb")
    links = links.drop_duplicates("movieId").set_index("movieId")

    rows = []
    for m in movie_ids:
        found = None
        if m in links.index:
            tmdb, imdb = links.at[m, "tmdbId"], links.at[m, "imdbId"]
            if pd.notna(tmdb) and tmdb in by_tmdb.index:
                found = by_tmdb.loc[tmdb]
            elif pd.notna(imdb) and imdb in by_imdb.index:
                found = by_imdb.loc[imdb]
        rows.append(
            {
                "movie": int(m),
                "plot": "" if found is None else found["plot"],
                "plot_title": "" if found is None else str(found["title"]),
                "plot_year": np.nan if found is None else found["plot_year"],
            }
        )
    return pd.DataFrame(rows)


def rating_stats(folder: str | Path, data: SeqData, min_item_count: int = 5) -> pd.DataFrame:
    """Average rating and number of ratings of every item in the training split.

    Repeats the split of ``load_ml1m``: items with fewer than ``min_item_count`` ratings
    are dropped and the last two ratings of every user are held out.
    """
    ratings = read_ratings(Path(folder))
    counts = ratings["movie"].value_counts()
    ratings = ratings[ratings["movie"].map(counts) >= min_item_count]
    ratings = ratings.sort_values(["user", "ts"], kind="stable")
    position = ratings.groupby("user").cumcount(ascending=False)  # 0 for the last rating
    size = ratings.groupby("user")["movie"].transform("size")
    train = ratings[(position >= 2) & (size >= 3)]
    stats = train.groupby("movie")["rating"].agg(["mean", "size"])
    stats = stats.reindex(data.movie_ids)
    overall = float(train["rating"].mean())
    return pd.DataFrame(
        {
            "movie": data.movie_ids,
            "rating_mean": stats["mean"].fillna(overall).to_numpy(),
            "rating_count": stats["size"].fillna(0).astype(int).to_numpy(),
        }
    )


def rating_text(mean: float, count: int) -> str:
    return f"Average rating {mean:.1f} out of 5 from {count:,} ratings."


def film_table(
    data: SeqData,
    folder: str | Path,
    plots: pd.DataFrame | None = None,
    min_item_count: int = 5,
) -> pd.DataFrame:
    """One row per item (in item order) with every part of the description;
    ``min_item_count`` must be the one ``data`` was loaded with."""
    folder = Path(folder)
    movies = read_movies(folder).set_index("movie")
    table = pd.DataFrame(
        {
            "item": np.arange(1, data.n_items + 1),
            "movie": data.movie_ids,
            "title": [readable_title(movies.at[m, "title"]) for m in data.movie_ids],
            "genres": [", ".join(movies.at[m, "genres"].split("|")) for m in data.movie_ids],
        }
    )
    table = table.merge(rating_stats(folder, data, min_item_count), on="movie", how="left")
    if plots is None:
        plots = pd.DataFrame({"movie": data.movie_ids, "plot": "", "plot_title": ""})
    table = table.merge(plots, on="movie", how="left")
    table["plot"] = table["plot"].fillna("")
    table["has_plot"] = table["plot"].str.len() > 0
    return table


def variant_texts(table: pd.DataFrame, variant: str) -> list[str]:
    """Texts of one variant, one per row of ``table``."""
    template = VARIANTS[variant]
    return [
        template.format(
            title=row.title,
            genres=row.genres,
            plot=row.plot,
            rating=rating_text(row.rating_mean, row.rating_count),
        )
        for row in table.itertuples()
    ]


def title_year(title: str) -> float:
    """Year in the trailing parentheses of a MovieLens title, NaN if there is none."""
    m = re.search(r"\((\d{4})\)\s*$", title)
    return float(m.group(1)) if m else float("nan")
