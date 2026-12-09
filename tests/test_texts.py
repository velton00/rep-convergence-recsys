import numpy as np
import pandas as pd
import pytest

from repconv.movielens import load_ml1m
from repconv.texts import (
    clean_plot,
    film_table,
    load_plots,
    rating_stats,
    title_year,
    variant_texts,
)

RATINGS = [
    # user, movie, rating, time; the last two of every user are held out
    (1, 10, 5, 1),
    (1, 20, 4, 2),
    (1, 30, 3, 3),
    (1, 40, 2, 4),
    (1, 50, 1, 5),  # movie 50 has one rating and is dropped
    (2, 20, 1, 1),
    (2, 10, 3, 2),
    (2, 40, 5, 3),
    (2, 30, 4, 4),
    (3, 30, 2, 1),
    (3, 40, 4, 2),
    (3, 10, 1, 3),
    (3, 20, 5, 4),
]
MOVIES = [
    (10, "Terminator, The (1984)", "Action|Sci-Fi"),
    (20, "Toy Story (1995)", "Animation|Children's|Comedy"),
    (30, "Heat (1995)", "Action|Crime|Thriller"),
    (40, "Aliens (1986)", "Action|Sci-Fi|Thriller"),
    (50, "Jumanji (1995)", "Adventure"),
]
LINKS = "movieId,imdbId,tmdbId\n10,88247,218\n20,114709,862\n30,113277,949\n40,90605,679\n"
META = pd.DataFrame(
    {
        "id": ["218", "99999", "949", "679", "1997-08-20"],
        "imdb_id": ["tt0088247", "tt0114709", "tt0113277", "tt0090605", "0"],
        "title": ["The Terminator", "Toy Story", "Heat", "Aliens", "Broken row"],
        "overview": [
            "A cyborg  is sent\nback in time.",
            "Toys come to life.",
            "No overview found.",
            " ".join(["word"] * 200),
            "x",
        ],
        "release_date": ["1984-10-26", "1995-10-30", "1995-12-15", "1986-07-18", ""],
    }
)


@pytest.fixture
def folders(tmp_path):
    ml = tmp_path / "ml-1m"
    ml.mkdir()
    (ml / "ratings.dat").write_text("\n".join("::".join(map(str, r)) for r in RATINGS))
    (ml / "movies.dat").write_text(
        "\n".join("::".join(map(str, m)) for m in MOVIES), encoding="latin-1"
    )
    tmdb = tmp_path / "tmdb"
    tmdb.mkdir()
    (tmdb / "links.csv").write_text(LINKS)
    META.to_csv(tmdb / "movies_metadata.csv", index=False)
    return tmp_path, ml, tmdb


def test_clean_plot():
    assert clean_plot("  Two\n lines ") == "Two lines"
    assert clean_plot("No overview found.") == ""
    assert clean_plot(float("nan")) == ""
    assert clean_plot("a b c d e", max_words=3) == "a b c..."


def test_plots_by_tmdb_then_imdb(folders):
    _, _, tmdb = folders
    plots = load_plots(tmdb, np.array([10, 20, 30, 40, 50]), max_words=10).set_index("movie")
    assert plots.at[10, "plot"] == "A cyborg is sent back in time."  # TMDB id
    assert plots.at[20, "plot"] == "Toys come to life."  # TMDB id unknown, IMDB id
    assert plots.at[30, "plot"] == ""  # placeholder text
    assert plots.at[40, "plot"] == " ".join(["word"] * 10) + "..."
    assert plots.at[50, "plot"] == ""  # not in links.csv
    assert plots.at[10, "plot_year"] == 1984


def test_rating_stats_use_the_training_split(folders):
    root, ml, _ = folders
    data = load_ml1m(root, min_item_count=2)
    stats = rating_stats(ml, data, min_item_count=2).set_index("movie")
    # training ratings: 10 -> 5, 3; 20 -> 4, 1; 30 -> 2; 40 -> 4
    assert stats.loc[10].tolist() == [4.0, 2]
    assert stats.loc[20].tolist() == [2.5, 2]
    assert stats.loc[30].tolist() == [2.0, 1]
    assert stats.loc[40].tolist() == [4.0, 1]


def test_variant_texts(folders):
    root, ml, tmdb = folders
    data = load_ml1m(root, min_item_count=2)
    table = film_table(data, ml, load_plots(tmdb, data.movie_ids), min_item_count=2)
    assert table["item"].tolist() == [1, 2, 3, 4]
    assert table["has_plot"].tolist() == [True, True, False, True]
    first = {v: variant_texts(table, v)[0] for v in ("title", "title_genres", "title_rating")}
    assert first["title"] == "The Terminator (1984)"
    assert first["title_genres"] == "The Terminator (1984). Genres: Action, Sci-Fi."
    assert first["title_rating"] == (
        "The Terminator (1984). Average rating 4.0 out of 5 from 2 ratings."
    )
    plot = variant_texts(table, "title_plot_rating")[0]
    assert plot == (
        "The Terminator (1984). A cyborg is sent back in time. "
        "Average rating 4.0 out of 5 from 2 ratings."
    )


def test_title_year():
    assert title_year("The Terminator (1984)") == 1984
    assert np.isnan(title_year("Untitled"))
