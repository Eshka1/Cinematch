"""Loading MovieLens and building the user x movie ratings matrix."""
from pathlib import Path

import pandas as pd

# data/ml-latest-small sits next to src/
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "ml-latest-small"


def load_data():
    """Read the ratings and movies files. Returns (ratings, movies) DataFrames."""
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    return ratings, movies


def build_matrix(ratings):
    """Turn the list of ratings into a user x movie NumPy matrix.

    Returns (R, user_ids, movie_ids), where
      R[i, j]      = the rating user_ids[i] gave to movie_ids[j]
      R[i, j] == 0 means "not rated" (real ratings are 0.5 to 5.0, never 0)
    """
    table = ratings.pivot(index="userId", columns="movieId", values="rating")
    R = table.fillna(0).to_numpy()
    return R, table.index.to_numpy(), table.columns.to_numpy()