"""Baseline recommender: the best-rated popular movies.

It recommends the same list to everyone (minus what they've already seen).
Later models must beat this to be worth the extra complexity.
"""
import pandas as pd


def movie_stats(ratings, movies, min_votes=20):
    """One row per movie: number of ratings, average rating and weighted score.

    The weighted score pulls movies with few ratings towards the overall average,
    so a single 5-star rating can't put an unknown movie at the top.
    """
    stats = ratings.groupby("movieId")["rating"].agg(count="count", mean="mean")
    C = ratings["rating"].mean()     # average rating across ALL movies
    m = min_votes                    # how many ratings before we trust a movie's own average
    v = stats["count"]
    R = stats["mean"]
    stats["score"] = (v / (v + m)) * R + (m / (v + m)) * C
    return stats.join(movies.set_index("movieId")[["title", "genres"]])


def recommend_popular(stats, n=10, seen=(), genre=None):
    """Top-n movies by weighted score, skipping movies in `seen`.

    genre: optional, e.g. "Sci-Fi" to only recommend that genre.
    """
    candidates = stats[~stats.index.isin(seen)]
    if genre is not None:
        candidates = candidates[candidates["genres"].str.contains(genre, regex=False)]
    return candidates.sort_values("score", ascending=False).head(n)