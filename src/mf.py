"""Matrix factorization recommender, trained with stochastic gradient descent.

Every user and every movie gets a short list of hidden numbers ("factors").
A predicted rating is:

    overall average + user bias + movie bias + (user factors . movie factors)
"""
import numpy as np


class MatrixFactorization:
    def __init__(self, n_factors=20, lr=0.01, reg=0.05, n_epochs=20, seed=42):
        self.n_factors = n_factors   # how many hidden "taste" numbers per user/movie
        self.lr = lr                 # learning rate: how big each correction step is
        self.reg = reg               # regularization: keeps the numbers small to avoid overfitting
        self.n_epochs = n_epochs     # how many passes over all the training ratings
        self.seed = seed

    def fit(self, train, test=None, verbose=True):
        """Learn biases and factors from a DataFrame with userId, movieId, rating."""
        rng = np.random.default_rng(self.seed)

        # NumPy arrays use positions 0, 1, 2... so map every real ID to a position
        self.user_index = {u: k for k, u in enumerate(train["userId"].unique())}
        self.movie_index = {m: k for k, m in enumerate(train["movieId"].unique())}
        n_users, n_movies = len(self.user_index), len(self.movie_index)

        # Starting values: biases at 0, factors as small random numbers
        self.mu = train["rating"].mean()
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_movies)
        self.P = rng.normal(0, 0.1, (n_users, self.n_factors))   # one row per user
        self.Q = rng.normal(0, 0.1, (n_movies, self.n_factors))  # one row per movie

        users = train["userId"].map(self.user_index).to_numpy()
        movies = train["movieId"].map(self.movie_index).to_numpy()
        ratings = train["rating"].to_numpy()
        self.movie_counts = np.bincount(movies, minlength=n_movies)   # ratings per movie
        lr, reg = self.lr, self.reg

        self.history = []
        for epoch in range(1, self.n_epochs + 1):
            # visit the ratings in a new random order each pass
            for k in rng.permutation(len(ratings)):
                u, i, r = users[k], movies[k], ratings[k]

                # 1. predict, 2. measure the error
                pred = self.mu + self.bu[u] + self.bi[i] + self.P[u] @ self.Q[i]
                err = r - pred

                # 3. nudge every number a little in the direction that shrinks the error
                self.bu[u] += lr * (err - reg * self.bu[u])
                self.bi[i] += lr * (err - reg * self.bi[i])
                p_u = self.P[u].copy()
                self.P[u] += lr * (err * self.Q[i] - reg * p_u)
                self.Q[i] += lr * (err * p_u - reg * self.Q[i])

            train_rmse = self.rmse(train)
            test_rmse = self.rmse(test) if test is not None else float("nan")
            self.history.append((epoch, train_rmse, test_rmse))
            if verbose:
                print(f"Epoch {epoch:2d}: train RMSE {train_rmse:.4f}   test RMSE {test_rmse:.4f}")
        return self

    def predict(self, user_ids, movie_ids):
        """Predicted ratings for pairs of (userId, movieId). Works with unseen IDs too."""
        u = np.array([self.user_index.get(x, -1) for x in user_ids])
        i = np.array([self.movie_index.get(x, -1) for x in movie_ids])
        known_u, known_i = u >= 0, i >= 0

        pred = np.full(len(u), self.mu)                 # unknown user/movie: fall back to the average
        pred[known_u] += self.bu[u[known_u]]
        pred[known_i] += self.bi[i[known_i]]
        both = known_u & known_i
        pred[both] += np.sum(self.P[u[both]] * self.Q[i[both]], axis=1)
        return np.clip(pred, 0.5, 5.0)                  # keep inside the real rating range

    def rmse(self, df):
        """Root mean squared error: the typical size of a prediction mistake, in stars."""
        pred = self.predict(df["userId"].to_numpy(), df["movieId"].to_numpy())
        return np.sqrt(np.mean((df["rating"].to_numpy() - pred) ** 2))

    def recommend(self, user_id, n=10, seen=(), min_ratings=10):
        """Top-n (movieId, predicted rating) pairs the user hasn't seen.

        min_ratings skips movies with very few training ratings: the model knows
        too little about them, so their predictions are unreliable.
        """
        u = self.user_index[user_id]
        scores = self.mu + self.bu[u] + self.bi + self.Q @ self.P[u]   # every movie at once
         
        all_movies = np.array(list(self.movie_index))
        seen = set(seen)
        picks = []
        for j in np.argsort(-scores):                                   # best first
            if all_movies[j] in seen or self.movie_counts[j] < min_ratings:
                continue
            picks.append((all_movies[j], min(scores[j], 5.0)))   # rank by the real score, show max 5
            if len(picks) == n:
                break
        return picks
    def similar_movies(self, movie_id, n=10, min_ratings=20):
        """Movies whose learned factors point in the most similar direction (cosine similarity)."""
        target = self.Q[self.movie_index[movie_id]]
        norms = np.linalg.norm(self.Q, axis=1) * np.linalg.norm(target)
        similarity = (self.Q @ target) / np.maximum(norms, 1e-9)   # 1 = same direction, -1 = opposite
        all_movies = np.array(list(self.movie_index))
        picks = []
        for j in np.argsort(-similarity):
            if all_movies[j] == movie_id or self.movie_counts[j] < min_ratings:
                continue
            picks.append((all_movies[j], similarity[j]))
            if len(picks) == n:
                break
        return picks
    def recommend_for_new_user(self, my_ratings, n=10, min_ratings=10, strength=1.0):
        """Recommendations for someone who isn't in the training data ("fold-in").

        my_ratings: {movieId: rating}. The movie factors stay fixed; we only solve
        for this one person's bias and taste factors, using ridge regression.
        """
        known = [(self.movie_index[m], r) for m, r in my_ratings.items() if m in self.movie_index]
        if not known:
            return []
        idx = np.array([i for i, _ in known])
        r = np.array([rating for _, rating in known])

        # Each rated movie gives one equation:  rating - mu - movie_bias = user_bias + p . q_movie
        A = np.hstack([np.ones((len(idx), 1)), self.Q[idx]])     # [1, movie factors]
        y = r - self.mu - self.bi[idx]
        # Ridge regression: the best user bias and factors, kept small by `strength`
        x = np.linalg.solve(A.T @ A + strength * np.eye(A.shape[1]), A.T @ y)
        user_bias, p = x[0], x[1:]

        scores = self.mu + user_bias + self.bi + self.Q @ p
        all_movies = np.array(list(self.movie_index))
        rated = set(my_ratings)
        picks = []
        for j in np.argsort(-scores):
            if all_movies[j] in rated or self.movie_counts[j] < min_ratings:
                continue
            picks.append((all_movies[j], min(scores[j], 5.0)))
            if len(picks) == n:
                break
        return picks