# Cinematch

A movie recommender built from scratch with matrix factorization. Rate a few films you've seen, and Cinematch predicts what you'll enjoy next, based on 100,836 ratings from 610 MovieLens users.

**Live app: https://cinematch-eshka.streamlit.app**

<!-- Add a screenshot of the app here:
![Cinematch app](images/app.png)
-->

---

## What it does

The web app has three parts:

- **Get recommendations:** pick at least 3 films, rate them, and submit. Cinematch works out your taste on the spot and shows 12 films it predicts you'll rate highly.
- **Find similar films:** pick a film and see the ones its fans also liked.
- **Top rated:** the best-loved films overall, filterable by genre, for when you just want a safe pick.

## Results

All models were trained on 80% of the ratings and tested on the other 20%, which they never saw. RMSE is the typical prediction error, in stars (lower is better).

| Model | What it uses | Test RMSE |
|---|---|---|
| Overall average | Always guesses the average rating | 1.0489 |
| Popularity | Each movie's weighted average rating | 0.9827 |
| Biases only | Average + how generous the user is + how good the movie is | 0.8768 |
| Matrix factorization | Biases + 20 learned taste factors | 0.8716 |
| **Matrix factorization, tuned** | **Biases + 50 taste factors, regularization 0.05** | **0.8674** |

![Model comparison](images/model_comparison.png)

The tuned model's predictions are about 17% closer to the real ratings than guessing the average.

## How it works

### 1. The data
[MovieLens latest-small](https://grouplens.org/datasets/movielens/latest/): 100,836 ratings (0.5 to 5 stars) of 9,742 movies by 610 users. Most ratings are 3 to 4 stars, and a handful of movies receive most of the ratings, while many have only one.

![Rating distribution](images/rating_distribution.png)

### 2. The ratings matrix
Arranged as a grid of users × movies, the ratings fill only **1.7%** of the cells. The other 98.3% are unknown, and predicting them is the whole job of a recommender.

![Matrix sparsity](images/matrix_sparsity.png)

### 3. A popularity baseline
Sorting by average rating puts obscure films with a single 5-star rating at the top. A weighted score fixes this by blending each movie's average with the overall average, trusting the movie's own average more as it collects ratings:

```
score = (v / (v + m)) × R + (m / (v + m)) × C
```

where `R` is the movie's average, `v` its number of ratings, `C` the overall average and `m = 20`. This baseline also handles brand-new users before they've rated anything.

### 4. Matrix factorization
Each user and each movie gets a short list of hidden "taste" numbers (factors) that the model learns from the ratings. A predicted rating is:

```
prediction = overall average + user bias + movie bias + (user factors · movie factors)
```

The factors start random and are improved with **stochastic gradient descent**: for each known rating, predict it, measure the error, and nudge the numbers to shrink it. Regularization keeps the numbers small so the model learns general taste instead of memorizing the training ratings.

![Learning curve](images/learning_curve.png)

The model is written from scratch in NumPy (`src/mf.py`); no recommender library is used.

### 5. Recommendations for new users
App visitors aren't in the training data. Instead of retraining, the app keeps every movie's learned factors fixed and solves for the visitor's own bias and taste factors with ridge regression (known as *fold-in*). This takes milliseconds, so recommendations update as soon as the ratings are submitted.

### 6. Similar movies
Two movies are similar when their learned factors point in the same direction (cosine similarity). The model was never shown genres, yet the films closest to *Toy Story* include *Finding Nemo*, *Toy Story 2* and *Wallace & Gromit*.

## What I learned

- **Biases do a lot of the work.** Going from popularity to biases-only gave the biggest single improvement (0.983 → 0.877). Taste factors add a smaller gain on top, but they are what make recommendations personal: with biases alone, every user gets the same ranking.
- **Small data gives noisy similarities.** Most similar-movie results make sense, but a few are odd pairings, because with only 610 users some movies share fans by coincidence.
- **Clipping before ranking loses information.** Generous raters get many predictions above 5 stars. Sorting on the raw score and clipping only for display keeps the true order.

## Limitations

- Settings were tuned on the test set. A stricter setup would tune on a separate validation set.
- Ratings submitted in the app are used for that visit only and are not saved.
- The free hosting sleeps when unused, so the first visit after a quiet spell retrains the model (about a minute).

## Run it locally

```bash
git clone https://github.com/Eshka1/Cinematch.git
cd Cinematch

python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows
# source .venv/bin/activate         # macOS / Linux

pip install -r requirements.txt
python src/download_data.py          # downloads MovieLens into data/
streamlit run app/app.py
```

If the download fails on your network, download `ml-latest-small.zip` from the [MovieLens page](https://grouplens.org/datasets/movielens/latest/) and extract it so that `data/ml-latest-small/ratings.csv` exists.

The notebooks in `notebooks/` walk through each step: exploring the data, building the matrix, the popularity baseline, matrix factorization, and evaluation.

## Project structure

```
Cinematch/
├── app/
│   ├── app.py              # Streamlit web app
│   └── style.css           # cinema-ticket design
├── src/
│   ├── download_data.py    # fetches MovieLens
│   ├── data.py             # loading data, building the ratings matrix
│   ├── popular.py          # weighted-score popularity baseline
│   └── mf.py               # matrix factorization, fold-in, similar movies
├── notebooks/
│   ├── 01_explore.ipynb
│   ├── 02_matrix.ipynb
│   ├── 03_popular.ipynb
│   ├── 04_matrix_factorization.ipynb
│   └── 05_evaluation.ipynb
├── images/                 # charts used in this README
├── .streamlit/config.toml  # app theme
└── requirements.txt
```

## Built with

Python, NumPy, pandas, Matplotlib, seaborn, Jupyter and Streamlit.

## Credits

Data: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems 5, 4. The dataset is not included in this repository; it is downloaded from [GroupLens](https://grouplens.org/datasets/movielens/).

## License

MIT