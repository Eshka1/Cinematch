"""Cinematch: rate a few films, get personal recommendations.

Run from the project folder:
    streamlit run app/app.py
"""
import html
import re
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                       # so we can import src/
from src.data import DATA_DIR, load_data
from src.download_data import download
from src.mf import MatrixFactorization
from src.popular import movie_stats, recommend_popular

AUTHOR = "Eshka"                                    # change to your name

st.set_page_config(page_title="Cinematch", page_icon="🎟️", layout="wide")
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text()}</style>",
            unsafe_allow_html=True)


# ---------- load data and train once, then reuse ----------
@st.cache_data
def get_data():
    if not (DATA_DIR / "ratings.csv").exists():
        download()                                  # first run on a new machine
    return load_data()


@st.cache_resource
def get_model(ratings):
    # the best settings from step 5, trained on ALL ratings
    return MatrixFactorization(n_factors=50, reg=0.05, n_epochs=20).fit(ratings, verbose=False)


with st.spinner("Training the model on the MovieLens ratings. This takes about a minute the first time."):
    ratings, movies = get_data()
    model = get_model(ratings)
    stats = movie_stats(ratings, movies, min_votes=20)

movie_info = movies.set_index("movieId")


# ---------- helpers ----------
def nice_title(raw):
    """'Matrix, The (1999)' -> ('The Matrix', '1999')."""
    year = ""
    match = re.match(r"^(.*)\s\((\d{4})\)\s*$", raw)
    if match:
        raw, year = match.group(1), match.group(2)
    # MovieLens puts articles at the end: "Matrix, The" -> "The Matrix"
    article = re.match(r"^(.*?), (The|A|An)( \(.*\))?$", raw)
    if article:
        raw = f"{article.group(2)} {article.group(1)}{article.group(3) or ''}"
    return raw, year


def tickets(picks, label, fmt="{:.1f}"):
    """Show [(movieId, score), ...] as a grid of cinema ticket stubs."""
    cards = []
    for rank, (movie_id, score) in enumerate(picks, start=1):
        title, year = nice_title(movie_info.loc[movie_id, "title"])
        genre_text = movie_info.loc[movie_id, "genres"].replace("|", ", ")
        meta = f"{year}, {genre_text}" if year else genre_text
        cards.append(f"""
        <div class="ticket">
          <div class="ticket-main">
            <div class="ticket-no">No. {rank:02d}</div>
            <div class="ticket-title">{html.escape(title)}</div>
            <div class="ticket-meta">{html.escape(meta)}</div>
          </div>
          <div class="ticket-stub">
            <span class="ticket-score">{fmt.format(score)}</span>
            <span class="ticket-label">{label}</span>
          </div>
        </div>""")
    st.markdown(f'<div class="tickets">{"".join(cards)}</div>', unsafe_allow_html=True)


# well-known films are easier to rate: most-rated first
well_known = stats[stats["count"] >= 20].sort_values("count", ascending=False)
choices = {}
for movie_id, raw in zip(well_known.index, well_known["title"]):
    title, year = nice_title(raw)
    choices[f"{title} ({year})" if year else title] = movie_id


# ---------- page ----------
st.markdown('<div class="wordmark">Cinematch</div>', unsafe_allow_html=True)
st.markdown(
    f'<p class="tagline">Rate a few films you have seen and Cinematch finds what to watch next, '
    f'using what {ratings["userId"].nunique():,} other film fans rated.</p>',
    unsafe_allow_html=True,
)

tab_rate, tab_similar, tab_top = st.tabs(["Get recommendations", "Find similar films", "Top rated"])

def start_over():
    """Clear the picks, ratings and results (runs before the page reloads)."""
    for key in [k for k in st.session_state if k.startswith("rating::")] + ["picked", "recs", "my_ratings"]:
        st.session_state.pop(key, None)


with tab_rate:
    picked = st.multiselect(
        "Films you've seen",
        options=list(choices),
        placeholder="Search by title, e.g. Toy Story",
        key="picked",
    )

    with st.form("ratings"):
        if picked:
            st.markdown('<p class="section-note">Give each one a rating. Low ratings help too: '
                        'they tell Cinematch what to avoid.</p>', unsafe_allow_html=True)
            cols = st.columns(2)
            for k, title in enumerate(picked):
                with cols[k % 2]:
                    st.slider(title, 0.5, 5.0, 3.5, 0.5, key=f"rating::{title}")
        else:
            st.markdown('<p class="section-note">Search for at least 3 films above, '
                        'then rate them here.</p>', unsafe_allow_html=True)

        still_needed = 3 - len(picked)
        label = ("Submit my ratings" if still_needed <= 0
                 else f"Pick {still_needed} more film{'s' if still_needed > 1 else ''}")
        submitted = st.form_submit_button(label, type="primary", disabled=still_needed > 0)

    if submitted:
        my_ratings = {title: st.session_state[f"rating::{title}"] for title in picked}
        st.session_state["my_ratings"] = my_ratings
        st.session_state["recs"] = model.recommend_for_new_user(
            {choices[title]: r for title, r in my_ratings.items()}, n=12)
        st.toast(f"Ratings submitted for {len(my_ratings)} films")

    if "recs" in st.session_state:
        rated = st.session_state["my_ratings"]
        rated_list = "".join(f"<li>{html.escape(t)} <span>{r:g}</span></li>" for t, r in rated.items())
        st.markdown(
            f'<div class="submitted"><p>Ratings submitted for {len(rated)} films.</p>'
            f'<ul>{rated_list}</ul></div>',
            unsafe_allow_html=True,
        )
        st.subheader("Your next watch")
        tickets(st.session_state["recs"], "predicted")
        st.button("Start over", on_click=start_over)
    else:
        st.subheader("Highest rated while you decide")
        tickets(list(recommend_popular(stats, n=6)["score"].items()), "score")

with tab_similar:
    title = st.selectbox("Pick a film you liked", options=list(choices), index=None,
                         placeholder="Search by title")
    if title:
        st.subheader(f"Fans of {title} also liked")
        similar = model.similar_movies(choices[title], n=12)
        tickets([(m, s * 100) for m, s in similar], "match", fmt="{:.0f}%")

with tab_top:
    all_genres = sorted(set("|".join(movies["genres"]).split("|")) - {"(no genres listed)"})
    genre = st.selectbox("Genre", ["All genres"] + all_genres)
    top = recommend_popular(stats, n=12, genre=None if genre == "All genres" else genre)
    tickets(list(top["score"].items()), "score")

st.markdown(
    f'<div class="footer">Built by {AUTHOR} with NumPy, pandas and Streamlit. '
    f'Ratings data from MovieLens, GroupLens Research, University of Minnesota.</div>',
    unsafe_allow_html=True,
)