import os
from recommender import catalog, recommend
from concurrent.futures import ThreadPoolExecutor

import requests
import streamlit as st

#  CONFIG
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")

POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
# API KEY
def get_tmdb_api_key():
    try:
        return st.secrets["TMDB_API_KEY"]
    except (FileNotFoundError, KeyError):
        return os.getenv("TMDB_API_KEY", "")


TMDB_API_KEY = get_tmdb_api_key()


movies = {title: movie_id for title, movie_id, *_ in catalog()}

# FETCH POSTER
@st.cache_data
def fetch_poster(movie_id):
    if not TMDB_API_KEY:
        return None

    try:
        response = requests.get(
            f"https://api.themoviedb.org/3/movie/{movie_id}",
            params={"api_key": TMDB_API_KEY, "language": "en-US"},
            timeout=4,
        )
        response.raise_for_status()
        data = response.json()
    except Exception:
        return None

    poster_path = data.get("poster_path")
    if not poster_path:
        return None

    return f"{POSTER_BASE_URL}{poster_path}"


#  MULTI FETCH
def fetch_posters(movie_ids):
    with ThreadPoolExecutor(max_workers=5) as executor:
        return list(executor.map(fetch_poster, movie_ids))


#  UI
st.title("🎬 Movie Recommendation System")
st.caption("Get similar movie recommendations instantly")

selected_movie = st.selectbox("Choose a movie", list(movies))

show_posters = st.toggle("Show Posters", value=True)

if not TMDB_API_KEY:
    st.warning("⚠️ TMDB API key not set → posters disabled")

if st.button("Recommend"):
    with st.spinner("Fetching recommendations..."):
        names = [name for name, score in recommend(selected_movie)]
        ids = [movies[name] for name in names]

        if show_posters:
            posters = fetch_posters(ids)
        else:
            posters = [None] * len(names)

        cols = st.columns(5)

        for i in range(len(names)):
            with cols[i]:
                st.subheader(names[i])

                if show_posters and posters[i]:
                    st.image(posters[i], use_container_width=True)
                elif show_posters:
                    st.caption("Poster not available")
