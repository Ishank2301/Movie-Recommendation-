# Movie recommender

**[Live Demo](https://ishank2301.github.io/Movie-Recommendation-/)**

Search 500 films and find the five nearest matches by cosine similarity over genre, director and keyword sets. Both apps read the same public TMDB metadata from `demo/data.js`. They require no pickle files.

Run the browser demo from the repository root with `python -m http.server 8080 --directory demo` and open [localhost:8080](http://localhost:8080). It uses HTML, CSS and JavaScript without a build step, server credentials or uploads. Publish the contents of `demo/` on GitHub Pages.

For the Python 3.11 and Streamlit app, start in a clean virtual environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

No environment variables are required. Set `TMDB_API_KEY` on the Streamlit server to show optional posters. Keep it out of Git and the public demo. Run `python -m unittest` to test the ranking.

This compact edition uses 500 films selected by vote count from the [larger catalog](https://github.com/Ishank2301/Movie-Recommendation-System).

This product uses the TMDB API but is not endorsed or certified by TMDB.
