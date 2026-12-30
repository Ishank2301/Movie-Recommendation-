# Movie recommender

**[Live application](https://ishank-film-matches.vercel.app/)** · [Database health](https://ishank-film-matches.vercel.app/api/health)

The production client calls FastAPI on its own HTTPS origin. It reads the indexed film catalog from an immutable SQLite database. The hosted release stores no submissions or predictions. Refresh the database by rebuilding the release when the source changes. No environment credentials are needed.

Install `requirements-api.txt`, run `python prepare_release.py ../server-release` with a new destination, then run `python -m uvicorn main:app` from that directory to preview. Deploy only that directory to the existing Vercel project. The database, client and API ship together.

## Self-hosted service

Search and similarity queries run on a SQLite index of the repository’s TMDB metadata. The first boot creates the index. Later boots refresh it when the catalog changes. No API key is required for matching. The server never loads JavaScript into an execution engine.

Use Python 3.12. Run `python -m pip install -r requirements-api.txt`, then `python -m uvicorn service:app --no-access-log`. Visit [the client](http://127.0.0.1:8000/) and [database health](http://127.0.0.1:8000/api/health). The client uses same-origin API routes. It has no offline fallback.

For hosting, build `Dockerfile.service` and mount a writable persistent volume at `/data` owned by UID 10001. Set `APP_DB` to the database path and `PORT` to the listening port. Use HTTPS, enforce a request body limit and rate limits at the proxy, disable request body logging, and keep separate storage per environment. No credentials belong in client files.

## Legacy browser version and training notes

The previous Pages link below serves the static version. It is separate from the server build.

**[Static version](https://ishank2301.github.io/Movie-Recommendation-/)**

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
