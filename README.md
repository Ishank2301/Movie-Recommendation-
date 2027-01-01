# Movie recommender

**[Live Demo](https://ishank-film-matches.vercel.app/)** · [Database health](https://ishank-film-matches.vercel.app/api/health)

The production client calls FastAPI on its own HTTPS origin. It reads the indexed film catalog from an immutable SQLite database. The hosted release stores no submissions or predictions. Refresh the database by rebuilding the release when the source changes. No environment credentials are needed.

Install `requirements-api.txt`, run `python prepare_release.py ../server-release` with a new destination, then run `python -m uvicorn main:app` from that directory to preview. Deploy only that directory to the existing Vercel project. The database, client and API ship together.

## Next-stage engineering plan

[Engineering roadmap](ROADMAP.md) · Planned work and release criteria

1. **Hardening.** Compare the SQL and Python rankings for all 500 titles, including tied scores and empty matches.
2. **Infrastructure and CI/CD.** Separate indexing from serving and test the container and immutable Vercel release together.
3. **Observability and benchmarks.** Benchmark every title and report ranking agreement, empty lists and latency per mode.
4. **Feature expansion.** Explain each match and let users compare genre, director and combined rankings.

## Self-hosted service

Search and similarity queries run on a SQLite index of the repository’s TMDB metadata. The first boot creates the index. Later boots refresh it when the catalog changes. No API key is required for matching. The server never loads JavaScript into an execution engine.

Use Python 3.12. Run `python -m pip install -r requirements-api.txt`, then `python -m uvicorn service:app --no-access-log`. Visit [the client](http://127.0.0.1:8000/) and [database health](http://127.0.0.1:8000/api/health). The client uses same-origin API routes. It has no offline fallback.

For hosting, build `Dockerfile.service` and mount a writable persistent volume at `/data` owned by UID 10001. Set `APP_DB` to the database path and `PORT` to the listening port. Use HTTPS, enforce a request body limit and rate limits at the proxy, disable request body logging, and keep separate storage per environment. No credentials belong in client files.

## Legacy browser version and training notes

The previous Pages address redirects to the hosted API client. The following instructions describe the local version.

**Local offline edition**

Search 500 films and find up to five matches by cosine similarity over genre, director and keyword sets. Both apps read the same public TMDB metadata from `demo/data.js`. They require no pickle files.

Run the browser demo from the repository root with `python -m http.server 8080 --directory demo` and open [localhost:8080](http://localhost:8080). It uses HTML, CSS and JavaScript without a build step, server credentials or uploads.

For the Python 3.11 and Streamlit app, start in a clean virtual environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

No environment variables are required. Set `TMDB_API_KEY` on the Streamlit server to show optional posters. Keep it out of Git and the public demo. Run `python -m unittest test_recommender` for ranking tests. Install `python -m pip install -r requirements-api.txt httpx` and run `python test_service.py` separately for HTTP smoke checks.

This compact edition uses 500 films selected by vote count from the [larger catalog](https://github.com/Ishank2301/Movie-Recommendation-System).

This product uses the TMDB API but is not endorsed or certified by TMDB.

## Container and delivery

Run `python prepare_release.py ../release` for immutable hosting. The bundled SQLite catalog records its schema and source digest. To use the writable index, run `docker compose up -d --build --wait writable` on port 8001. The named volume persists across restarts and is refreshed when the source or tokenizer changes.

Run `docker compose up --build --wait api` then `python check_release.py http://127.0.0.1:8000`. Set `APP_PORT` to change the loopback port. The API runs as UID 10001 with a read-only filesystem. `docker compose down` keeps named volumes.

The Verified delivery workflow runs checks on pull requests and the default branch. Only the allowlisted release is archived. To enable the gated deployment job, configure repository variables `VERCEL_PROJECT_ID` and `VERCEL_ORG_ID` and the production environment secret `VERCEL_TOKEN`. Leave them unset for CLI releases. Never put provider credentials in the image or build artifact.

Use the workflow's downloaded release directory for CLI deployment. Run `vercel deploy` there, verify the preview and deploy the same files with `vercel deploy --prod` to use production settings. For rollback, select the previous verified production deployment in Vercel and restore the entire release. Do not mix assets across versions.
