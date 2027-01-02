# Movie Recommender · Compact catalog engineering roadmap

[Setup and current behavior](README.md) · [Live application](https://ishank-film-matches.vercel.app/) · [Health](https://ishank-film-matches.vercel.app/api/health)

The 500-title edition reads `demo/data.js`. The local Python matcher computes cosine similarity over tag sets. FastAPI uses SQLite for three ranking modes, and Vercel serves a prebuilt read-only copy. This catalog is small enough to test every film on each release.

The following work is planned. Complete each phase’s acceptance checks before promoting the next release.

## Phase 1 · Immediate hardening and technical debt

- [x] Use `recommender.py` as the reference for combined similarity. Share tag normalization with `service.py`. Fix the tie policy explicitly so a changed input order cannot silently change which equal-score film appears fifth.
- [x] Test missing director tags and stored zero counts. Return an empty list for an existing film with no matching tags and 404 for an unknown ID. Explain the difference in `client/app.js`.
- [x] Validate titles and IDs before import. Include tokenizer and schema versions in the refresh key, which currently depends on the source rows alone.

**Acceptance** Run every source title through combined mode. Compare scored neighbors with the reference to a tolerance of 0.000001, resolve ties consistently and reject self-matches or duplicate results.

**Phase 1 verification** — Aligned film matching, tie handling, empty results and catalog refresh checks. 4 tests, release build and live API checks.

## Phase 2 · Production infrastructure and CI/CD

- [x] Replace string slicing of `service.py` in `prepare_release.py` with a shared app factory and separate writable and immutable connection settings. Keep the integrity check before packaging.
- [x] Convert `Dockerfile.service` into a multi-stage build with a dependency builder and a runtime running as UID 10001. Add `docker-compose.yml` to exercise both the writable `/data` volume and a read-only packaged catalog.
- [x] Add GitHub Actions for Ruff, `python -m unittest test_recommender`, `python test_service.py` with HTTPX installed, and a clean release build. Exercise all three modes on Vercel preview before promotion.

**Acceptance** From an empty volume the service builds 500 entries. Restarting with the same catalog preserves the ranking. The packaged version runs without writes. Roll back the API and database as a pair.

**Phase 2 verification**

Actions compared rankings in the immutable image and writable service before and after a restart. The protected preview and production passed health, search and all three recommendation modes. Rehearse restoring the API and catalog together.

The release used the Vercel CLI. The optional Actions deployment job still needs repository settings and a production token.

## Phase 3 · Observability and benchmarking

- [ ] Record structured JSON events with release ID, ranking mode, response size, result count, query time and status. Keep raw search strings out of logs. Separate optional Streamlit poster failures from ranking failures.
- [ ] Run all 1,500 film and mode combinations in a benchmark job. Report median and p95 latency, empty-list rate and coverage of distinct recommended titles. Compare cold startup with warm requests.

**Acceptance** Store the benchmark summary as a CI artifact. Flag a new empty list or a greater than 20% p95 slowdown on the same runner and catalog for explicit review.

## Phase 4 · Advanced feature expansion

- [ ] Return the shared genres, director or keywords behind each score. Render a short explanation beside each result and separate contributions by tag type.
- [ ] Add a comparison view for all three modes. Let viewers temporarily hide a suggestion without storing viewing history or affecting the reference ranking.

**Acceptance** On a reviewed set of single-director, sparse-tag and cross-genre examples, every explanation cites shared metadata. Switching back to combined mode restores the tested order.
