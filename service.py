"""Production HTTP service. The API and client share an origin."""
import json
import math
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DB = Path(os.environ.get("APP_DB", ROOT / "application.sqlite3"))
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


def connect():
    return sqlite3.connect(DB, timeout=10)


@app.get("/")
def home():
    return FileResponse(ROOT / "client/index.html")


@app.get("/app.js")
def script():
    return FileResponse(ROOT / "client/app.js")


from recommender import catalog, tokens, TOKENIZER_VERSION


SCHEMA_VERSION = 2


def validate(items):
    titles, ids = set(), set()
    for row in items:
        title, key, *_ = row
        if (len(row) != 5 or not isinstance(title, str) or not title.strip()
                or title.strip().casefold() in titles or type(key) is not int
                or not 0 < key <= 2**53 - 1 or key in ids):
            raise ValueError("Invalid or duplicate film ID or title")
        titles.add(title.strip().casefold())
        ids.add(key)
    if not ids:
        raise ValueError("Empty film catalog")


def populate():
    # Source rows are the repository's original public TMDB metadata.
    items = catalog()
    validate(items)
    with closing(connect()) as db, db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS films (id INTEGER PRIMARY KEY, title TEXT, name TEXT)")
        db.execute("CREATE INDEX IF NOT EXISTS by_title ON films(name)")
        db.execute("CREATE TABLE IF NOT EXISTS tags (mode TEXT, tag TEXT, film INTEGER, PRIMARY KEY(mode,tag,film))")
        db.execute("CREATE INDEX IF NOT EXISTS by_film ON tags(mode, film)")
        db.execute("CREATE TABLE IF NOT EXISTS counts (mode TEXT, film INTEGER, n INTEGER, PRIMARY KEY(mode,film))")
        db.execute("CREATE TABLE IF NOT EXISTS version (digest TEXT)")
        import hashlib
        digest = hashlib.sha256(json.dumps([SCHEMA_VERSION, TOKENIZER_VERSION, items]).encode()).hexdigest()
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM version WHERE digest=?", (digest,)).fetchone():
            return
        for table in ("version", "films", "tags", "counts"):
            db.execute("DELETE FROM " + table)
        for row in items:
            idx = row[1]
            db.execute("INSERT INTO films VALUES (?, ?, ?)", (idx, row[0], row[0].casefold()))
            for mode in ("all", "genres", "director"):
                words = tokens(row, mode)
                db.executemany("INSERT INTO tags VALUES (?,?,?)", [(mode, tag, idx) for tag in words])
                db.execute("INSERT INTO counts VALUES (?,?,?)", (mode, idx, len(words)))
        db.execute("INSERT INTO version VALUES (?)", (digest,))


populate()


@app.get("/style.css")
def css():
    return FileResponse(ROOT / "demo/style.css")


@app.get("/api/health")
def health():
    with closing(connect()) as db:
        size = db.execute("SELECT count(*) FROM films").fetchone()[0]
        if not size or not db.execute("SELECT 1 FROM tags LIMIT 1").fetchone():
            raise HTTPException(503, "Catalog unavailable")
    return {"status":"ok", "films":size}


@app.get("/api/films")
def search(q: str = Query(default="", max_length=120), page: int = Query(0, ge=0, le=100000)):
    with closing(connect()) as db:
        return [dict(id=i, title=t) for i, t in db.execute(
            "SELECT id,title FROM films WHERE instr(name,?) ORDER BY name,id LIMIT 100 OFFSET ?",
            (q.strip().casefold(),page * 100))]


@app.get("/api/films/{film}/matches")
def matches(film: int, mode: str = Query(default="all", pattern="^(all|genres|director)$")):
    with closing(connect()) as db:
        size = db.execute("SELECT n FROM counts WHERE mode=? AND film=?", (mode, film)).fetchone()
        if not size:
            raise HTTPException(404, "Unknown title")
        if not size[0]:
            return []
        query = """
            SELECT f.title, COUNT(*) AS overlap, c.n
            FROM tags a JOIN tags b ON a.mode=b.mode AND a.tag=b.tag AND b.film!=a.film
            JOIN films f ON f.id=b.film JOIN counts c ON c.mode=b.mode AND c.film=b.film
            WHERE a.mode=? AND a.film=? AND c.n>0 GROUP BY f.id
            ORDER BY 1.0 * COUNT(*) * COUNT(*) / c.n DESC, f.name, f.id LIMIT 5
        """
        return [dict(title=t, score=n/math.sqrt(size[0]*k)) for t,n,k in db.execute(query,(mode,film))]
