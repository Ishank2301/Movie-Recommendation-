"""Writable deployment. The source catalog is not needed by the frozen image."""
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from movie_api import create_app

ROOT = Path(__file__).resolve().parent
DB = Path(os.environ.get("APP_DB", ROOT / "application.sqlite3"))


def connect():
    return sqlite3.connect(DB, timeout=10)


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
        db.execute("CREATE TABLE IF NOT EXISTS source_revision(schema INTEGER, sha256 TEXT)")
        import hashlib
        digest = hashlib.sha256(json.dumps([SCHEMA_VERSION, TOKENIZER_VERSION, items]).encode()).hexdigest()
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM version WHERE digest=? AND EXISTS (SELECT 1 FROM source_revision)", (digest,)).fetchone():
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
        db.execute("DELETE FROM source_revision")
        db.execute("INSERT INTO source_revision VALUES (?,?)",
                   (SCHEMA_VERSION, hashlib.sha256((ROOT / "demo/data.js").read_bytes()).hexdigest()))



populate()
app = create_app(connect, ROOT / "demo/style.css")
matches = app.state.matches
