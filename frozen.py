"""Read-only packaged app. No catalog imports or startup writes."""
import sqlite3
from pathlib import Path
from movie_api import create_app

root = Path(__file__).resolve().parent


def connect():
    return sqlite3.connect((root / "catalog.db").as_uri() + "?immutable=1&mode=ro", uri=True)


app = create_app(connect, root / "client/style.css")
