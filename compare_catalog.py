import sqlite3
from contextlib import closing


def content(name):
    with closing(sqlite3.connect("file:../" + name + "/catalog.db?mode=ro", uri=True)) as db:
        return [sorted(db.execute("SELECT * FROM " + table)) for table in
                ("films", "tags", "counts", "version", "source_revision")]


assert content("release") == content("second-release")
