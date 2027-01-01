"""Build the index with the writable service and ship the immutable app."""
from contextlib import closing
from pathlib import Path
import json
import os
import shutil
import sqlite3
import subprocess
import sys

src = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=False, parents=True)
(out / "client").mkdir()
for name in ("index.html", "app.js"):
    shutil.copyfile(src / "client" / name, out / "client" / name)
for name, target in [("requirements-api.txt","requirements.txt"),("frozen.py","main.py"),
                     ("movie_api.py","movie_api.py"),("demo/style.css","client/style.css")]:
    shutil.copyfile(src / name, out / target)
db = out / "catalog.db"
subprocess.run([sys.executable, "-c", "import service"], cwd=src,
               env=dict(os.environ, APP_DB=str(db)), check=True)
with closing(sqlite3.connect(db)) as conn:
    conn.execute("PRAGMA journal_mode=DELETE")
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert conn.execute("SELECT count(*) FROM source_revision").fetchone() == (1,)
(out / ".python-version").write_text("3.12")
(out / "vercel.json").write_text(json.dumps({"framework":"fastapi","functions":{"main.py":{"includeFiles":"{catalog.db,client/**}"}}}))
