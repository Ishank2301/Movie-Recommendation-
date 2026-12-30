import os, sys, shutil, sqlite3, tempfile, subprocess, json
from pathlib import Path

src = Path(__file__).resolve().parent
out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=False, parents=True)
shutil.copytree(src/'client',out/'client')
shutil.copyfile(src/'requirements-api.txt',out/'requirements.txt')
db = out/'catalog.db'
code = (src/'service.py').read_text(encoding='utf8')
code = code.replace('return sqlite3.connect(DB, timeout=10)', 'return sqlite3.connect("file:" + str(ROOT / "catalog.db") + "?immutable=1&mode=ro", uri=True)')
# Build the indexed database before shipping. Serverless instances only read it.
subprocess.run([sys.executable, "-c", "import service"], cwd=src,
               env=dict(os.environ, APP_DB=str(db)), check=True)
conn = sqlite3.connect(db)
conn.execute("PRAGMA journal_mode=DELETE")
assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
conn.close()
shutil.copyfile(src/'demo/style.css',out/'client/style.css')
code = code[:code.index("from recommender import catalog")] + code[code.index('@app.get("/style.css")'):]
code = code.replace('ROOT / "demo/style.css"', 'ROOT / "client/style.css"')
(out/"main.py").write_text(code, encoding="utf8")
(out/".python-version").write_text("3.12")
(out/"vercel.json").write_text(json.dumps({"framework":"fastapi","functions":{"main.py":{"includeFiles":"{catalog.db,client/**}"}}}))
