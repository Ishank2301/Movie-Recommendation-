"""HTTP routes shared by the source-backed and immutable applications."""
import math
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent


def create_app(connect, stylesheet):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/")
    def home():
        return FileResponse(ROOT / "client/index.html")


    @app.get("/app.js")
    def script():
        return FileResponse(ROOT / "client/app.js")


    @app.get("/style.css")
    def css():
        return FileResponse(stylesheet)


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

    app.state.matches = matches
    return app
