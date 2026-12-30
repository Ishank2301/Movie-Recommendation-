"""Database-backed HTTP smoke check. Install httpx and run python test_service.py."""
import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        os.environ["APP_DB"] = str(Path(directory) / "test.sqlite3")
        import service
        with TestClient(service.app) as client:
            assert client.get("/").status_code == 200
            assert client.get("/api/health").json()["status"] == "ok"
            found = client.get("/api/films", params={"q": "Inception"}).json()
            film = found[0]["id"]
            rows = client.get(f"/api/films/{film}/matches").json()
            assert len(rows) == 5
            assert all(0 < m["score"] <= 1 for m in rows)
            assert all(m["title"] != found[0]["title"] for m in rows)
            assert client.get("/api/films/-1/matches").status_code == 404
