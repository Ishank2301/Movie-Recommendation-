import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from fastapi.testclient import TestClient
from recommender import recommend, catalog, tokens


class Index(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch.dict(os.environ, APP_DB=str(Path(tmp.name)/"movies.db")):
            import service
        self.api = service
        self.api.DB = Path(tmp.name)/"movies.db"
        self.api.populate()
        self.client = TestClient(self.api.app)

    def test_validation(self):
        first = catalog()[0]
        for bad in ([], [first, first], [["", 1, "", "", ""]], [["test", -1, "", "", ""]]):
            with self.assertRaises(ValueError):
                self.api.validate(bad)
        self.assertFalse(tokens(["No director", 5, "genre", None, ""], "director"))
        self.assertEqual(self.client.get("/api/films/-1/matches").status_code, 404)
        with patch.object(self.api, "catalog", return_value=[["Solo", 8, "", "", ""]]):
            self.api.populate()
            for mode in ("all", "director", "genres"):
                self.assertEqual(self.client.get("/api/films/8/matches?mode="+mode).json(), [])

    def test_every_title(self):
        for title, key, *_ in catalog():
            rows = self.api.matches(key, "all")
            expected = recommend(title)
            self.assertEqual([m["title"] for m in rows], [name for name,_ in expected])
            self.assertEqual(len({r["title"] for r in rows}), len(rows))
            self.assertNotIn(title, [m["title"] for m in rows])
            for item, (_, score) in zip(rows, expected):
                self.assertAlmostEqual(item["score"], score, places=6)
