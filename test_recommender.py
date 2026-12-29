import unittest

from recommender import recommend, catalog


class TestRecommendations(unittest.TestCase):
    def test_matches(self):
        title = "Inception (2010)"
        self.assertGreater(len(catalog()), 100)
        results = recommend(title)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(name != title and 0 < score <= 1 for name, score in results))
        self.assertEqual(results, sorted(results, key=lambda pair: -pair[1]))
        self.assertEqual(recommend(title, 2), results[:2])

    def test_unknown(self):
        self.assertEqual(recommend("unknown"), [])
