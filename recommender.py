"""Content recommendations from the same metadata as the browser demo."""
import json
import re
from functools import lru_cache
from math import sqrt
from pathlib import Path


@lru_cache(maxsize=1)
def catalog():
    path = Path(__file__).resolve().parent / "demo" / "data.js"
    source = path.read_text(encoding="utf-8").strip()
    return json.loads(source.removeprefix("const data = ").removesuffix(";"))


@lru_cache(maxsize=1)
def features():
    def tokens(text):
        return re.findall(r"[a-z0-9_]+", text.lower())

    result = {}
    for title, _, genres, director, keywords in catalog():
        tags = set(tokens(genres))
        tags.update("#" + word for word in tokens(keywords))
        if director:
            tags.add("@" + director)
        result[title] = tags
    return result


def recommend(movie_title, top_n=5):
    source = features().get(movie_title)
    if not source or top_n <= 0:
        return []
    matches = []
    for title, other in features().items():
        if movie_title == title:
            continue
        common = len(source & other)
        if common:
            matches.append((title, common / sqrt(len(source) * len(other))))
    return sorted(matches, key=lambda match: -match[1])[:top_n]
