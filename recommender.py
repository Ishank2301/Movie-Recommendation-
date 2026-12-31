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


TOKENIZER_VERSION = 2


def tokens(row, mode="all"):
    _, _, genres, director, keywords = row
    words = set(re.findall(r"[a-z0-9_]+", (genres or "").lower())) if mode != "director" else set()
    if mode != "genres" and director and director.strip():
        words.add("@" + director.strip().casefold())
    if mode == "all":
        words.update("#" + k for k in re.findall(r"[a-z0-9_]+", (keywords or "").lower()))
    return words


@lru_cache(maxsize=1)
def features():
    return {row[0]: tokens(row) for row in catalog()}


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
    return sorted(matches, key=lambda match: (-match[1], match[0].casefold(), match[0]))[:top_n]
