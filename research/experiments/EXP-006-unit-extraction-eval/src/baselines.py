"""Comparison extractors on a single sentence (no new models)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "impression_units" / "src"))

from filter_units_modobj import URBAN_OBJECT
from match_units import tokenize

STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "this",
    "that", "these", "those", "it", "its", "you", "your", "we", "our", "they",
    "their", "not", "but", "if", "than", "then", "so", "also", "can", "will",
    "has", "have", "had", "one", "two", "all", "more", "most", "other",
}


def _unique(phrases: list[str]) -> list[str]:
    out, seen = [], set()
    for p in phrases:
        k = " ".join(tokenize(p))
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(p)
    return out


def urban_object_spans(sentence: str) -> list[str]:
    """2–4 token spans whose last token is a city object (construct-aligned)."""
    toks = tokenize(sentence)
    found: list[str] = []
    for n in (2, 3, 4):
        for i in range(len(toks) - n + 1):
            span = toks[i : i + n]
            if span[-1] in URBAN_OBJECT and span[0] not in STOP:
                found.append(" ".join(span))
    return _unique(found)


def stopword_ngrams(sentence: str, top_k: int = 5) -> list[str]:
    """Generic keyword lower bound: first unique 2–3 grams not headed/tailed by stopwords."""
    toks = tokenize(sentence)
    found: list[str] = []
    for n in (2, 3):
        for i in range(len(toks) - n + 1):
            span = toks[i : i + n]
            if span[0] in STOP or span[-1] in STOP:
                continue
            found.append(" ".join(span))
    return _unique(found)[:top_k]
