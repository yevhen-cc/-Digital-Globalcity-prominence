# -*- coding: utf-8 -*-
"""Drop non-city shell pages so TopicScore is comparable across cities.

Primary signals are page TITLE and URL. Google SERP redirects hide the real host,
so body text is used for Commons / paywall / forecast boilerplate.
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse

from extract_units import iter_pages_dir, page_id_of

_TITLE_RE = re.compile(r"TITLE:\s*(.+?)(?:\s+TEXT:|\s*$)", re.I | re.S)

_FLIGHT_TITLE = re.compile(
    r"\b(cheap\s+flights?|flights?\s+from|flights?\s+to|book\s+flights?|"
    r"airline\s+tickets?|skyscanner|kayak)\b",
    re.I,
)
_HOTEL_TITLE = re.compile(
    r"\b(best|cheap|top|luxury)?\s*hotels?\s+(in|near|at|deals)\b|"
    r"\bhotel\s+deals\b|\bbook\s+(a\s+)?hotels?\b|"
    r"\bhotels?\s+starting\b",
    re.I,
)
_JOB_TITLE = re.compile(
    r"\b(job\s+vacancies|we(?:'re| are) hiring|recruitment|careers at)\b",
    re.I,
)
_WEATHER_TITLE = re.compile(
    r"\b(weather\s+forecast|7-day\s+forecast|accuweather|hourly\s+weather)\b",
    re.I,
)

_URL_MARKERS = (
    ("play.google.com", "appstore"),
    ("apps.apple.com", "appstore"),
    ("commons.wikimedia", "commons"),
    ("booking.com", "hotel"),
    ("hotels.com", "hotel"),
    ("agoda.com", "hotel"),
    ("expedia.", "hotel"),
    ("kayak.com", "flights"),
    ("skyscanner.", "flights"),
    ("tripadvisor.com/hotel", "hotel"),
    ("linkedin.com/jobs", "jobs"),
    ("indeed.com", "jobs"),
    ("glassdoor.com", "jobs"),
    ("weather.com", "weather"),
    ("accuweather.com", "weather"),
)


def page_title(text: str) -> str:
    blob = re.sub(r"\s+", " ", text or "").strip()
    m = _TITLE_RE.search(blob)
    if m:
        return m.group(1).strip()[:240]
    return blob[:160]


def shell_reason(url: str, text: str = "") -> str | None:
    """Return a drop reason, or None to keep the page."""
    url_l = (url or "").lower()
    text_l = (text or "")[:2500].lower()
    title = page_title(text or "")
    title_l = title.lower()

    for marker, reason in _URL_MARKERS:
        if marker in url_l:
            return reason
    host = urlparse(url_l).netloc
    if host.startswith("play.google."):
        return "appstore"

    if "wikimedia commons" in text_l or "free media repository" in text_l:
        return "commons"
    if "please refresh the page" in text_l:
        return "paywall"
    if _FLIGHT_TITLE.search(title_l):
        return "flights"
    if _HOTEL_TITLE.search(title_l):
        return "hotel"
    if _JOB_TITLE.search(title_l):
        return "jobs"
    if _WEATHER_TITLE.search(title_l):
        return "weather"
    return None


def load_page_types(pages_dir: Path) -> dict[str, str | None]:
    """Classify each original page once using the extraction join key."""
    types: dict[str, str | None] = {}
    for page in iter_pages_dir(pages_dir):
        url = str(page.get("url") or "")
        pid = page_id_of(str(page.get("city_id") or ""), int(page.get("rank") or 0), url)
        reason = shell_reason(url, page.get("text") or "")
        if pid in types and types[pid] != reason:
            raise SystemExit(f"Conflicting page classifications for {pid} in {pages_dir}")
        types[pid] = reason
    return types


def matched_page_type(types: dict[str, str | None], page_id: str) -> str | None:
    if page_id not in types:
        raise SystemExit(f"Page {page_id!r} not found in --pages-dir; use the extraction corpus.")
    return types[page_id]
