# -*- coding: utf-8 -*-
"""Drop slogan-like impression units before unit clustering.

Keeps phrases that look like descriptive modifier + urban object.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from paths import PIPE_DIR as PIPE

DEFAULT_IN = PIPE / "output" / "latest" / "units.jsonl"

EMPTY_HEAD = {
    "beautiful", "stunning", "spectacular", "picturesque", "scenic", "iconic",
    "famous", "popular", "unique", "vibrant", "lively", "bustling", "charming",
    "elegant", "diverse", "cultural", "urban", "modern", "traditional",
    "historic", "historical", "international", "global", "dynamic", "great",
    "best", "major", "main", "new", "old", "local", "authentic", "wonderful",
    "amazing", "excellent", "perfect", "true", "real", "nice",
}
EMPTY_TAIL = {
    "city", "cities", "capital", "capitals", "place", "places", "destination",
    "destinations", "blend", "atmosphere", "experience",
    "experiences", "life", "scene", "scenes", "culture",
    "world", "thing", "things", "charm", "allure",
    "vibe", "vibes", "spirit", "character", "setting", "settings",
    "option", "options", "selection", "background", "consept", "concept",
    "tourist", "tourists",
}
URBAN_OBJECT = {
    "street", "streets", "road", "roads", "alley", "lane", "square", "plaza",
    "market", "markets", "bazaar", "souk", "mall", "shop", "shops",
    "palace", "palaces", "castle", "mosque", "mosques", "temple", "temples",
    "church", "cathedral", "synagogue", "shrine",
    "museum", "museums", "gallery", "galleries", "theatre", "theater", "opera",
    "bridge", "bridges", "canal", "canals", "harbour", "harbor", "port",
    "waterfront", "promenade", "beach", "beaches", "river", "lake",
    "park", "parks", "garden", "gardens", "boulevard",
    "station", "stations", "tram", "trams", "metro", "subway", "ferry",
    "tower", "towers", "skyscraper", "skyscrapers", "skyline",
    "district", "quarter", "neighborhood", "neighbourhood",
    "food", "cuisine", "restaurant", "restaurants", "cafe", "cafes",
    "library", "university", "campus", "stadium", "arena",
    "apartment", "apartments", "building", "buildings",
    "festival", "festivals", "baths", "sauna", "saunas",
    "architecture", "landmark", "landmarks",
    "heritage", "planning", "development",
    "transport", "transportation", "airport", "transit", "railway",
    "center", "centre", "site", "sites",
    "view", "views", "hub", "hubs", "area", "areas",
    "art", "landscape", "relic", "relics", "monument", "monuments",
    "infrastructure", "tourism", "town", "wall", "train", "bus",
    "lane", "rail", "house", "terminal", "deck", "opera",
}
GOV_TOKENS = {
    "bureau", "committee", "commission", "government", "consultative",
    "corporation",
}
# "beautiful city" stays empty; these are real urban objects (cf. old town).
CITY_OBJECT_HEADS = {"old", "ancient", "historic", "historical", "inner", "walled"}
WEATHER_HEADS = {"rainy", "sunny", "humid", "tropical", "temperate"}
WEATHER_TAILS = {"season", "day", "days", "weather"}


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def is_boilerplate(text: str, city_parts: set[str]) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return True
    w = tokens(t)
    if len(w) < 2 or len(w) > 4:
        return True
    if any(p in w for p in city_parts if len(p) >= 4):
        return True
    city_object = w[-1] in {"city", "cities"} and w[0] in CITY_OBJECT_HEADS
    if not city_object and (w[-1] in EMPTY_TAIL or (w[0] in EMPTY_HEAD and w[-1] not in URBAN_OBJECT)):
        return True
    if any(j in w for j in GOV_TOKENS):
        return True
    if "municipal" in w and w[-1] not in URBAN_OBJECT:
        return True
    if w[0] in WEATHER_HEADS and w[-1] in WEATHER_TAILS:
        return True
    if w[-1] in {"room", "rooms", "insurance", "class", "year", "when", "where", "limited"}:
        return True
    junk = ("which", "called", "ensure", "united", "arab", "stock", "pictures")
    if any(j in w for j in junk):
        return True
    if w[0] == w[-1]:
        return True
    if t == "ancient times":
        return True
    return False


def load_city_parts(rows: list[dict]) -> set[str]:
    parts: set[str] = set()
    for r in rows:
        for raw in (r.get("city_id"), r.get("city_name")):
            if not raw:
                continue
            parts.update(tokens(str(raw).replace("_", " ")))
    parts -= {
        "new", "san", "los", "la", "de", "the", "el",
        "city", "town", "cape", "port", "saint", "santa", "fort", "mount",
        "st", "las", "del", "da", "do",
    }
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=Path, default=DEFAULT_IN)
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Filtered JSONL. Default: units_filtered_modobj.jsonl next to --units.",
    )
    args = ap.parse_args()
    args.out = args.out or (args.units.parent / "units_filtered_modobj.jsonl")

    rows = []
    with args.units.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    city_parts = load_city_parts(rows)
    kept, dropped = [], Counter()
    for r in rows:
        u = r.get("unit_text") or ""
        if is_boilerplate(u, city_parts):
            dropped["boilerplate"] += 1
            continue
        kept.append(r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_u = len({(r.get("unit_text") or "").lower() for r in kept})
    print(
        f"in={len(rows)} kept={len(kept)} unique_kept={n_u} "
        f"dropped={dropped['boilerplate']} -> {args.out}"
    )


if __name__ == "__main__":
    main()
