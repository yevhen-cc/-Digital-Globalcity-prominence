# -*- coding: utf-8 -*-
"""Optional Google Trends Visibility'_c (online network effect).

Writes the same city_visibility.csv columns used by run_three_models.py:
visibility_raw, visibility_normalized. Mean of each city series, then max-norm.

Trends CSVs are not in this repository. Point --src at your own series folder.
"""
from __future__ import annotations

import argparse
import csv
import math
import unicodedata
from collections import Counter
from pathlib import Path

from paths import REPO_ROOT as ROOT


def fold_name(s: str) -> str:
    raw = unicodedata.normalize("NFKD", s.casefold())
    raw = "".join(c for c in raw if not unicodedata.combining(c))
    return " ".join(raw.replace("_", " ").replace("–", "-").replace("—", "-").split())


def iter_city_series(path: Path, *, wide_only: bool = False):
    """Yield (city, values, times) with one timestamp per numeric observation."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.reader(f) if any(cell.strip() for cell in row)]
    header = [h.strip() for h in rows[0]] if rows else []
    if len(header) < 2 or (wide_only and (len(header) < 3 or header[0].lower() not in {"time", "date"})):
        raise ValueError(f"Invalid Trends CSV header in {path}")
    cities = header[1:] if header[0].lower() in {"time", "date"} else header[1:2]
    if wide_only and (not all(cities) or len({fold_name(c) for c in cities}) != len(cities)):
        raise ValueError(f"Empty or duplicate city columns in {path}")
    for j, city in enumerate(cities, 1):
        times: list[str] = []
        vals: list[float] = []
        for rec in rows[1:]:
            if len(rec) <= j or not rec[0].strip():
                continue
            try:
                val = float(rec[j])
            except ValueError:
                continue
            if math.isfinite(val) and val >= 0:
                times.append(rec[0].strip())
                vals.append(val)
        if city and (vals or wide_only):
            yield city, vals, times


TRENDS_ALIASES = {
    "frankfurt": "frankfurt am main",
    "kuala lumpur": "federal territory of kuala lumpur",
    "mecca": "makkah",
    "osaka-kyoto": "osaka",
    "st petersburg": "saint petersburg",
    "taipei": "taipei city",
    "tel aviv": "tel aviv-yafo",
    "xian": "xi an",
}


def lookup_series(by_city: dict, name: str):
    keys = [name.lower(), fold_name(name)]
    alt = TRENDS_ALIASES.get(fold_name(name))
    if alt:
        keys.extend([alt, fold_name(alt)])
    for key in keys:
        rec = by_city.get(key)
        if rec is not None:
            return rec
    return None


def grain(times: list[str]) -> str:
    if not times:
        return "empty"
    per = Counter(t[:10] for t in times)
    return "hourly" if max(per.values()) >= 4 else "daily"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data" / "google_trends")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--cities",
        type=Path,
        default=ROOT / "impression_units" / "output" / "pipeline" / "runs"
        / "unit_ctx_enlocal_tr_down_v1" / "03_city_topic_scores" / "city_topic_scores.csv",
    )
    args = ap.parse_args()

    roster: dict[str, str] = {}
    roster_names: dict[str, str] = {}
    with args.cities.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row.get("city_name") or row.get("City") or row.get("city") or ""
            name = name.strip()
            cid = (row.get("city_id") or name.replace(" ", "_")).strip()
            if not name:
                continue
            roster[name.lower()] = cid
            roster_names[cid] = name

    by_city: dict[str, dict] = {}
    for path in sorted(args.src.glob("*.csv")):
        for city, vals, times in iter_city_series(path):
            if not vals:
                continue
            rec = {
                "city_name": city,
                "n_points": len(vals),
                "n_unique_dates": len({t[:10] for t in times}),
                "grain": grain(times),
                "t_first": times[0],
                "t_last": times[-1],
                "mean": sum(vals) / len(vals),
                "median": sorted(vals)[len(vals) // 2],
                "min": min(vals),
                "max": max(vals),
                "source_file": path.name,
            }
            for key in {city.lower(), fold_name(city)}:
                prev = by_city.get(key)
                if prev is None or rec["n_points"] > prev["n_points"]:
                    by_city[key] = rec

    rows = []
    missing = []
    seen_cid: set[str] = set()
    for name_l, cid in roster.items():
        rec = lookup_series(by_city, name_l)
        if rec is None:
            missing.append(name_l)
            continue
        if cid in seen_cid:
            continue
        seen_cid.add(cid)
        rows.append(
            {
                "city_id": cid,
                "city_name": roster_names.get(cid, rec["city_name"]),
                "visibility_method": "trends_search_interest_mean",
                "grain": rec["grain"],
                "n_points": rec["n_points"],
                "n_unique_dates": rec["n_unique_dates"],
                "t_first": rec["t_first"],
                "t_last": rec["t_last"],
                "visibility_raw": round(rec["mean"], 6),
                "visibility_median": round(rec["median"], 6),
                "series_min": rec["min"],
                "series_max": rec["max"],
                "source_file": rec["source_file"],
                "visibility_normalized": 0.0,
            }
        )
    if not roster:
        raise SystemExit(f"No cities in {args.cities}")
    if missing:
        raise SystemExit(f"no Trends file for cities: {missing}")
    vmax = max(r["visibility_raw"] for r in rows) or 1.0
    for r in rows:
        r["visibility_normalized"] = round(r["visibility_raw"] / vmax, 6)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda x: x["city_id"]))
    print(f"wrote {args.out} n={len(rows)} max_mean={vmax:.4f}")


if __name__ == "__main__":
    main()
