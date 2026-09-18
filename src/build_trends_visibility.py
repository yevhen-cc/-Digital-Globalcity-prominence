# -*- coding: utf-8 -*-
"""Optional Google Trends Visibility'_c (online network effect).

Writes the same city_visibility.csv columns used by run_three_models.py:
visibility_raw, visibility_normalized. Mean of each city series, then max-norm.

Trends CSVs are not in this repository. Point --src at your own series folder.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from paths import REPO_ROOT as ROOT



def name_to_id(name: str) -> str:
    return (name or "").strip().replace(" ", "_")


def read_series(path: Path) -> tuple[str, list[float], list[str]]:
    text = path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(line for line in text.splitlines() if line.strip()))
    if not rows:
        raise ValueError(f"empty {path}")
    header = rows[0]
    city = (header[1] if len(header) > 1 else path.stem).strip()
    times: list[str] = []
    vals: list[float] = []
    for rec in rows[1:]:
        if len(rec) < 2:
            continue
        times.append(rec[0].strip())
        try:
            vals.append(float(rec[1]))
        except ValueError:
            continue
    return city, vals, times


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
    with args.cities.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            roster[row["city_name"].strip().lower()] = row["city_id"]

    by_city: dict[str, dict] = {}
    for path in sorted(args.src.glob("*.csv")):
        city, vals, times = read_series(path)
        if not vals:
            continue
        key = city.lower()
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
        prev = by_city.get(key)
        if prev is None or rec["n_points"] > prev["n_points"]:
            by_city[key] = rec

    rows = []
    missing = []
    for name_l, cid in roster.items():
        rec = by_city.get(name_l)
        if rec is None:
            missing.append(name_l)
            continue
        rows.append(
            {
                "city_id": cid,
                "city_name": rec["city_name"],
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
