"""Calibrate independently scaled Google Trends batches before max-normalizing."""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from build_trends_visibility import TRENDS_ALIASES, fold_name, iter_city_series


ALIASES = {
    **{fold_name(value): fold_name(key) for key, value in TRENDS_ALIASES.items()},
    "nyc": "new york",
    "new york city": "new york",
    "peking": "beijing",
}


def city_key(name: str) -> str:
    key = fold_name(name)
    return ALIASES.get(key, key)


@dataclass(frozen=True)
class Series:
    name: str
    mean: float
    median: float
    count: int
    first: str
    last: str


def read_batch(path: Path) -> dict[str, Series | None]:
    batch: dict[str, Series | None] = {}
    for name, values, times in iter_city_series(path, wide_only=True):
        key = city_key(name)
        if key in batch:
            raise ValueError(f"Duplicate city alias for {name} in {path}")
        batch[key] = (
            Series(name, mean(values), median(values), len(values), times[0], times[-1])
            if values else None
        )
    return batch


def read_roster(path: Path) -> dict[str, tuple[str, str]]:
    roster = {}
    ids = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("city_name") or row.get("City") or row.get("city") or "").strip()
            cid = (row.get("city_id") or name.replace(" ", "_")).strip()
            key = city_key(name)
            if not key or not cid or key in roster or cid in ids:
                raise ValueError(f"Missing or duplicate city in {path}: {name!r} ({cid!r})")
            roster[key] = (cid, name)
            ids.add(cid)
    if not roster:
        raise ValueError(f"No cities in {path}")
    return roster


def calibrate(batches: dict[str, dict[str, Series | None]], anchor: str, baseline: str):
    """Return calibrated city records, batch factors, and the actual baseline."""
    anchor_key = city_key(anchor)
    preferred_bridge = "new york" if anchor_key == "beijing" else "beijing"
    direct = sorted(name for name, batch in batches.items() if anchor_key in batch)
    if not direct:
        raise ValueError(f"No batch contains anchor {anchor!r}")
    baseline = direct[0] if baseline == "first" else baseline
    if baseline not in direct:
        raise ValueError(f"Baseline {baseline!r} does not contain anchor {anchor!r}")
    base = batches[baseline][anchor_key]
    if base is None or base.mean <= 0:
        raise ValueError(f"Non-positive or missing anchor mean in {baseline}")

    cities: dict[str, dict] = {}
    factors = []

    def ingest(name: str, bridge: str, reference: float, *, fill_only: bool) -> None:
        batch = batches[name]
        series = batch[bridge]
        if series is None or series.mean <= 0:
            raise ValueError(f"Non-positive or missing {bridge!r} mean in {name}")
        factor = reference / series.mean
        factors.append({
            "batch_filename": name, "bridge_city": series.name,
            "bridge_mean": series.mean, "k_b": factor, "is_baseline": name == baseline,
        })
        for key, item in batch.items():
            if item is None:
                continue
            previous = cities.get(key)
            if key == anchor_key and name != baseline:
                continue
            if previous and (fill_only or previous["n_points"] >= item.count):
                continue
            cities[key] = {
                "city_name": item.name, "batch_filename": name, "bridge_city": series.name,
                "n_points": item.count, "t_first": item.first, "t_last": item.last,
                "k_b": factor, "visibility_raw": item.mean * factor,
                "visibility_raw_uncalibrated": item.mean,
                "visibility_median_calibrated": item.median * factor,
            }

    for name in direct:
        ingest(name, anchor_key, base.mean, fill_only=False)

    pending = sorted(set(batches) - set(direct))
    while pending:
        unlinked = []
        for name in pending:
            candidates = [
                key for key, series in batches[name].items()
                if key in cities and series is not None and series.mean > 0
                and cities[key]["visibility_raw"] > 0
            ]
            if not candidates:
                unlinked.append(name)
                continue
            bridge = min(candidates, key=lambda key: (key != preferred_bridge, key))
            ingest(name, bridge, cities[bridge]["visibility_raw"], fill_only=True)
        if len(unlinked) == len(pending):
            raise ValueError(f"No positive overlap with the anchor scale for batches: {unlinked}")
        pending = unlinked
    return cities, factors, baseline


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Wide Time/Date × city CSVs")
    parser.add_argument("--cities", type=Path, required=True)
    parser.add_argument("--anchor", default="Beijing")
    parser.add_argument("--baseline", default="first", help="'first' anchored batch or exact CSV filename")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    try:
        roster = read_roster(args.cities)
        batches = {path.name: read_batch(path) for path in sorted(args.data_dir.glob("*.csv"))}
        cities, factors, baseline = calibrate(batches, args.anchor, args.baseline)
        missing = [name for key, (_, name) in roster.items() if key not in cities]
        if missing:
            raise ValueError(f"No calibrated Trends series for roster cities: {missing}")
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")

    vmax = max(record["visibility_raw"] for record in cities.values())
    rows = []
    for key, (cid, name) in sorted(roster.items(), key=lambda item: item[1][0]):
        rows.append({
            **cities[key], "city_id": cid, "city_name": name,
            "visibility_method": "trends_anchored_mean",
            "visibility_normalized": cities[key]["visibility_raw"] / vmax,
        })
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "city_visibility.csv", rows)
    write_csv(args.out_dir / "batch_bridge_factors.csv", factors)
    (args.out_dir / "run_meta.json").write_text(json.dumps({
        "anchor": args.anchor, "baseline_filename": baseline, "baseline_arg": args.baseline,
        "data_dir": str(args.data_dir.resolve()), "cities": str(args.cities.resolve()),
        "max_calibrated_mean": vmax, "normalization": "all calibrated cities, including anchor",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
