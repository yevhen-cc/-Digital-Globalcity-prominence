# -*- coding: utf-8 -*-
"""NY-anchored Google Trends Visibility (multi-city batch CSVs) + AdjustedScore.

Simplified bridge:
  k_b = mean(I_NY, baseline) / mean(I_NY, batch_b)
  V_c = mean(I_{c,b} * k_b)   # city c only appears in one batch (except NY)
  Visibility'_c = V_c / max_c(V_c)   # NY included in max denominator

Default baseline = first CSV by sorted filename.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "data" / "在线关注度" / "固定NewYork"
DEFAULT_RUN = (
    ROOT
    / "impression_units"
    / "output"
    / "pipeline"
    / "runs"
    / "unit_ctx_enlocal_tr_down_relabel_v1"
)
DEFAULT_OUT = DEFAULT_RUN / "viz_serp" / "visibility_anchored_ny_v1"
DEFAULT_CITIES = DEFAULT_RUN / "03_city_topic_scores" / "city_topic_scores.csv"
DEFAULT_S_SOURCE = DEFAULT_RUN / "viz_serp" / "three_models_no_exclusion"
NY_ALIASES = {"new york", "new_york", "nyc", "new york city"}


def name_to_id(name: str) -> str:
    return (name or "").strip().replace(" ", "_")


def is_ny(col: str) -> bool:
    return (col or "").strip().lower() in NY_ALIASES


def find_ny_col(header: list[str]) -> str:
    for h in header[1:]:
        if is_ny(h):
            return h
    raise ValueError(f"no New York column in header: {header}")


def read_batch(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig")
    rows = list(csv.reader(line for line in text.splitlines() if line.strip()))
    if len(rows) < 2:
        raise ValueError(f"empty/short {path}")
    header = [h.strip().strip('"') for h in rows[0]]
    ny_col = find_ny_col(header)
    times: list[str] = []
    series: dict[str, list[float]] = {h: [] for h in header[1:]}
    for rec in rows[1:]:
        if len(rec) < 2:
            continue
        times.append(rec[0].strip().strip('"'))
        for i, h in enumerate(header[1:], start=1):
            if i >= len(rec):
                continue
            raw = rec[i].strip().strip('"')
            if raw == "" or raw.lower() == "nan":
                continue
            try:
                series[h].append(float(raw))
            except ValueError:
                continue
    means = {h: (sum(v) / len(v) if v else float("nan")) for h, v in series.items()}
    medians = {
        h: (float(statistics.median(v)) if v else float("nan")) for h, v in series.items()
    }
    return {
        "path": path,
        "filename": path.name,
        "header": header,
        "ny_col": ny_col,
        "times": times,
        "series": series,
        "means": means,
        "medians": medians,
        "n_points": len(times),
        "t_first": times[0] if times else "",
        "t_last": times[-1] if times else "",
        "ny_mean": means[ny_col],
        "ny_median": medians[ny_col],
    }


def load_roster(path: Path) -> dict[str, str]:
    """city_name.lower() -> city_id"""
    roster: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = (row.get("city_name") or "").strip()
            cid = (row.get("city_id") or name_to_id(name)).strip()
            if name:
                roster[name.lower()] = cid
                roster[cid.lower().replace("_", " ")] = cid
    return roster


def resolve_city_id(city_name: str, roster: dict[str, str]) -> str:
    key = city_name.strip().lower()
    if key in roster:
        return roster[key]
    # São Paulo etc.: try ascii-ish fallbacks already in roster via name
    return name_to_id(city_name)


def rank_desc(values: list[float]) -> list[int]:
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    ranks = [0] * len(values)
    for r, i in enumerate(order, start=1):
        ranks[i] = r
    return ranks


def build_visibility(
    batches: list[dict[str, Any]],
    baseline_idx: int,
    roster: dict[str, str],
    include_ny_in_max: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    base = batches[baseline_idx]
    ny1 = float(base["ny_mean"])
    if not math.isfinite(ny1) or ny1 <= 0:
        raise SystemExit(f"baseline NY mean invalid: {ny1} ({base['filename']})")

    bridge_rows: list[dict[str, Any]] = []
    city_acc: dict[str, dict[str, Any]] = {}

    for bi, batch in enumerate(batches):
        ny_b = float(batch["ny_mean"])
        if not math.isfinite(ny_b) or ny_b <= 0:
            raise SystemExit(f"batch NY mean invalid: {ny_b} ({batch['filename']})")
        k_b = ny1 / ny_b
        bridge_rows.append(
            {
                "batch_index": bi,
                "is_baseline": bi == baseline_idx,
                "filename": batch["filename"],
                "k_b": round(k_b, 8),
                "ny_mean_raw": round(ny_b, 6),
                "ny_median_raw": round(float(batch["ny_median"]), 6),
                "ny_mean_calibrated": round(ny_b * k_b, 6),
                "n_points": batch["n_points"],
                "t_first": batch["t_first"],
                "t_last": batch["t_last"],
                "cities": "; ".join(
                    h for h in batch["header"][1:] if not is_ny(h)
                ),
            }
        )
        for city in batch["header"][1:]:
            vals = batch["series"][city]
            if not vals:
                continue
            mean_raw = batch["means"][city]
            med_raw = batch["medians"][city]
            mean_cal = mean_raw * k_b
            med_cal = med_raw * k_b
            cid = resolve_city_id(city, roster)
            rec = {
                "city_id": cid,
                "city_name": city.strip(),
                "is_anchor_ny": is_ny(city),
                "batch_filename": batch["filename"],
                "batch_index": bi,
                "k_b": round(k_b, 8),
                "n_points": len(vals),
                "t_first": batch["t_first"],
                "t_last": batch["t_last"],
                "visibility_raw_uncalibrated": round(mean_raw, 6),
                "visibility_median_uncalibrated": round(med_raw, 6),
                "visibility_raw": round(mean_cal, 6),
                "visibility_median_calibrated": round(med_cal, 6),
                "visibility_normalized": 0.0,
            }
            # NY appears in every batch; keep baseline as canonical V_NY
            if is_ny(city):
                if bi == baseline_idx or cid not in city_acc:
                    city_acc[cid] = rec
                continue
            if cid in city_acc and not city_acc[cid].get("is_anchor_ny"):
                prev = city_acc[cid]
                if prev["n_points"] >= rec["n_points"]:
                    continue
            city_acc[cid] = rec

    rows = list(city_acc.values())
    if include_ny_in_max:
        vmax = max(r["visibility_raw"] for r in rows) or 1.0
    else:
        vmax = max(r["visibility_raw"] for r in rows if not r["is_anchor_ny"]) or 1.0
    for r in rows:
        r["visibility_normalized"] = round(r["visibility_raw"] / vmax, 6)
        r["visibility_method"] = "trends_ny_anchored_mean_kb"
        r["include_ny_in_max"] = include_ny_in_max

    meta = {
        "baseline_filename": base["filename"],
        "baseline_selection": "first_by_sorted_filename",
        "baseline_ny_mean": round(ny1, 6),
        "n_batches": len(batches),
        "n_cities": len(rows),
        "vmax_visibility_raw": round(float(vmax), 6),
        "include_ny_in_max": include_ny_in_max,
        "formula": {
            "k_b": "k_b = mean(I_NY,1) / mean(I_NY,b)",
            "V_c": "V_c = mean(I_c,b) * k_b",
            "Visibility_prime": "Visibility'_c = V_c / max_c(V_c)",
            "ny_in_final": "included",
        },
        "time_window_note": "windows kept as-is per batch (consistent weekly grain); no calendar-day cut",
    }
    rows.sort(key=lambda x: (-x["visibility_raw"], x["city_id"]))
    return rows, bridge_rows, meta


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fields = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_readme(path: Path, meta: dict[str, Any], out_dir: Path, version: str) -> None:
    cmd = (
        f".\\.venv\\Scripts\\python.exe impression_units\\src\\build_trends_visibility_anchored.py "
        f"--data-dir \"data\\在线关注度\\固定NewYork\" "
        f"--baseline first --version {version} "
        f"--out-dir \"{out_dir.as_posix()}\" "
        f"--apply-adjusted"
    )
    text = f"""# Visibility anchored to New York (v={version})

## Method (simplified)

Per batch file \(b\) (multi-city Trends CSV, NY always present):

\\[
k_b = \\frac{{\\bar{{I}}_{{NY,1}}}}{{\\bar{{I}}_{{NY,b}}}}
\\]

\\[
V_c = \\bar{{I}}_{{c,b}} \\cdot k_b
\\]

\\[
\\mathrm{{Visibility}}'_c = \\frac{{V_c}}{{\\max_c V_c}}
\\]

- Baseline batch \(b=1\): **{meta['baseline_filename']}**
- Baseline selection: **{meta['baseline_selection']}** (sorted by filename ascending)
- NY mean on baseline: **{meta['baseline_ny_mean']}**
- **NY is included** in the final Visibility table and in the max denominator
  (50-city analysis includes NY; after calibration \(V_{{NY}}\) has a clear meaning;
  excluding NY would drop a roster city or shrink the denominator artificially).

## Outputs

| File | Content |
|------|---------|
| `city_visibility.csv` | `visibility_raw` (\(V_c\)), `visibility_normalized`, medians, batch, \(k_b\) |
| `batch_bridge_factors.csv` | per-batch filename, \(k_b\), NY means |
| `run_meta.json` | parameters, paths, version, date |
| `three_models/` | AdjustedScore re-applied on no_exclusion \(S\) (if `--apply-adjusted`) |

## Reproduce

```powershell
{cmd}
```

## Notes

- Time windows are used as downloaded (weekly points); no forced calendar-day crop.
- Old per-city Trends / SERP visibility and old `three_models*` directories are **not** overwritten.
"""
    path.write_text(text, encoding="utf-8")


def apply_adjusted_from_existing(
    vis_rows: list[dict[str, Any]],
    s_source: Path,
    out_models: Path,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Reuse S / overall_S from an existing three_models run; recompute Adjusted* with new V'."""
    vis_by_id = {r["city_id"]: r for r in vis_rows}
    models = ["oxford", "kearney", "gcim"]
    written: list[str] = []
    missing_source = []

    for mid in models:
        src = s_source / mid / "city_scores.csv"
        if not src.exists():
            missing_source.append(str(src))
            continue
        with src.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue

        s_cols = [c for c in rows[0].keys() if c.startswith("S_")]
        out_rows: list[dict[str, Any]] = []
        for row in rows:
            cid = row["city_id"]
            v = vis_by_id.get(cid)
            if v is None:
                # try name match
                v = next(
                    (x for x in vis_rows if x["city_name"].lower() == row["city_name"].lower()),
                    None,
                )
            if v is None:
                raise SystemExit(f"no anchored visibility for city {cid} / {row['city_name']}")
            new = dict(row)
            new["visibility_raw"] = v["visibility_raw"]
            new["visibility_normalized"] = v["visibility_normalized"]
            vn = float(v["visibility_normalized"])
            for sc in s_cols:
                d = sc.split("_", 1)[1]
                new[f"AdjustedScore_{d}"] = round(float(row[sc]) * vn, 6)
            overall_s = float(row["overall_S"])
            new["overall_S"] = overall_s
            new["overall_adjusted"] = round(overall_s * vn, 6)
            out_rows.append(new)

        # ranks
        overall_s_vals = [float(r["overall_S"]) for r in out_rows]
        overall_adj_vals = [float(r["overall_adjusted"]) for r in out_rows]
        vis_vals = [float(r["visibility_normalized"]) for r in out_rows]
        for i, rk in enumerate(rank_desc(overall_s_vals)):
            out_rows[i]["pred_rank_S"] = rk
        for i, rk in enumerate(rank_desc(overall_adj_vals)):
            out_rows[i]["pred_rank_adjusted"] = rk
        for i, rk in enumerate(rank_desc(vis_vals)):
            out_rows[i]["pred_rank_visibility"] = rk
        for sc in s_cols:
            d = sc.split("_", 1)[1]
            s_vals = [float(r[sc]) for r in out_rows]
            a_vals = [float(r[f"AdjustedScore_{d}"]) for r in out_rows]
            for i, rk in enumerate(rank_desc(s_vals)):
                out_rows[i][f"pred_rank_S_{d}"] = rk
            for i, rk in enumerate(rank_desc(a_vals)):
                out_rows[i][f"pred_rank_adj_{d}"] = rk

        dest = out_models / mid / "city_scores.csv"
        write_csv(dest, out_rows, fieldnames=list(out_rows[0].keys()))
        # long form
        long_rows = []
        for r in out_rows:
            for sc in s_cols:
                d = sc.split("_", 1)[1]
                long_rows.append(
                    {
                        "model": mid,
                        "city_id": r["city_id"],
                        "city_name": r["city_name"],
                        "dimension_id": d,
                        "S": r[sc],
                        "AdjustedScore": r[f"AdjustedScore_{d}"],
                        "visibility_normalized": r["visibility_normalized"],
                        "overall_S": r["overall_S"],
                        "overall_adjusted": r["overall_adjusted"],
                    }
                )
        write_csv(out_models / mid / "city_scores_long.csv", long_rows)
        written.append(mid)

    src_path = str(s_source).replace("\\", "/").lower()
    include_excl: bool | None = None
    src_summary = Path(s_source) / "run_summary.json"
    if src_summary.is_file():
        try:
            include_excl = bool(json.loads(src_summary.read_text(encoding="utf-8")).get("include_exclusion"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            include_excl = None
    if include_excl is None:
        # path heuristics: …/three_models_no_exclusion or …/viz_main_noexcl_*
        include_excl = not (("no_exclusion" in src_path) or ("noexcl" in src_path))
    no_excl = not include_excl
    summary = {
        "s_source": str(s_source),
        "s_source_label": "three_models_no_exclusion" if no_excl else s_source.name,
        "include_exclusion": include_excl,
        "models_written": written,
        "missing_source": missing_source,
        "adjusted_formula": "AdjustedScore_{c,d} = S_{c,d} * Visibility'_c ; overall_adjusted = overall_S * Visibility'_c",
        "visibility_method": "trends_ny_anchored_mean_kb",
        "ny_in_max": meta.get("include_ny_in_max", True),
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
    }
    out_models.mkdir(parents=True, exist_ok=True)
    (out_models / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="NY-anchored Trends Visibility + AdjustedScore")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument(
        "--baseline",
        type=str,
        default="first",
        help="'first' (default: first by sorted filename) or exact filename",
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--version", type=str, default="visibility_anchored_ny_v1")
    ap.add_argument("--cities", type=Path, default=DEFAULT_CITIES)
    ap.add_argument(
        "--s-source",
        type=Path,
        default=DEFAULT_S_SOURCE,
        help="existing three_models dir providing S / overall_S",
    )
    ap.add_argument(
        "--apply-adjusted",
        action="store_true",
        help="recompute AdjustedScore into out-dir/three_models/",
    )
    ap.add_argument(
        "--exclude-ny-from-max",
        action="store_true",
        help="ablation: exclude NY from max denominator (default: include)",
    )
    args = ap.parse_args()

    data_dir: Path = args.data_dir
    if not data_dir.is_dir():
        raise SystemExit(f"data-dir not found: {data_dir}")

    files = sorted(data_dir.glob("*.csv"), key=lambda p: p.name)
    if not files:
        raise SystemExit(f"no CSV in {data_dir}")

    if args.baseline == "first":
        baseline_idx = 0
    else:
        names = [p.name for p in files]
        if args.baseline not in names:
            raise SystemExit(f"--baseline file not found: {args.baseline}; have {names}")
        baseline_idx = names.index(args.baseline)

    batches = [read_batch(p) for p in files]
    roster = load_roster(args.cities) if args.cities.exists() else {}

    include_ny = not args.exclude_ny_from_max
    rows, bridge, vis_meta = build_visibility(
        batches, baseline_idx, roster, include_ny_in_max=include_ny
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    vis_fields = [
        "city_id",
        "city_name",
        "is_anchor_ny",
        "visibility_method",
        "visibility_raw",
        "visibility_normalized",
        "visibility_median_calibrated",
        "visibility_raw_uncalibrated",
        "visibility_median_uncalibrated",
        "k_b",
        "batch_index",
        "batch_filename",
        "n_points",
        "t_first",
        "t_last",
        "include_ny_in_max",
    ]
    write_csv(out_dir / "city_visibility.csv", rows, vis_fields)
    write_csv(out_dir / "batch_bridge_factors.csv", bridge)

    run_meta = {
        "version": args.version,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_dir": str(data_dir.resolve()),
        "out_dir": str(out_dir.resolve()),
        "cities_roster": str(args.cities.resolve()) if args.cities.exists() else None,
        "baseline_arg": args.baseline,
        "batch_files_sorted": [p.name for p in files],
        **vis_meta,
        "s_source_default": str(args.s_source.resolve()),
        "apply_adjusted": bool(args.apply_adjusted),
    }

    adj_summary = None
    if args.apply_adjusted:
        s_source = args.s_source
        if not s_source.is_dir():
            # fallback to with-exclusion three_models
            fallback = DEFAULT_RUN / "viz_serp" / "three_models"
            if fallback.is_dir():
                print(f"warn: s-source missing ({s_source}); fallback {fallback}")
                s_source = fallback
            else:
                print(f"warn: no S source; skip AdjustedScore")
                s_source = None
        if s_source is not None:
            adj_summary = apply_adjusted_from_existing(
                rows, s_source, out_dir / "three_models", vis_meta
            )
            run_meta["adjusted"] = adj_summary

    (out_dir / "run_meta.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_readme(out_dir / "README.md", vis_meta, out_dir, args.version)

    # console summary (ASCII-safe)
    top = rows[:5]
    bot = rows[-5:]
    print(f"baseline={vis_meta['baseline_filename']}")
    print(f"out={out_dir}")
    print(f"n_cities={len(rows)} vmax={vis_meta['vmax_visibility_raw']}")
    print("TOP5:")
    for r in top:
        print(f"  {r['city_name']}: V={r['visibility_raw']} V'={r['visibility_normalized']}")
    print("BOTTOM5:")
    for r in bot:
        print(f"  {r['city_name']}: V={r['visibility_raw']} V'={r['visibility_normalized']}")
    if adj_summary:
        print(f"adjusted models={adj_summary.get('models_written')} from {adj_summary.get('s_source_label')}")
    elif args.apply_adjusted:
        print("adjusted: skipped (missing S source)")


if __name__ == "__main__":
    main()
