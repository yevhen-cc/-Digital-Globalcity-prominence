# -*- coding: utf-8 -*-
"""Format-bridge: named unit topics → 02_merged/topics_merged.csv.

Does NOT merge topics. K stays whatever HDBSCAN produced. Empty assignments
file is written so run_three_models can open the legacy path.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

OUTPUT_ROOT = PIPE / "output" / "pipeline"


def split_units(raw: str) -> list[str]:
    parts: list[str] = []
    for p in (raw or "").split(","):
        u = p.strip()
        if u and u not in parts:
            parts.append(u)
    return parts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics-named", type=Path, required=True)
    ap.add_argument("--run-id", type=str, required=True)
    args = ap.parse_args()

    named_rows: list[dict] = []
    with args.topics_named.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            named_rows.append(row)
    if not named_rows:
        raise SystemExit(f"empty named table: {args.topics_named}")

    run_dir = OUTPUT_ROOT / "runs" / args.run_id
    merged_dir = run_dir / "02_merged"
    kw_dir = run_dir / "04_topic_dimension_mapping"
    merged_dir.mkdir(parents=True, exist_ok=True)
    kw_dir.mkdir(parents=True, exist_ok=True)

    merged_path = merged_dir / "topics_merged.csv"
    kw_path = kw_dir / "topic_keywords_expanded.csv"
    fieldnames = [
        "topic_id",
        "count",
        "label",
        "name",
        "domain",
        "top_keywords",
        "source_bertopic_ids",
        "source_original_names",
        *[f"kw_{i}" for i in range(1, 11)],
    ]
    with merged_path.open("w", encoding="utf-8-sig", newline="") as f_m, kw_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f_k:
        w_m = csv.DictWriter(f_m, fieldnames=fieldnames)
        w_k = csv.DictWriter(f_k, fieldnames=["topic_id", "keywords"])
        w_m.writeheader()
        w_k.writeheader()
        lineage: dict[str, list[int]] = {}
        for row in named_rows:
            tid = int(row["topic_id"])
            label = (row.get("label") or f"topic_{tid}").strip()
            units = split_units(row.get("units") or "")
            kws = units[:10]
            out = {
                "topic_id": tid,
                "count": int(row.get("n_occurrences") or 0),
                "label": label,
                "name": label,
                "domain": "",
                "top_keywords": ", ".join(kws),
                "source_bertopic_ids": tid,
                "source_original_names": label,
            }
            for i in range(1, 11):
                out[f"kw_{i}"] = kws[i - 1] if i - 1 < len(kws) else ""
            w_m.writerow(out)
            w_k.writerow({"topic_id": tid, "keywords": ", ".join(units[:12] or kws)})
            lineage[str(tid)] = [tid]

    (merged_dir / "document_topic_assignments_merged.jsonl").write_text("", encoding="utf-8")
    (merged_dir / "topic_lineage.json").write_text(
        json.dumps(lineage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"n_topics={len(named_rows)} wrote {merged_path}")
    print(f"wrote {kw_path}")
    print(f"empty assignments {merged_dir / 'document_topic_assignments_merged.jsonl'}")


if __name__ == "__main__":
    main()
