"""
Export 48-topic unit keywords into LLM-merge compatible topics_initial.csv.

Input:  topic_repr_unit_ctfidf/.../topics.json
Output: pipeline/<run>/01_topics_initial/topics_initial.csv (+ .json)

Columns:
  topic_id, count,
  name            — original BERTopic-style id_kw1_kw2_... (keep for lineage)
  label           — inductive theme name (filled later by LLM; empty at export)
  top_keywords, n_unique_units, kw_1 .. kw_10
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml

PIPE = Path(__file__).resolve().parents[2]
DEFAULT_CFG = PIPE / "configs" / "downstream.yaml"
OUTPUT_ROOT = PIPE / "output" / "pipeline"


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (PIPE / path)


def parse_unit_list(topic: dict, max_kw: int) -> list[str]:
    reps = topic.get("representative_keywords") or []
    units: list[str] = []
    for item in reps:
        if isinstance(item, dict):
            u = str(item.get("unit") or "").strip()
        else:
            u = str(item).strip()
        if u and u not in units:
            units.append(u)
        if len(units) >= max_kw:
            break
    # fallback: parse csv-style string
    if not units and topic.get("representative_keywords_unit_ctfidf"):
        raw = str(topic["representative_keywords_unit_ctfidf"])
        for part in raw.split("|"):
            m = re.match(r"\s*(.+?)\(", part.strip())
            u = (m.group(1) if m else part.split("(")[0]).strip()
            if u and u not in units:
                units.append(u)
            if len(units) >= max_kw:
                break
    return units


def bertopic_style_name(tid: int, kws: list[str], existing: str | None = None) -> str:
    """Keep original numbered keyword-join name for lineage."""
    if existing and str(existing).strip():
        return str(existing).strip()
    parts = [str(tid)] + [re.sub(r"\s+", " ", k).strip() for k in kws[:4] if k]
    return "_".join(parts)


def export_topics(topics_path: Path, out_dir: Path, max_kw: int = 10) -> list[dict]:
    data = json.loads(topics_path.read_text(encoding="utf-8"))
    rows: list[dict] = []
    for t in data:
        tid = int(t["topic_id"])
        if tid == -1:
            continue
        kws = parse_unit_list(t, max_kw)
        count = int(t.get("n_unit_occurrences") or t.get("count") or 0)
        name = bertopic_style_name(tid, kws, existing=t.get("name"))
        # Prefer pre-existing inductive label if upstream ever provides one
        label = str(t.get("label") or "").strip()
        if label and re.match(r"^\d+_", label):
            # still a keyword-join name — not inductive
            label = ""
        row = {
            "topic_id": tid,
            "count": count,
            "name": name,  # original numbered keyword-join name
            "label": label,  # inductive theme name (LLM fills later if empty)
            "top_keywords": ", ".join(kws),
            "n_unique_units": int(t.get("n_unique_units") or 0),
        }
        for i in range(1, max_kw + 1):
            row[f"kw_{i}"] = kws[i - 1] if i <= len(kws) else ""
        rows.append(row)

    rows.sort(key=lambda r: r["topic_id"])
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "topics_initial.csv"
    fieldnames = [
        "topic_id",
        "count",
        "name",
        "label",
        "top_keywords",
        "n_unique_units",
        *[f"kw_{i}" for i in range(1, max_kw + 1)],
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    (out_dir / "topics_initial.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def mirror_stage(run_dir: Path, stage: str) -> None:
    latest = OUTPUT_ROOT / "latest" / stage
    if latest.exists():
        shutil.rmtree(latest)
    latest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(run_dir, latest)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export unit keywords as topics_initial.csv")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--topics-json", type=Path, default=None)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--max-keywords", type=int, default=10)
    ap.add_argument("--no-mirror-latest", action="store_true")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_cfg(args.config)
    topics_json = args.topics_json or resolve(cfg["baseline"]["topics_json"])
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_ROOT / "runs" / run_id / "01_topics_initial"
    rows = export_topics(topics_json, out_dir, max_kw=args.max_keywords)

    meta = {
        "run_id": run_id,
        "source_topics_json": str(topics_json),
        "n_topics": len(rows),
        "max_keywords": args.max_keywords,
        "naming": {
            "name": "original BERTopic-style id_kw1_kw2_... (preserved)",
            "label": "inductive theme name; empty until LLM naming in merge step",
        },
        "outputs": {
            "topics_initial_csv": str(out_dir / "topics_initial.csv"),
            "topics_initial_json": str(out_dir / "topics_initial.json"),
        },
    }
    (out_dir / "export_report.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not args.no_mirror_latest:
        mirror_stage(out_dir, "01_topics_initial")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\nDone. {out_dir / 'topics_initial.csv'}")


if __name__ == "__main__":
    main()
