"""
Steps 3–5: page–topic weights + rank-weighted city topic scores.

Input:
  - topics_merged.csv
  - topic_lineage.json (optional expand)
  - topics_initial.csv (optional expand source phrases)
  - document_topic_assignments_merged.jsonl (needs text/page_id/city_id/rank)

Output under pipeline/<run>/03_city_topic_scores/:
  page_topic_weights.csv/.jsonl
  city_topic_scores.csv / _long.csv / _matrix.csv
  report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import yaml

PIPE = Path(__file__).resolve().parents[2]
DEFAULT_CFG = PIPE / "configs" / "downstream.yaml"
OUTPUT_ROOT = PIPE / "output" / "pipeline"
WORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\W\d_]+", re.UNICODE)


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def rank_weight(rank: int) -> float:
    return 1.0 / math.log2(int(rank) + 1.0)


def load_merged_topics(
    merged_csv: Path,
    initial_csv: Path | None,
    lineage_path: Path | None,
    expand: bool,
    max_kw: int,
) -> list[dict]:
    with merged_csv.open(encoding="utf-8-sig", newline="") as f:
        merged_rows = list(csv.DictReader(f))

    initial_kw: dict[int, list[str]] = {}
    if expand and initial_csv and initial_csv.exists():
        with initial_csv.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                tid = int(row["topic_id"])
                kws = []
                for i in range(1, 31):
                    v = (row.get(f"kw_{i}") or "").strip()
                    if v:
                        kws.append(v.lower())
                if not kws and row.get("top_keywords"):
                    kws = [x.strip().lower() for x in row["top_keywords"].split(",") if x.strip()]
                initial_kw[tid] = kws

    lineage: dict[str, list[int]] = {}
    if expand and lineage_path and lineage_path.exists():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))

    topics: list[dict] = []
    for row in merged_rows:
        tid = int(row["topic_id"])
        kws: list[str] = []
        for i in range(1, 31):
            v = (row.get(f"kw_{i}") or "").strip().lower()
            if v:
                kws.append(v)
        if not kws and row.get("top_keywords"):
            kws = [x.strip().lower() for x in row["top_keywords"].split(",") if x.strip()]
        if expand and str(tid) in lineage:
            for src in lineage[str(tid)]:
                kws.extend(initial_kw.get(int(src), []))
        # dedupe keep order
        seen: set[str] = set()
        deduped = []
        for k in kws:
            if k and k not in seen:
                seen.add(k)
                deduped.append(k)
            if len(deduped) >= max_kw:
                break
        topics.append(
            {
                "topic_id": tid,
                "label": row.get("label") or f"topic_{tid}",
                "keywords": deduped,
            }
        )
    return topics


def aggregate_pages(assignments_path: Path) -> list[dict]:
    pages: dict[str, dict] = {}
    with assignments_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            pid = row.get("page_id")
            if not pid:
                continue
            if pid not in pages:
                pages[pid] = {
                    "page_id": pid,
                    "city_id": row.get("city_id"),
                    "city_name": row.get("city_name"),
                    "rank": int(row.get("rank") or 0),
                    "url": row.get("url") or "",
                    "texts": [],
                    "fallback_topics": [],
                }
            pages[pid]["texts"].append(row.get("text") or "")
            mt = row.get("topic_id_merged")
            if mt is None:
                mt = row.get("topic_id")
            if mt is not None and int(mt) != -1:
                pages[pid]["fallback_topics"].append(int(mt))
    out = []
    for p in pages.values():
        p["text"] = "\n".join(x for x in p["texts"] if x)
        del p["texts"]
        out.append(p)
    return out


def keyword_hits(text_lower: str, token_tf: dict[str, int], keywords: list[str]) -> float:
    score = 0.0
    for kw in keywords:
        k = kw.strip().lower()
        if not k:
            continue
        if " " in k:
            score += float(text_lower.count(k))
        else:
            score += float(token_tf.get(k, 0))
    return score


def page_topic_weights(pages: list[dict], topics: list[dict]) -> list[dict]:
    topic_ids = [t["topic_id"] for t in topics]
    rows = []
    for p in pages:
        text_lower = (p.get("text") or "").lower()
        toks = WORD_RE.findall(text_lower)
        tf: dict[str, int] = defaultdict(int)
        for t in toks:
            tf[t] += 1

        scores: dict[int, float] = {}
        for topic in topics:
            s = keyword_hits(text_lower, tf, topic["keywords"])
            if s > 0:
                scores[int(topic["topic_id"])] = s

        method = "keyword_frequency"
        if not scores:
            method = "doc_assignment_fallback"
            fb: dict[int, float] = defaultdict(float)
            for tid in p.get("fallback_topics") or []:
                fb[int(tid)] += 1.0
            scores = dict(fb)

        total = sum(scores.values())
        theta = {k: v / total for k, v in scores.items()} if total > 0 else {}
        row = {
            "page_id": p["page_id"],
            "city_id": p["city_id"],
            "city_name": p["city_name"],
            "rank": p["rank"],
            "url": p["url"],
            "rank_weight": round(rank_weight(p["rank"]), 6),
            "assignment_method": method,
            "keyword_freq_total": round(total, 4),
            "theta_sum": round(sum(theta.values()), 6),
        }
        for tid in topic_ids:
            row[f"freq_{tid}"] = round(scores.get(tid, 0.0), 4)
            row[f"theta_{tid}"] = round(theta.get(tid, 0.0), 6)
        rows.append(row)
    return rows


def city_topic_scores(page_rows: list[dict], topic_ids: list[int]) -> tuple[list[dict], list[dict]]:
    by_city: dict[str, dict] = {}
    for p in page_rows:
        cid = p["city_id"]
        if cid not in by_city:
            by_city[cid] = {
                "city_id": cid,
                "city_name": p["city_name"],
                "sum_rank_weight": 0.0,
                "weighted": defaultdict(float),
            }
        rw = float(p["rank_weight"])
        by_city[cid]["sum_rank_weight"] += rw
        for tid in topic_ids:
            by_city[cid]["weighted"][tid] += rw * float(p.get(f"theta_{tid}") or 0.0)

    wide = []
    long = []
    for cid, data in sorted(by_city.items()):
        denom = data["sum_rank_weight"] or 1.0
        row = {
            "city_id": data["city_id"],
            "city_name": data["city_name"],
            "sum_rank_weight": round(denom, 6),
        }
        for tid in topic_ids:
            wf = data["weighted"][tid]
            score = wf / denom
            row[f"TopicScore_{tid}"] = round(score, 6)
            row[f"WeightedFreq_{tid}"] = round(wf, 6)
            long.append(
                {
                    "city_id": data["city_id"],
                    "city_name": data["city_name"],
                    "topic_id": tid,
                    "topic_score": round(score, 6),
                    "weighted_freq": round(wf, 6),
                }
            )
        wide.append(row)
    return wide, long


def main() -> None:
    ap = argparse.ArgumentParser(description="Page/city topic scoring")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--topics-merged", type=Path, required=True)
    ap.add_argument("--assignments-merged", type=Path, required=True)
    ap.add_argument("--topics-initial", type=Path, default=None)
    ap.add_argument("--lineage", type=Path, default=None)
    ap.add_argument("--no-expand-lineage", action="store_true")
    ap.add_argument("--no-mirror-latest", action="store_true")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_cfg(args.config)
    scfg = cfg.get("scoring") or {}
    max_kw = int(scfg.get("max_keywords_match", 30))
    expand = (not args.no_expand_lineage) and bool(scfg.get("expand_lineage", True))

    out_dir = OUTPUT_ROOT / "runs" / args.run_id / "03_city_topic_scores"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Load merged topic keywords...")
    topics = load_merged_topics(
        args.topics_merged,
        args.topics_initial,
        args.lineage,
        expand=expand,
        max_kw=max_kw,
    )
    topic_ids = [t["topic_id"] for t in topics]
    print(f"   topics={len(topics)} expand={expand}")

    print("2. Aggregate pages + compute theta...")
    pages = aggregate_pages(args.assignments_merged)
    page_rows = page_topic_weights(pages, topics)
    print(f"   pages={len(page_rows)}")

    with (out_dir / "page_topic_weights.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(page_rows[0].keys()))
        w.writeheader()
        w.writerows(page_rows)
    with (out_dir / "page_topic_weights.jsonl").open("w", encoding="utf-8") as f:
        for row in page_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("3. City topic scores...")
    wide, long_rows = city_topic_scores(page_rows, topic_ids)
    with (out_dir / "city_topic_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(wide[0].keys()))
        w.writeheader()
        w.writerows(wide)
    with (out_dir / "city_topic_scores_long.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0].keys()))
        w.writeheader()
        w.writerows(long_rows)

    # compact matrix: city x topic_score
    with (out_dir / "city_topic_score_matrix.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["city_id", "city_name", *[f"topic_{t}" for t in topic_ids]]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in wide:
            out = {"city_id": row["city_id"], "city_name": row["city_name"]}
            for t in topic_ids:
                out[f"topic_{t}"] = row[f"TopicScore_{t}"]
            w.writerow(out)

    methods = defaultdict(int)
    for p in page_rows:
        methods[p["assignment_method"]] += 1
    report = {
        "run_id": args.run_id,
        "n_topics": len(topics),
        "n_pages": len(page_rows),
        "n_cities": len(wide),
        "expand_lineage": expand,
        "assignment_methods": dict(methods),
        "rank_weight": "1/log2(rank+1)",
        "inputs": {
            "topics_merged": str(args.topics_merged),
            "assignments_merged": str(args.assignments_merged),
            "topics_initial": str(args.topics_initial) if args.topics_initial else None,
            "lineage": str(args.lineage) if args.lineage else None,
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "topics_used_for_matching.json").write_text(
        json.dumps(topics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not args.no_mirror_latest:
        latest = OUTPUT_ROOT / "latest" / "03_city_topic_scores"
        if latest.exists():
            shutil.rmtree(latest)
        shutil.copytree(out_dir, latest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nDone. {out_dir}")


if __name__ == "__main__":
    main()
