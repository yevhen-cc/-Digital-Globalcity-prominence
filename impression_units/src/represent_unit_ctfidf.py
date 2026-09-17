"""
Step 4 only: unit-level c-TF-IDF topic representation.

Assumes steps 1–3 already ran on Documents (SBERT→UMAP→HDBSCAN) and produced
document→topic assignments. This script does NOT recluster.

Pipeline:
  documents (with topic_id)
    → join impression units via page key (city_id + rank + url hash)
    → for each topic, score units with class-based TF-IDF
    → export representative adj+noun phrases

Usage (from OnlineCityWorld root):
  .\\.venv\\Scripts\\python.exe impression_units\\src\\represent_unit_ctfidf.py
  .\\.venv\\Scripts\\python.exe impression_units\\src\\represent_unit_ctfidf.py --run-id unit_ctfidf_v1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

PIPE = Path(__file__).resolve().parents[1]
ROOT = PIPE.parent
DEFAULT_UNITS = PIPE / "output" / "latest" / "units.jsonl"
DEFAULT_DOC_TOPICS = PIPE / "output" / "doc_bertopic" / "latest" / "document_topic_assignments.jsonl"
FALLBACK_DOC_TOPICS = ROOT / "1bert_topic" / "output" / "document_topic_assignments.jsonl"
OUTPUT_ROOT = PIPE / "output" / "topic_repr_unit_ctfidf"


def md5_url(url: str) -> str:
    return hashlib.md5((url or "").encode("utf-8")).hexdigest()[:8]


def page_key(city_id: str, rank: int, url: str) -> str:
    """Stable join key across unit extractor and document BERTopic runs."""
    return f"{city_id}|{int(rank)}|{md5_url(url)}"


def canonical_page_id(city_id: str, rank: int, url: str) -> str:
    return f"{city_id}__rank{int(rank):03d}__{md5_url(url)}"


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def page_topic_map(doc_rows: list[dict]) -> tuple[dict[str, int], dict[str, dict[str, Any]]]:
    """
    Map page_key → topic_id.

    If a page was chunked into multiple documents, take the majority non-outlier
    topic; if all chunks are outliers, use -1.
    """
    votes: dict[str, Counter[int]] = defaultdict(Counter)
    meta: dict[str, dict[str, Any]] = {}
    for r in doc_rows:
        city = str(r.get("city_id") or "")
        rank = int(r.get("rank") or 0)
        url = str(r.get("url") or "")
        if not city:
            continue
        key = page_key(city, rank, url)
        tid = int(r.get("topic_id"))
        votes[key][tid] += 1
        if key not in meta:
            meta[key] = {
                "page_id": canonical_page_id(city, rank, url),
                "city_id": city,
                "city_name": r.get("city_name") or city,
                "rank": rank,
                "url": url,
            }

    out: dict[str, int] = {}
    for key, ctr in votes.items():
        non_out = Counter({t: c for t, c in ctr.items() if t != -1})
        if non_out:
            out[key] = non_out.most_common(1)[0][0]
        else:
            out[key] = -1
    return out, meta


def aggregate_units_by_topic(
    unit_rows: list[dict],
    page_to_topic: dict[str, int],
) -> tuple[dict[int, Counter[str]], dict[str, Any]]:
    """Count unit occurrences inside each document topic."""
    topic_tf: dict[int, Counter[str]] = defaultdict(Counter)
    stats = {
        "units_total": 0,
        "units_mapped": 0,
        "units_unmapped_page": 0,
        "units_outlier_topic": 0,
        "units_in_topics": 0,
    }
    for u in unit_rows:
        stats["units_total"] += 1
        city = str(u.get("city_id") or "")
        rank = int(u.get("rank") or 0)
        url = str(u.get("url") or "")
        text = (u.get("unit_text") or "").strip().lower()
        if not text or not city:
            continue
        key = page_key(city, rank, url)
        if key not in page_to_topic:
            stats["units_unmapped_page"] += 1
            continue
        stats["units_mapped"] += 1
        tid = page_to_topic[key]
        if tid == -1:
            stats["units_outlier_topic"] += 1
            continue
        topic_tf[tid][text] += 1
        stats["units_in_topics"] += 1
    return topic_tf, stats


def unit_ctfidf(
    topic_tf: dict[int, Counter[str]],
    top_k: int,
    min_tf: int,
) -> dict[int, list[tuple[str, float, int]]]:
    """
    Class-based TF-IDF over impression units.

    score(unit, topic) = tf * log(1 + A / df)
      tf  = count of unit in topic
      df  = number of topics containing the unit
      A   = average total unit-count per topic
    """
    if not topic_tf:
        return {}

    df: Counter[str] = Counter()
    for ctr in topic_tf.values():
        for unit, c in ctr.items():
            if c >= min_tf:
                df[unit] += 1

    totals = [sum(ctr.values()) for ctr in topic_tf.values()]
    A = (sum(totals) / len(totals)) if totals else 1.0

    ranked: dict[int, list[tuple[str, float, int]]] = {}
    for tid, ctr in topic_tf.items():
        scored: list[tuple[str, float, int]] = []
        for unit, tf in ctr.items():
            if tf < min_tf:
                continue
            d = df.get(unit, 1)
            score = tf * math.log(1.0 + A / d)
            scored.append((unit, float(score), int(tf)))
        scored.sort(key=lambda x: (-x[1], -x[2], x[0]))
        ranked[tid] = scored[:top_k]
    return ranked


def export_topics(
    ranked: dict[int, list[tuple[str, float, int]]],
    topic_tf: dict[int, Counter[str]],
    out_dir: Path,
    top_k: int,
) -> list[dict]:
    rows: list[dict] = []
    for tid in sorted(ranked):
        items = ranked[tid]
        n_unique = len(topic_tf[tid])
        n_occ = int(sum(topic_tf[tid].values()))
        rep = [{"unit": u, "score": round(s, 6), "tf": tf} for u, s, tf in items]
        name = f"{tid}_" + "_".join(x["unit"] for x in rep[:4]) if rep else f"{tid}_empty"
        rows.append(
            {
                "topic_id": tid,
                "name": name,
                "n_unique_units": n_unique,
                "n_unit_occurrences": n_occ,
                "representative_keywords": rep,
                "top_units_by_freq": [
                    {"unit": u, "freq": c}
                    for u, c in topic_tf[tid].most_common(top_k)
                ],
            }
        )

    (out_dir / "topics.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "topics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "topic_id",
                "name",
                "n_unique_units",
                "n_unit_occurrences",
                "representative_keywords_unit_ctfidf",
                "top_units_by_freq",
            ]
        )
        for row in rows:
            w.writerow(
                [
                    row["topic_id"],
                    row["name"],
                    row["n_unique_units"],
                    row["n_unit_occurrences"],
                    " | ".join(f"{x['unit']}({x['score']:.3f},tf={x['tf']})" for x in row["representative_keywords"]),
                    " | ".join(f"{x['unit']}({x['freq']})" for x in row["top_units_by_freq"][:15]),
                ]
            )
    return rows


def export_unit_topic_assignments(
    unit_rows: list[dict],
    page_to_topic: dict[str, int],
    path: Path,
) -> None:
    with path.open("w", encoding="utf-8") as f:
        for u in unit_rows:
            city = str(u.get("city_id") or "")
            rank = int(u.get("rank") or 0)
            url = str(u.get("url") or "")
            key = page_key(city, rank, url)
            tid = page_to_topic.get(key)
            f.write(
                json.dumps(
                    {
                        "unit_id": u.get("unit_id"),
                        "unit_text": u.get("unit_text"),
                        "page_id": u.get("page_id"),
                        "city_id": city,
                        "city_name": u.get("city_name"),
                        "rank": rank,
                        "topic_id": tid,
                        "is_outlier": tid == -1 if tid is not None else None,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def mirror_latest(run_dir: Path) -> None:
    latest = OUTPUT_ROOT / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(run_dir, latest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Step-4 unit-level c-TF-IDF representation")
    parser.add_argument("--units", type=Path, default=DEFAULT_UNITS)
    parser.add_argument("--doc-topics", type=Path, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--min-tf", type=int, default=2, help="min occurrences of a unit inside a topic")
    parser.add_argument("--no-mirror-latest", action="store_true")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    doc_topics_path = args.doc_topics
    if doc_topics_path is None:
        doc_topics_path = DEFAULT_DOC_TOPICS if DEFAULT_DOC_TOPICS.exists() else FALLBACK_DOC_TOPICS
    if not doc_topics_path.exists():
        raise SystemExit(
            f"未找到文档主题文件: {doc_topics_path}\n"
            "请先运行: .\\.venv\\Scripts\\python.exe impression_units\\src\\run_doc_bertopic.py"
        )

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_ROOT / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Load document→topic assignments (steps 1–3 already done on documents)")
    print(f"   doc_topics={doc_topics_path}")
    doc_rows = load_jsonl(doc_topics_path)
    page_to_topic, page_meta = page_topic_map(doc_rows)
    topic_sizes = Counter(page_to_topic.values())
    n_topics = len([t for t in topic_sizes if t != -1])
    print(f"   docs={len(doc_rows)} pages={len(page_to_topic)} topics={n_topics} outlier_pages={topic_sizes.get(-1, 0)}")

    print("2. Load impression units and join to document topics")
    unit_rows = load_jsonl(args.units)
    topic_tf, join_stats = aggregate_units_by_topic(unit_rows, page_to_topic)
    print(f"   join_stats={join_stats}")

    print("3. Unit-level c-TF-IDF (step 4)")
    ranked = unit_ctfidf(topic_tf, top_k=args.top_k, min_tf=args.min_tf)
    topic_rows = export_topics(ranked, topic_tf, out_dir, top_k=args.top_k)
    export_unit_topic_assignments(unit_rows, page_to_topic, out_dir / "unit_topic_assignments.jsonl")

    # page-level topic map for reference
    with (out_dir / "page_topics.jsonl").open("w", encoding="utf-8") as f:
        for key, tid in page_to_topic.items():
            m = page_meta[key]
            f.write(
                json.dumps({**m, "page_key": key, "topic_id": tid}, ensure_ascii=False) + "\n"
            )

    top_preview = []
    for row in sorted(topic_rows, key=lambda x: -x["n_unit_occurrences"])[:15]:
        top_preview.append(
            {
                "topic_id": row["topic_id"],
                "n_unit_occurrences": row["n_unit_occurrences"],
                "representative_keywords": [x["unit"] for x in row["representative_keywords"][:8]],
                "top_units_by_freq": [x["unit"] for x in row["top_units_by_freq"][:8]],
            }
        )

    report = {
        "run_id": run_id,
        "method": "document_bertopic(steps1-3) + unit_ctfidf(step4)",
        "doc_topics_path": str(doc_topics_path),
        "units_path": str(args.units),
        "n_documents": len(doc_rows),
        "n_pages": len(page_to_topic),
        "n_topics": n_topics,
        "top_k": args.top_k,
        "min_tf": args.min_tf,
        "join_stats": join_stats,
        "pipeline": [
            "1 SBERT on documents",
            "2 UMAP",
            "3 HDBSCAN → document topics",
            "4 extract/join adj+noun units → unit-level c-TF-IDF keywords",
        ],
        "top_topics": top_preview,
        "outputs": {
            "topics_csv": str(out_dir / "topics.csv"),
            "topics_json": str(out_dir / "topics.json"),
            "unit_topic_assignments": str(out_dir / "unit_topic_assignments.jsonl"),
            "page_topics": str(out_dir / "page_topics.jsonl"),
            "report": str(out_dir / "report.json"),
        },
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not args.no_mirror_latest:
        mirror_latest(out_dir)
        print(f"\nDone. latest -> {OUTPUT_ROOT / 'latest'}")
    else:
        print(f"\nDone. run_dir -> {out_dir} (latest not mirrored)")
    print(json.dumps({"run_id": run_id, "n_topics": n_topics, "top_topics": top_preview[:8]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
