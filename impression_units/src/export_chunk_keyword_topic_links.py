# -*- coding: utf-8 -*-
"""Export chunk ↔ keyword ↔ topic linkage for sentence-chunk clustering.

Input: a run dir from select_best_sentence_chunks.py
  - unique_sentence_topics.jsonl  (chunk → topic)
  - occurrence_topics.jsonl       (unit occurrence + topic via its sentence)
  - topics.json

Output under run_dir/links/ and a human README.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run = args.run_dir
    out = run / "links"
    out.mkdir(parents=True, exist_ok=True)

    # chunk → topic
    chunk_topic: dict[str, int] = {}
    with (run / "unique_sentence_topics.jsonl").open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            sent = (o.get("sentence") or "").strip()
            if sent:
                chunk_topic[sent.lower()] = int(o["topic_id"])

    # From occurrences: build chunk→keywords, keyword→topics, topic→keywords
    chunk_kw: dict[str, Counter[str]] = defaultdict(Counter)
    kw_topic_votes: dict[str, Counter[int]] = defaultdict(Counter)
    topic_kw: dict[int, Counter[str]] = defaultdict(Counter)
    topic_chunk: dict[int, set[str]] = defaultdict(set)
    n_occ = 0
    n_linked = 0

    with (run / "occurrence_topics.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            n_occ += 1
            sent = (o.get("source_sentence") or "").strip()
            unit = (o.get("unit_text") or "").strip()
            tid = int(o.get("topic_id", -1))
            if not sent or not unit:
                continue
            key = sent.lower()
            # prefer sentence's assigned topic if present
            if key in chunk_topic:
                tid = chunk_topic[key]
            if tid < 0:
                continue
            n_linked += 1
            chunk_kw[key][unit] += 1
            kw_topic_votes[unit.lower()][tid] += 1
            topic_kw[tid][unit] += 1
            topic_chunk[tid].add(key)

    # 1) chunk → topic (+ keywords)
    with (out / "chunk_to_topic_keywords.jsonl").open("w", encoding="utf-8") as f:
        for sent_l, tid in sorted(chunk_topic.items(), key=lambda x: (x[1], x[0])):
            # recover a canonical casing if possible
            kws = chunk_kw.get(sent_l) or Counter()
            # find original sentence from unique file once — use lower as sentence_key
            f.write(
                json.dumps(
                    {
                        "sentence_key": sent_l,
                        "topic_id": tid,
                        "n_keyword_hits": int(sum(kws.values())),
                        "keywords": [
                            {"unit": u, "n": c} for u, c in kws.most_common(30)
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # 2) keyword → topic (majority vote over occurrences)
    kw_rows = []
    for unit, votes in kw_topic_votes.items():
        tid, n = votes.most_common(1)[0]
        total = sum(votes.values())
        kw_rows.append(
            {
                "keyword": unit,
                "topic_id": tid,
                "n_in_topic": n,
                "n_total": total,
                "share_in_topic": round(n / total, 4),
                "n_topics_seen": len(votes),
            }
        )
    kw_rows.sort(key=lambda r: (-r["n_total"], r["keyword"]))
    with (out / "keyword_to_topic.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "keyword",
                "topic_id",
                "n_in_topic",
                "n_total",
                "share_in_topic",
                "n_topics_seen",
            ],
        )
        w.writeheader()
        w.writerows(kw_rows)

    # 3) topic → keywords (long + wide summary)
    long_rows = []
    summary = []
    for tid in sorted(topic_kw):
        ranked = topic_kw[tid].most_common(50)
        summary.append(
            {
                "topic_id": tid,
                "n_chunks": len(topic_chunk[tid]),
                "n_unique_keywords": len(topic_kw[tid]),
                "n_keyword_occurrences": int(sum(topic_kw[tid].values())),
                "top_keywords": ", ".join(u for u, _ in ranked[:12]),
            }
        )
        for rank, (u, c) in enumerate(ranked, 1):
            long_rows.append(
                {
                    "topic_id": tid,
                    "rank": rank,
                    "keyword": u,
                    "n_occurrences": c,
                }
            )

    with (out / "topic_to_keywords.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "topic_id",
                "n_chunks",
                "n_unique_keywords",
                "n_keyword_occurrences",
                "top_keywords",
            ],
        )
        w.writeheader()
        w.writerows(summary)

    with (out / "topic_keywords_long.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["topic_id", "rank", "keyword", "n_occurrences"]
        )
        w.writeheader()
        w.writerows(long_rows)

    # Enrich topics.json for LLM naming: ensure representative_keywords from topic_kw
    topics_path = run / "topics.json"
    topics = json.loads(topics_path.read_text(encoding="utf-8"))
    for t in topics:
        tid = int(t["topic_id"])
        ranked = topic_kw.get(tid, Counter()).most_common(20)
        if ranked:
            t["representative_keywords"] = [
                {"unit": u, "score": float(c)} for u, c in ranked
            ]
            t["top_units_by_freq"] = [{"unit": u, "freq": c} for u, c in ranked]
            t["n_occurrences"] = int(sum(topic_kw[tid].values()))
            t["n_unique_units"] = len(topic_kw[tid])
            t["n_unique_sentences"] = len(topic_chunk.get(tid, ()))
    topics_path.write_text(json.dumps(topics, ensure_ascii=False, indent=2), encoding="utf-8")
    # also snapshot for naming
    (out / "topics_for_naming.json").write_text(
        json.dumps(topics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "run_dir": str(run),
        "n_chunks_with_topic": len(chunk_topic),
        "n_occurrence_rows": n_occ,
        "n_occurrence_linked": n_linked,
        "n_keywords": len(kw_rows),
        "n_topics": len(topic_kw),
        "files": [
            "chunk_to_topic_keywords.jsonl",
            "keyword_to_topic.csv",
            "topic_to_keywords.csv",
            "topic_keywords_long.csv",
            "topics_for_naming.json",
        ],
    }
    (out / "link_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "README_LINKS.md").write_text(
        "\n".join(
            [
                "# Chunk ↔ Keyword ↔ Topic 关联",
                "",
                "聚类对象 = 短句 chunk（`source_sentence`，≤40 词）。",
                "Keyword = 句内抽出的 impression unit（adj+noun）。",
                "",
                "| 文件 | 含义 |",
                "|------|------|",
                "| `chunk_to_topic_keywords.jsonl` | 每个 chunk → topic_id + 句内 keywords |",
                "| `keyword_to_topic.csv` | 每个 keyword 主归属 topic（出现次数投票） |",
                "| `topic_to_keywords.csv` | 每个 topic 的关键词汇总 |",
                "| `topic_keywords_long.csv` | 长表：topic × keyword 频次 |",
                "| `topics_for_naming.json` | 供 LLM 命名的主题+关键词 |",
                "",
                f"- chunks: {len(chunk_topic)}",
                f"- keywords: {len(kw_rows)}",
                f"- topics: {len(topic_kw)}",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()
