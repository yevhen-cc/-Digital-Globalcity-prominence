"""
第三至五阶段：网页-主题映射、Google 排名权重、城市主题结构分值
按 new/345/要求 实现。
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

def detect_kw_cols(df: pd.DataFrame) -> list[str]:
    cols = [c.strip() for c in df.columns if re.match(r"^kw_\d+$", c.strip())]
    return sorted(cols, key=lambda c: int(c.split("_")[1]))


@dataclass
class TopicKeywords:
    topic_id: int
    label: str
    keywords: list[str] = field(default_factory=list)
    single_words: list[str] = field(default_factory=list)
    phrase_patterns: list[re.Pattern[str]] = field(default_factory=list)


def load_topic_keywords(
    topics_merged_csv: Path,
    topics_initial_csv: Path | None,
    lineage_json: Path | None,
    expand_from_lineage: bool = True,
) -> list[TopicKeywords]:
    merged_df = pd.read_csv(topics_merged_csv)
    merged_df.columns = [c.strip() for c in merged_df.columns]
    merged_kw_cols = detect_kw_cols(merged_df)

    initial_kw: dict[int, list[str]] = {}
    if expand_from_lineage and topics_initial_csv and topics_initial_csv.exists():
        init_df = pd.read_csv(topics_initial_csv)
        init_df.columns = [c.strip() for c in init_df.columns]
        init_kw_cols = detect_kw_cols(init_df)
        for _, row in init_df.iterrows():
            tid = int(row["topic_id"])
            if tid == -1:
                continue
            kws = [
                str(row[col]).strip().lower()
                for col in init_kw_cols
                if col in row and pd.notna(row[col]) and str(row[col]).strip()
            ]
            initial_kw[tid] = kws

    lineage: dict[str, list[int]] = {}
    if expand_from_lineage and lineage_json and lineage_json.exists():
        with lineage_json.open("r", encoding="utf-8") as f:
            lineage = {k: v for k, v in json.load(f).items()}

    topics: list[TopicKeywords] = []
    for _, row in merged_df.iterrows():
        tid = int(row["topic_id"])
        kws: list[str] = [
            str(row[col]).strip().lower()
            for col in merged_kw_cols
            if col in row and pd.notna(row[col]) and str(row[col]).strip()
        ]

        if expand_from_lineage and str(tid) in lineage:
            for src_id in lineage[str(tid)]:
                kws.extend(initial_kw.get(src_id, []))

        # 去重并保持顺序
        seen: set[str] = set()
        deduped: list[str] = []
        for kw in kws:
            if kw and kw not in seen:
                seen.add(kw)
                deduped.append(kw)

        topics.append(
            TopicKeywords(
                topic_id=tid,
                label=str(row.get("label", f"topic_{tid}")),
                keywords=deduped,
                single_words=[k for k in deduped if " " not in k],
                phrase_patterns=[
                    re.compile(
                        r"\b" + r"\s+".join(re.escape(p) for p in kw.split()) + r"\b",
                        re.IGNORECASE,
                    )
                    for kw in deduped
                    if " " in kw
                ],
            )
        )
    return topics


def count_keyword_freq(text: str, topic: TopicKeywords, token_counter: dict[str, int] | None = None) -> int:
    if not text or not topic.keywords:
        return 0
    if token_counter is None:
        tokens = re.findall(r"\b\w+\b", text.lower())
        token_counter = {}
        for t in tokens:
            token_counter[t] = token_counter.get(t, 0) + 1

    total = sum(token_counter.get(w, 0) for w in topic.single_words)
    lower_text = text.lower() if topic.phrase_patterns else ""
    for pat in topic.phrase_patterns:
        total += len(pat.findall(lower_text))
    return total


def rank_weight(rank: int) -> float:
    """w_{c,p} = 1 / log2(rank + 1)"""
    return 1.0 / math.log2(rank + 1)


def compute_theta_from_freq(
    freq: dict[int, float],
    fallback_topic: int | None,
    fallback_prob: float | None,
) -> tuple[dict[int, float], str]:
    total = sum(freq.values())
    if total > 0:
        theta = {k: v / total for k, v in freq.items()}
        return theta, "keyword_frequency"

    if fallback_topic is not None and fallback_topic >= 0:
        return {fallback_topic: 1.0}, "bertopic_probability"

    return {}, "unassigned"


def aggregate_pages(assignments_path: Path) -> dict[str, dict[str, Any]]:
    pages: dict[str, dict[str, Any]] = {}
    with assignments_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pid = row["page_id"]
            if pid not in pages:
                pages[pid] = {
                    "page_id": pid,
                    "city_id": row["city_id"],
                    "city_name": row.get("city_name", row["city_id"]),
                    "rank": int(row["rank"]),
                    "url": row["url"],
                    "text": row.get("text", ""),
                    "topic_id_merged": row.get("topic_id_merged"),
                    "topic_probability": row.get("topic_probability"),
                    "is_outlier": row.get("is_outlier", False),
                    "chunk_count": 0,
                }
            pages[pid]["text"] += "\n" + row.get("text", "")
            pages[pid]["chunk_count"] += 1
            # 取概率最高的 chunk 作为 fallback
            prob = row.get("topic_probability")
            if prob is not None:
                cur = pages[pid].get("_best_prob", -1.0)
                if prob > cur:
                    pages[pid]["_best_prob"] = prob
                    pages[pid]["topic_id_merged"] = row.get("topic_id_merged")
                    pages[pid]["topic_probability"] = prob
    for p in pages.values():
        p.pop("_best_prob", None)
    return pages


def compute_page_topic_weights(
    pages: dict[str, dict[str, Any]],
    topics: list[TopicKeywords],
) -> list[dict[str, Any]]:
    topic_ids = [t.topic_id for t in topics]
    results: list[dict[str, Any]] = []

    for page in pages.values():
        text = page["text"]
        tokens = re.findall(r"\b\w+\b", text.lower())
        token_counter: dict[str, int] = {}
        for t in tokens:
            token_counter[t] = token_counter.get(t, 0) + 1

        freq = {t.topic_id: float(count_keyword_freq(text, t, token_counter)) for t in topics}

        fallback_topic = None
        fallback_prob = None
        if page.get("is_outlier") or page.get("topic_id_merged") in (None, -1):
            fallback_topic = None
        else:
            fallback_topic = int(page["topic_id_merged"])
            fp = page.get("topic_probability")
            fallback_prob = float(fp) if fp is not None else None

        theta, method = compute_theta_from_freq(freq, fallback_topic, fallback_prob)
        w = rank_weight(int(page["rank"]))

        record: dict[str, Any] = {
            "page_id": page["page_id"],
            "city_id": page["city_id"],
            "city_name": page["city_name"],
            "rank": page["rank"],
            "url": page["url"],
            "rank_weight": round(w, 6),
            "assignment_method": method,
            "chunk_count": page["chunk_count"],
            "keyword_freq_total": sum(freq.values()),
            "topic_id_merged_fallback": fallback_topic,
        }
        for tid in topic_ids:
            record[f"freq_{tid}"] = freq.get(tid, 0.0)
            record[f"theta_{tid}"] = round(theta.get(tid, 0.0), 6)

        theta_sum = sum(theta.values())
        record["theta_sum"] = round(theta_sum, 6)
        results.append(record)

    return results


def compute_city_topic_scores(
    page_weights: list[dict[str, Any]],
    topic_ids: list[int],
) -> pd.DataFrame:
    city_data: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"city_name": "", "sum_w": 0.0, "weighted_freq": defaultdict(float)}
    )

    for page in page_weights:
        if page["assignment_method"] == "unassigned":
            continue
        cid = page["city_id"]
        city_data[cid]["city_name"] = page["city_name"]
        w = page["rank_weight"]
        city_data[cid]["sum_w"] += w
        for tid in topic_ids:
            theta = page.get(f"theta_{tid}", 0.0)
            city_data[cid]["weighted_freq"][tid] += w * theta

    rows = []
    for cid, data in sorted(city_data.items()):
        sum_w = data["sum_w"]
        row: dict[str, Any] = {"city_id": cid, "city_name": data["city_name"], "sum_rank_weight": round(sum_w, 6)}
        for tid in topic_ids:
            wf = data["weighted_freq"][tid]
            score = wf / sum_w if sum_w > 0 else 0.0
            row[f"TopicScore_{tid}"] = round(score, 6)
            row[f"WeightedFreq_{tid}"] = round(wf, 6)
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="计算网页主题权重与城市主题结构分值")
    base = Path(__file__).resolve().parent
    parser.add_argument(
        "--assignments",
        type=Path,
        default=base.parent / "2LLM 迭代合并相似主题" / "output" / "document_topic_assignments_merged.jsonl",
    )
    parser.add_argument(
        "--topics-merged",
        type=Path,
        default=base.parent / "2LLM 迭代合并相似主题" / "output" / "topics_merged.csv",
    )
    parser.add_argument(
        "--topics-initial",
        type=Path,
        default=base.parent / "1bert_topic" / "output" / "topics_initial.csv",
    )
    parser.add_argument(
        "--lineage",
        type=Path,
        default=base.parent / "2LLM 迭代合并相似主题" / "output" / "topic_lineage.json",
    )
    parser.add_argument("--output-dir", type=Path, default=base / "output")
    parser.add_argument("--no-expand-lineage", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("1. 加载最终主题关键词（含 lineage 扩展）...")
    topics = load_topic_keywords(
        args.topics_merged,
        args.topics_initial,
        args.lineage,
        expand_from_lineage=not args.no_expand_lineage,
    )
    topic_ids = [t.topic_id for t in topics]
    print(f"   主题数: {len(topics)}")

    print("2. 聚合网页并计算 θ_{p,k}...")
    pages = aggregate_pages(args.assignments)
    page_weights = compute_page_topic_weights(pages, topics)
    print(f"   网页数: {len(page_weights)}")

    method_counts = pd.Series([p["assignment_method"] for p in page_weights]).value_counts()
    print(f"   赋值方式: {method_counts.to_dict()}")

    page_df = pd.DataFrame(page_weights)
    page_df.to_csv(args.output_dir / "page_topic_weights.csv", index=False, encoding="utf-8-sig")
    page_df.to_json(
        args.output_dir / "page_topic_weights.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )

    print("3. 计算城市主题结构分值 TopicScore_{c,k}...")
    city_scores_df = compute_city_topic_scores(page_weights, topic_ids)
    city_scores_df.to_csv(args.output_dir / "city_topic_scores.csv", index=False, encoding="utf-8-sig")

    # 长表格式，便于分析
    long_rows = []
    topic_labels = {t.topic_id: t.label for t in topics}
    for _, row in city_scores_df.iterrows():
        for tid in topic_ids:
            long_rows.append(
                {
                    "city_id": row["city_id"],
                    "city_name": row["city_name"],
                    "topic_id": tid,
                    "topic_label": topic_labels[tid],
                    "TopicScore": row[f"TopicScore_{tid}"],
                    "WeightedFreq": row[f"WeightedFreq_{tid}"],
                }
            )
    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(args.output_dir / "city_topic_scores_long.csv", index=False, encoding="utf-8-sig")

    # 主题 x 城市 矩阵（热力图用）
    score_cols = [f"TopicScore_{tid}" for tid in topic_ids]
    matrix = city_scores_df.set_index("city_id")[score_cols].copy()
    matrix.columns = [f"T{tid}_{topic_labels[tid][:30]}" for tid in topic_ids]
    matrix.to_csv(args.output_dir / "city_topic_score_matrix.csv", encoding="utf-8-sig")

    summary = {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        "n_topics": len(topic_ids),
        "n_pages": len(page_weights),
        "n_cities": len(city_scores_df),
        "assignment_methods": method_counts.to_dict(),
        "rank_weight_formula": "1 / log2(rank + 1)",
        "theta_formula": "freq_{p,k} / sum_j freq_{p,j}",
        "topic_score_formula": "sum(w_{c,p} * theta_{p,k}) / sum(w_{c,p})",
        "inputs": {
            "assignments": str(args.assignments),
            "topics_merged": str(args.topics_merged),
            "topics_initial": str(args.topics_initial),
            "lineage": str(args.lineage),
        },
    }
    with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 保存主题关键词表
    kw_rows = [{"topic_id": t.topic_id, "label": t.label, "keywords": ", ".join(t.keywords)} for t in topics]
    pd.DataFrame(kw_rows).to_csv(args.output_dir / "topic_keywords_expanded.csv", index=False, encoding="utf-8-sig")

    print(f"\n完成。输出目录: {args.output_dir}")
    print("  - page_topic_weights.csv / .jsonl")
    print("  - city_topic_scores.csv")
    print("  - city_topic_scores_long.csv")
    print("  - city_topic_score_matrix.csv")


if __name__ == "__main__":
    main()
