"""
LLM 迭代合并相似主题（第二阶段）
按 要求 文档：基于 BERTopic 初始主题的 top-10 关键词，迭代调用 LLM 合并至目标主题数。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
DEFAULT_TARGET_TOPICS = 25
MAX_KEYWORDS = 10

def safe_print(msg: str) -> None:
    text = msg + "\n"
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(text.encode(encoding, errors="replace"))
    sys.stdout.flush()


SYSTEM_PROMPT = """You are an expert in topic modeling.
You are given a list of topics from city-related web text. Each topic is represented by its top keywords.
Identify the two most semantically overlapping topics that should be merged.
Output the indices of the two topics and provide a combined topic representation.
Only merge if they are clearly redundant.

Respond in JSON with exactly these fields:
- merged_topic_ids: array of exactly two integers — the 1-based list positions of topics to merge
- reason: brief explanation of why these two topics are redundant
- new_topic_label: a short descriptive label for the merged topic (3-6 words)
- new_topic_representation: array of up to 10 keywords for the merged topic, ordered by importance"""


@dataclass
class TopicNode:
    topic_id: int
    keywords: list[str]
    label: str
    count: int
    source_ids: set[int] = field(default_factory=set)

    def keyword_str(self) -> str:
        return ", ".join(self.keywords[:MAX_KEYWORDS])


def load_initial_topics(topics_csv: Path) -> list[TopicNode]:
    df = pd.read_csv(topics_csv)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["topic_id"] != -1].copy()
    df = df.sort_values("topic_id")

    nodes: list[TopicNode] = []
    for _, row in df.iterrows():
        kw_cols = [f"kw_{i}" for i in range(1, MAX_KEYWORDS + 1)]
        keywords = [
            str(row[c]).strip()
            for c in kw_cols
            if c in row and pd.notna(row[c]) and str(row[c]).strip()
        ]
        if not keywords and "top_keywords" in row and pd.notna(row["top_keywords"]):
            keywords = [k.strip() for k in str(row["top_keywords"]).split(",") if k.strip()]

        tid = int(row["topic_id"])
        nodes.append(
            TopicNode(
                topic_id=tid,
                keywords=keywords[:MAX_KEYWORDS],
                label=str(row.get("name", f"topic_{tid}")),
                count=int(row.get("count", 0)),
                source_ids={tid},
            )
        )
    return nodes


def format_topics_for_prompt(topics: list[TopicNode]) -> str:
    lines = []
    for i, topic in enumerate(topics, start=1):
        lines.append(f"{i}. keywords: {topic.keyword_str()}")
    return "\n".join(lines)


def call_llm_merge(
    client: OpenAI,
    model: str,
    topics: list[TopicNode],
    iteration: int,
) -> dict[str, Any]:
    user_prompt = (
        "Topics:\n"
        f"{format_topics_for_prompt(topics)}\n\n"
        "Identify the two most semantically overlapping topics from the numbered list above "
        "that should be merged. Return JSON only."
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError(f"迭代 {iteration}: LLM 返回空内容")
    return json.loads(content)


def validate_merge_response(
    result: dict[str, Any],
    n_topics: int,
) -> tuple[int, int, str, str, list[str]]:
    merged_ids = result.get("merged_topic_ids")
    if not isinstance(merged_ids, list) or len(merged_ids) != 2:
        raise ValueError(f"merged_topic_ids 格式错误: {merged_ids}")

    pos_a, pos_b = int(merged_ids[0]), int(merged_ids[1])
    if pos_a == pos_b:
        raise ValueError("不能合并同一个主题")
    if not (1 <= pos_a <= n_topics) or not (1 <= pos_b <= n_topics):
        raise ValueError(f"主题编号越界: {pos_a}, {pos_b} (共 {n_topics} 个)")

    reason = str(result.get("reason", "")).strip()
    label = str(result.get("new_topic_label", "")).strip()
    keywords = result.get("new_topic_representation", [])
    if not isinstance(keywords, list) or not keywords:
        raise ValueError("new_topic_representation 不能为空")
    keywords = [str(k).strip() for k in keywords if str(k).strip()][:MAX_KEYWORDS]

    return pos_a, pos_b, reason, label, keywords


def apply_merge(
    topics: list[TopicNode],
    pos_a: int,
    pos_b: int,
    label: str,
    keywords: list[str],
    next_id: int,
) -> tuple[list[TopicNode], TopicNode, int]:
    topic_a = topics[pos_a - 1]
    topic_b = topics[pos_b - 1]

    merged = TopicNode(
        topic_id=next_id,
        keywords=keywords,
        label=label,
        count=topic_a.count + topic_b.count,
        source_ids=topic_a.source_ids | topic_b.source_ids,
    )

    remaining = [t for i, t in enumerate(topics, start=1) if i not in (pos_a, pos_b)]
    remaining.append(merged)
    return remaining, merged, next_id + 1


def build_origin_mapping(final_topics: list[TopicNode]) -> dict[str, list[int]]:
    mapping: dict[str, list[int]] = {}
    for topic in final_topics:
        mapping[str(topic.topic_id)] = sorted(topic.source_ids)
    return mapping


def renumber_topics_by_count(topics: list[TopicNode]) -> tuple[list[TopicNode], dict[int, int]]:
    """按文档数降序重编号为 0..n-1，返回新主题列表与 old_id->new_id 映射。"""
    sorted_topics = sorted(topics, key=lambda t: (-t.count, t.topic_id))
    id_map: dict[int, int] = {}
    renumbered: list[TopicNode] = []
    for new_id, topic in enumerate(sorted_topics):
        id_map[topic.topic_id] = new_id
        renumbered.append(
            TopicNode(
                topic_id=new_id,
                keywords=topic.keywords,
                label=topic.label,
                count=topic.count,
                source_ids=topic.source_ids,
            )
        )
    return renumbered, id_map


def build_bertopic_to_final_map(final_topics: list[TopicNode]) -> dict[int, int]:
    """原始 BERTopic topic_id -> 合并后 topic_id"""
    result: dict[int, int] = {}
    for topic in final_topics:
        for src in topic.source_ids:
            result[src] = topic.topic_id
    return result


def remap_documents(
    assignments_path: Path,
    bertopic_map: dict[int, int],
    output_path: Path,
) -> pd.DataFrame:
    records = []
    with assignments_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            orig = int(row["topic_id"])
            if orig == -1:
                row["topic_id_merged"] = -1
                row["topic_id_original"] = -1
            else:
                row["topic_id_original"] = orig
                row["topic_id_merged"] = bertopic_map.get(orig, orig)
            records.append(row)

    df = pd.DataFrame(records)
    df.to_json(output_path, orient="records", lines=True, force_ascii=False)
    return df


def save_checkpoint(
    path: Path,
    topics: list[TopicNode],
    history: list[dict],
    next_id: int,
    iteration: int,
) -> None:
    payload = {
        "iteration": iteration,
        "next_id": next_id,
        "topics": [
            {
                **{k: v for k, v in asdict(t).items() if k != "source_ids"},
                "source_ids": sorted(t.source_ids),
            }
            for t in topics
        ],
        "history": history,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_checkpoint(path: Path) -> tuple[list[TopicNode], list[dict], int, int] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    topics = [
        TopicNode(
            topic_id=t["topic_id"],
            keywords=t["keywords"],
            label=t["label"],
            count=t["count"],
            source_ids=set(t["source_ids"]),
        )
        for t in data["topics"]
    ]
    return topics, data["history"], data["next_id"], data["iteration"]


def topics_to_dataframe(topics: list[TopicNode]) -> pd.DataFrame:
    rows = []
    for t in sorted(topics, key=lambda x: -x.count):
        row = {
            "topic_id": t.topic_id,
            "count": t.count,
            "label": t.label,
            "top_keywords": t.keyword_str(),
            "source_bertopic_ids": ", ".join(str(s) for s in sorted(t.source_ids)),
        }
        for i, kw in enumerate(t.keywords[:MAX_KEYWORDS], start=1):
            row[f"kw_{i}"] = kw
        rows.append(row)
    return pd.DataFrame(rows)


def run_merge_loop(
    client: OpenAI,
    model: str,
    initial_topics: list[TopicNode],
    target_k: int,
    output_dir: Path,
    max_retries: int = 3,
    sleep_seconds: float = 1.0,
) -> tuple[list[TopicNode], list[dict]]:
    checkpoint_path = output_dir / "checkpoint.json"
    history_path = output_dir / "merge_history.jsonl"

    loaded = load_checkpoint(checkpoint_path)
    if loaded:
        topics, history, next_id, start_iter = loaded
        print(f"从检查点恢复：迭代 {start_iter}，当前 {len(topics)} 个主题")
    else:
        topics = list(initial_topics)
        history = []
        next_id = max(t.topic_id for t in topics) + 1
        start_iter = 0

    iteration = start_iter
    while len(topics) > target_k:
        iteration += 1
        print(f"\n--- 迭代 {iteration}: 当前 {len(topics)} 个主题，目标 <= {target_k} ---")

        last_error = None
        for attempt in range(1, max_retries + 1):
            try:
                result = call_llm_merge(client, model, topics, iteration)
                pos_a, pos_b, reason, label, keywords = validate_merge_response(
                    result, len(topics)
                )
                break
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                print(f"  尝试 {attempt}/{max_retries} 失败: {exc}")
                time.sleep(sleep_seconds * attempt)
        else:
            raise RuntimeError(f"迭代 {iteration} 多次重试后仍失败: {last_error}")

        topic_a = topics[pos_a - 1]
        topic_b = topics[pos_b - 1]
        topics, merged, next_id = apply_merge(
            topics, pos_a, pos_b, label, keywords, next_id
        )

        record = {
            "iteration": iteration,
            "n_topics_before": len(topics) + 1,
            "n_topics_after": len(topics),
            "merged_list_positions": [pos_a, pos_b],
            "merged_topic_ids": [topic_a.topic_id, topic_b.topic_id],
            "merged_source_bertopic_ids": sorted(topic_a.source_ids | topic_b.source_ids),
            "new_topic_id": merged.topic_id,
            "new_topic_label": label,
            "new_topic_representation": keywords,
            "reason": reason,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        history.append(record)

        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        save_checkpoint(checkpoint_path, topics, history, next_id, iteration)
        safe_print(
            f"  合并 #{pos_a}({topic_a.keyword_str()[:40]}...) + "
            f"#{pos_b}({topic_b.keyword_str()[:40]}...)"
        )
        safe_print(f"  -> 新主题 {merged.topic_id}: {label} | {merged.keyword_str()}")
        safe_print(f"  原因: {reason}")

        time.sleep(sleep_seconds)

    return topics, history


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM 迭代合并 BERTopic 相似主题")
    parser.add_argument(
        "--topics-csv",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "1bert_topic"
        / "output"
        / "topics_initial.csv",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "1bert_topic"
        / "output"
        / "document_topic_assignments.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    parser.add_argument("--target-k", type=int, default=DEFAULT_TARGET_TOPICS)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--reset", action="store_true", help="忽略检查点，从头开始")
    args = parser.parse_args()

    load_dotenv(Path(__file__).resolve().parent / ".env")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("请设置环境变量 OPENAI_API_KEY 或在 .env 文件中配置")

    model = args.model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.reset:
        for p in [args.output_dir / "checkpoint.json", args.output_dir / "merge_history.jsonl"]:
            if p.exists():
                p.unlink()

    print("1. 加载 BERTopic 初始主题...")
    initial_topics = load_initial_topics(args.topics_csv)
    print(f"   有效主题数: {len(initial_topics)}（已排除离群主题 -1）")
    print(f"   目标主题数 K*: {args.target_k}")
    print(f"   预计合并轮次: {max(0, len(initial_topics) - args.target_k)}")

    client = OpenAI(api_key=api_key)

    print(f"\n2. 开始 LLM 迭代合并（模型: {model}）...")
    final_topics, history = run_merge_loop(
        client=client,
        model=model,
        initial_topics=initial_topics,
        target_k=args.target_k,
        output_dir=args.output_dir,
    )

    print(f"\n3. 保存最终结果（{len(final_topics)} 个主题）...")
    final_topics, renumber_map = renumber_topics_by_count(final_topics)
    bertopic_map = build_bertopic_to_final_map(final_topics)
    # 若重编号改变了 topic_id，bertopic_map 已基于新 id 生成

    final_df = topics_to_dataframe(final_topics)
    final_df.to_csv(
        args.output_dir / "topics_merged.csv",
        index=False,
        encoding="utf-8-sig",
    )

    origin_map = build_origin_mapping(final_topics)
    with (args.output_dir / "topic_lineage.json").open("w", encoding="utf-8") as f:
        json.dump(origin_map, f, ensure_ascii=False, indent=2)
    with (args.output_dir / "bertopic_to_merged_map.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in sorted(bertopic_map.items())}, f, ensure_ascii=False, indent=2)
    with (args.output_dir / "renumber_map.json").open("w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in sorted(renumber_map.items())}, f, ensure_ascii=False, indent=2)

    remap_documents(
        args.assignments,
        bertopic_map,
        args.output_dir / "document_topic_assignments_merged.jsonl",
    )

    summary = {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        "model": model,
        "initial_topics": len(initial_topics),
        "final_topics": len(final_topics),
        "target_k": args.target_k,
        "merge_iterations": len(history),
        "topics_csv": str(args.topics_csv),
        "output_dir": str(args.output_dir),
    }
    with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n完成。输出目录: {args.output_dir}")
    print(f"  - topics_merged.csv")
    print(f"  - merge_history.jsonl")
    print(f"  - document_topic_assignments_merged.jsonl")


if __name__ == "__main__":
    main()
