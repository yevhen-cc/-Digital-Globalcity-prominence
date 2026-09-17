"""E3: iterative topic merge.

Primary: LLM pairwise merge (OpenAI-compatible API if OPENAI_API_KEY set).
Fallback: embedding cosine merge of topic keyword strings until |T| <= K.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def load_topics(path: Path) -> list[dict]:
    topics = json.loads(path.read_text(encoding="utf-8"))
    return [t for t in topics if int(t["topic_id"]) != -1]


def topic_repr(t: dict) -> str:
    kws = ", ".join(t.get("top_keywords") or [])
    return f"Topic {t['topic_id']}: {kws}"


def merge_by_embeddings(topics: list[dict], target_k: int, model_name: str) -> tuple[list[dict], list[dict]]:
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer(model_name)
    current = [
        {
            "topic_id": int(t["topic_id"]),
            "top_keywords": list(t.get("top_keywords") or []),
            "count": int(t.get("count") or 0),
            "members": [int(t["topic_id"])],
            "name": t.get("name", ""),
        }
        for t in topics
    ]
    log = []
    next_id = max(c["topic_id"] for c in current) + 1

    while len(current) > target_k:
        texts = [topic_repr(t) for t in current]
        emb = model.encode(texts, normalize_embeddings=True)
        sims = np.matmul(emb, emb.T)
        np.fill_diagonal(sims, -1.0)
        i, j = np.unravel_index(np.argmax(sims), sims.shape)
        if i > j:
            i, j = j, i
        a, b = current[i], current[j]
        # merge keywords by frequency order / unique preserve
        seen = []
        for kw in a["top_keywords"] + b["top_keywords"]:
            if kw not in seen:
                seen.append(kw)
        merged = {
            "topic_id": next_id,
            "top_keywords": seen[:15],
            "count": a["count"] + b["count"],
            "members": a["members"] + b["members"],
            "name": f"merged_{a['topic_id']}_{b['topic_id']}",
        }
        log.append(
            {
                "merged_topic_ids": [a["topic_id"], b["topic_id"]],
                "reason": f"embedding_cosine={float(sims[i, j]):.4f}",
                "new_topic_id": next_id,
                "new_topic_representation": merged["top_keywords"],
            }
        )
        current = [c for k, c in enumerate(current) if k not in (i, j)]
        current.append(merged)
        next_id += 1

    return current, log


def remap_assignments(doc_topics_path: Path, merge_log: list[dict], out_path: Path):
    """Map old topic ids through merge chain to final ids."""
    parent = {}
    for step in merge_log:
        new_id = step["new_topic_id"]
        for old in step["merged_topic_ids"]:
            parent[old] = new_id

    def find(x: int) -> int:
        while x in parent:
            x = parent[x]
        return x

    with doc_topics_path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            row = json.loads(line)
            tid = int(row["topic_id"])
            if tid != -1:
                row["topic_id_raw"] = tid
                row["topic_id"] = find(tid)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", type=Path, required=True)
    ap.add_argument("--doc-topics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target-k", type=int, default=25)
    ap.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    topics = load_topics(args.topics)
    if len(topics) <= args.target_k:
        merged, log = topics, []
        # normalize shape
        merged = [
            {
                "topic_id": int(t["topic_id"]),
                "top_keywords": t.get("top_keywords") or [],
                "count": int(t.get("count") or 0),
                "members": [int(t["topic_id"])],
                "name": t.get("name", ""),
            }
            for t in topics
        ]
        # copy assignments
        out_assign = args.out / "doc_topics_merged.jsonl"
        out_assign.write_text(args.doc_topics.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        # Prefer embedding merge unless API key present (LLM path can be added later)
        _ = os.getenv("OPENAI_API_KEY")
        merged, log = merge_by_embeddings(topics, args.target_k, args.embedding_model)
        remap_assignments(args.doc_topics, log, args.out / "doc_topics_merged.jsonl")

    (args.out / "topics_merged.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out / "merge_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report = {
        "n_topics_in": len(topics),
        "n_topics_out": len(merged),
        "target_k": args.target_k,
        "n_merge_steps": len(log),
        "method": "embedding_cosine_fallback",
    }
    (args.out / "merge_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
