"""E3 (scheme §二): LLM iterative pairwise topic merge.

Starts from BERTopic initial topics (K0) and repeatedly asks an LLM to merge
the two most redundant topics until |T| <= target_k (default 25).

Requires an OpenAI-compatible endpoint via env:
  OPENAI_API_KEY
  OPENAI_BASE_URL   (optional, e.g. https://api.deepseek.com/v1)
  OPENAI_MODEL      (optional, default gpt-4o-mini)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


def load_topics(path: Path) -> list[dict]:
    topics = json.loads(path.read_text(encoding="utf-8"))
    return [t for t in topics if int(t["topic_id"]) != -1]


def format_topics_block(topics: list[dict]) -> str:
    lines = []
    for i, t in enumerate(topics, start=1):
        kws = ", ".join(t.get("top_keywords") or [])
        lines.append(f"{i}. keywords: {kws}")
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You are an expert in topic modeling. "
    "You are given a list of topics from city-related web text. "
    "Each topic is represented by its top keywords. "
    "Identify the two most semantically overlapping topics that should be merged. "
    "Only merge if they are clearly redundant. "
    "Output STRICT JSON only with keys: "
    "merged_topic_ids (array of two 1-based indices), reason (string), "
    "new_topic_representation (array of keywords)."
)


def build_user_prompt(topics: list[dict]) -> str:
    return (
        "Identify the two most semantically overlapping topics that should be merged.\n"
        "Return JSON only.\n\n"
        f"Topics:\n{format_topics_block(topics)}"
    )


def chat_completion(messages: list[dict], model: str, base_url: str, api_key: str) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def parse_llm_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def merge_once_llm(topics: list[dict], model: str, base_url: str, api_key: str) -> dict:
    content = chat_completion(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(topics)},
        ],
        model=model,
        base_url=base_url,
        api_key=api_key,
    )
    obj = parse_llm_json(content)
    ids = obj.get("merged_topic_ids") or obj.get("indices") or []
    if len(ids) != 2:
        raise ValueError(f"LLM did not return two indices: {obj}")
    # accept 1-based indices into current list
    i, j = int(ids[0]), int(ids[1])
    if min(i, j) < 1 or max(i, j) > len(topics):
        raise ValueError(f"indices out of range: {ids} for n={len(topics)}")
    return {
        "idx_a": i - 1,
        "idx_b": j - 1,
        "reason": obj.get("reason", ""),
        "new_topic_representation": obj.get("new_topic_representation")
        or obj.get("keywords")
        or [],
        "raw": obj,
    }


def remap_assignments(doc_topics_path: Path, merge_log: list[dict], out_path: Path):
    parent = {}
    for step in merge_log:
        new_id = step["new_topic_id"]
        for old in step["merged_topic_ids"]:
            parent[int(old)] = int(new_id)

    def find(x: int) -> int:
        while x in parent:
            x = parent[x]
        return x

    with doc_topics_path.open(encoding="utf-8") as fin, out_path.open(
        "w", encoding="utf-8"
    ) as fout:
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
    ap.add_argument("--sleep", type=float, default=0.5)
    ap.add_argument("--max-retries", type=int, default=3)
    args = ap.parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY is not set. Set it (and optionally OPENAI_BASE_URL / OPENAI_MODEL) then rerun."
        )
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

    args.out.mkdir(parents=True, exist_ok=True)
    current = [
        {
            "topic_id": int(t["topic_id"]),
            "top_keywords": list(t.get("top_keywords") or []),
            "count": int(t.get("count") or 0),
            "members": [int(t["topic_id"])],
            "name": t.get("name", ""),
        }
        for t in load_topics(args.topics)
    ]
    log = []
    next_id = max(c["topic_id"] for c in current) + 1
    step = 0

    while len(current) > args.target_k:
        step += 1
        print(f"[E3-LLM] step {step}: n_topics={len(current)} -> merge one pair", flush=True)
        last_err = None
        decision = None
        for attempt in range(1, args.max_retries + 1):
            try:
                decision = merge_once_llm(current, model=model, base_url=base_url, api_key=api_key)
                break
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, KeyError) as e:
                last_err = e
                print(f"  retry {attempt}/{args.max_retries}: {e}", flush=True)
                time.sleep(args.sleep * attempt)
        if decision is None:
            raise SystemExit(f"LLM merge failed: {last_err}")

        i, j = decision["idx_a"], decision["idx_b"]
        if i > j:
            i, j = j, i
        a, b = current[i], current[j]
        new_kws = [str(x) for x in decision["new_topic_representation"]][:15]
        if not new_kws:
            seen = []
            for kw in a["top_keywords"] + b["top_keywords"]:
                if kw not in seen:
                    seen.append(kw)
            new_kws = seen[:15]

        merged = {
            "topic_id": next_id,
            "top_keywords": new_kws,
            "count": a["count"] + b["count"],
            "members": a["members"] + b["members"],
            "name": f"llm_merged_{a['topic_id']}_{b['topic_id']}",
        }
        log.append(
            {
                "merged_topic_ids": [a["topic_id"], b["topic_id"]],
                "merged_list_indices_1based": [i + 1, j + 1],
                "reason": decision["reason"],
                "new_topic_id": next_id,
                "new_topic_representation": new_kws,
                "raw": decision["raw"],
            }
        )
        current = [c for k, c in enumerate(current) if k not in (i, j)]
        current.append(merged)
        next_id += 1
        time.sleep(args.sleep)

    (args.out / "topics_merged.json").write_text(
        json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out / "merge_log.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    remap_assignments(args.doc_topics, log, args.out / "doc_topics_merged.jsonl")
    report = {
        "method": "llm_iterative_pairwise_merge",
        "model": model,
        "base_url": base_url,
        "n_topics_in": len(load_topics(args.topics)),
        "n_topics_out": len(current),
        "target_k": args.target_k,
        "n_merge_steps": len(log),
    }
    (args.out / "merge_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
