"""E4–E5: page–topic weights + Google-rank city topic scores S_{c,k}.

Follows Word scheme sections 三–五. Does NOT map to world-model dimensions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


WORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\W\d_]+", re.UNICODE)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def rank_weight(rank: int) -> float:
    """Scheme §四: higher for top ranks, nonlinear decay, never fully zero."""
    return 1.0 / math.log2(int(rank) + 1.0)


def keyword_hits(text_lower: str, tokens: Counter, keywords: list[str]) -> float:
    score = 0.0
    for kw in keywords:
        k = (kw or "").lower().strip()
        if not k:
            continue
        if " " in k or "_" in k:
            phrase = k.replace("_", " ")
            score += text_lower.count(phrase)
        else:
            score += float(tokens.get(k, 0))
    return score


def page_topic_weights(
    pages: list[dict],
    docs: list[dict],
    doc_topics: list[dict],
    topics: list[dict],
) -> dict[str, dict[int, float]]:
    doc_topic_map = {d["doc_id"]: int(d["topic_id"]) for d in doc_topics}
    docs_by_page: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        docs_by_page[d["page_id"]].append(d)

    topic_kws = {
        int(t["topic_id"]): [str(x) for x in (t.get("top_keywords") or [])][:15]
        for t in topics
        if int(t["topic_id"]) != -1
    }

    out: dict[str, dict[int, float]] = {}
    for p in pages:
        pid = p["page_id"]
        page_docs = docs_by_page.get(pid, [])
        text = " ".join(d.get("text") or "" for d in page_docs)
        text_lower = text.lower()
        tokens = Counter(WORD_RE.findall(text_lower))

        scores: dict[int, float] = {}
        for tid, kws in topic_kws.items():
            s = keyword_hits(text_lower, tokens, kws)
            if s > 0:
                scores[tid] = s

        if not scores:
            fb = Counter()
            for d in page_docs:
                tid = doc_topic_map.get(d["doc_id"], -1)
                if tid != -1:
                    fb[tid] += 1
            scores = {k: float(v) for k, v in fb.items()}

        total = sum(scores.values())
        out[pid] = {} if total <= 0 else {k: v / total for k, v in scores.items()}
    return out


def city_topic_scores(
    pages: list[dict],
    page_weights: dict[str, dict[int, float]],
) -> dict[str, dict[int, float]]:
    by_city: dict[str, list[dict]] = defaultdict(list)
    for p in pages:
        by_city[p["city_id"]].append(p)

    result: dict[str, dict[int, float]] = {}
    for city, plist in by_city.items():
        agg: dict[int, float] = defaultdict(float)
        denom = 0.0
        for p in plist:
            rw = rank_weight(p["rank"])
            denom += rw
            for tid, w in page_weights.get(p["page_id"], {}).items():
                agg[tid] += rw * w
        if denom <= 0:
            result[city] = {}
        else:
            # city-internal standardization (scheme §五)
            result[city] = {tid: val / denom for tid, val in agg.items()}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--doc-topics", type=Path, required=True)
    ap.add_argument("--topics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pages = load_jsonl(args.pages)
    docs = load_jsonl(args.docs)
    doc_topics = load_jsonl(args.doc_topics)
    topics = json.loads(args.topics.read_text(encoding="utf-8"))
    topics = [t for t in topics if int(t["topic_id"]) != -1]

    pweights = page_topic_weights(pages, docs, doc_topics, topics)
    cscores = city_topic_scores(pages, pweights)

    topic_ids = sorted({int(t["topic_id"]) for t in topics})

    (args.out / "page_topic_weights.json").write_text(
        json.dumps(
            {pid: {str(k): v for k, v in w.items()} for pid, w in pweights.items()},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (args.out / "city_topic_scores.json").write_text(
        json.dumps(
            {c: {str(k): v for k, v in s.items()} for c, s in cscores.items()},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    with (args.out / "city_topic_scores.csv").open("w", encoding="utf-8", newline="") as f:
        fields = ["city_id", *[str(t) for t in topic_ids], "row_sum"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for city in sorted(cscores):
            row = {"city_id": city}
            s = 0.0
            for tid in topic_ids:
                val = float(cscores[city].get(tid, 0.0))
                row[str(tid)] = round(val, 6)
                s += val
            row["row_sum"] = round(s, 6)
            w.writerow(row)

    unassigned = sum(1 for v in pweights.values() if not v)
    row_sums = []
    for city, sc in cscores.items():
        row_sums.append(sum(sc.values()))

    report = {
        "stage": "E4-E5",
        "scheme": "sections 三–五",
        "n_pages": len(pages),
        "n_cities": len(cscores),
        "n_topics": len(topic_ids),
        "unassigned_pages": unassigned,
        "unassigned_page_rate": unassigned / max(len(pages), 1),
        "city_row_sum_min": min(row_sums) if row_sums else None,
        "city_row_sum_max": max(row_sums) if row_sums else None,
        "city_row_sum_mean": sum(row_sums) / len(row_sums) if row_sums else None,
        "rank_weight_formula": "1/log2(rank+1)",
        "outputs": [
            "page_topic_weights.json",
            "city_topic_scores.json",
            "city_topic_scores.csv",
        ],
    }
    (args.out / "score_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
