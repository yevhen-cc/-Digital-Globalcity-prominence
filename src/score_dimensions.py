"""E4–E7: page-topic weights, rank weights, city topic scores, dimension mapping."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml


WORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\W\d_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in WORD_RE.findall(text or "")]


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def rank_weight(rank: int) -> float:
    """Nonlinear decaying weight; rank 1 highest, never fully zero."""
    return 1.0 / math.log2(rank + 1.0)


def build_topic_vocab(topics: list[dict], max_kw: int = 15) -> dict[int, set[str]]:
    vocab = {}
    for t in topics:
        tid = int(t["topic_id"])
        if tid == -1:
            continue
        kws = [k.lower() for k in t.get("top_keywords") or []][:max_kw]
        # also split multiword-ish tokens already single in BERTopic
        vocab[tid] = set(kws)
    return vocab


def page_topic_weights(
    pages: list[dict],
    docs: list[dict],
    doc_topics: list[dict],
    topic_vocab: dict[int, set[str]],
) -> dict[str, dict[int, float]]:
    """Return page_id -> {topic_id: weight} summing to 1 when possible."""
    doc_topic_map = {d["doc_id"]: int(d["topic_id"]) for d in doc_topics}
    docs_by_page: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        docs_by_page[d["page_id"]].append(d)

    page_weights: dict[str, dict[int, float]] = {}
    for p in pages:
        pid = p["page_id"]
        # Prefer keyword-frequency allocation over final topics
        text = " ".join(d["text"] for d in docs_by_page.get(pid, []))
        toks = tokenize(text)
        tf = Counter(toks)
        scores: dict[int, float] = {}
        for tid, vocab in topic_vocab.items():
            s = sum(tf[w] for w in vocab if w in tf)
            if s > 0:
                scores[tid] = float(s)
        if not scores:
            # fallback: use BERTopic doc assignments for chunks of this page
            fallback = Counter()
            for d in docs_by_page.get(pid, []):
                tid = doc_topic_map.get(d["doc_id"], -1)
                if tid != -1:
                    fallback[tid] += 1
            scores = {k: float(v) for k, v in fallback.items()}
        total = sum(scores.values())
        if total <= 0:
            page_weights[pid] = {}
        else:
            page_weights[pid] = {k: v / total for k, v in scores.items()}
    return page_weights


def city_topic_scores(
    pages: list[dict],
    page_weights: dict[str, dict[int, float]],
) -> dict[str, dict[int, float]]:
    city_pages: dict[str, list[dict]] = defaultdict(list)
    for p in pages:
        city_pages[p["city_id"]].append(p)

    out: dict[str, dict[int, float]] = {}
    for city, plist in city_pages.items():
        agg: dict[int, float] = defaultdict(float)
        denom = 0.0
        for p in plist:
            rw = rank_weight(int(p["rank"]))
            denom += rw
            for tid, w in page_weights.get(p["page_id"], {}).items():
                agg[tid] += rw * w
        if denom <= 0:
            out[city] = {}
        else:
            out[city] = {tid: val / denom for tid, val in agg.items()}
    return out


def dimension_texts(dim_cfg: dict) -> dict[str, str]:
    texts = {}
    for d in dim_cfg["dimensions"]:
        texts[d["id"]] = (
            f"{d['name']} ({d.get('name_zh','')}). "
            f"Inclusion: {d['inclusion'].strip()} "
            f"Exclusion: {d['exclusion'].strip()} "
            f"Keywords: {', '.join(d.get('keywords') or [])}."
        )
    return texts


def topic_texts(topics: list[dict]) -> dict[int, str]:
    texts = {}
    for t in topics:
        tid = int(t["topic_id"])
        if tid == -1:
            continue
        kws = ", ".join(t.get("top_keywords") or [])
        texts[tid] = f"Topic {tid}: {t.get('name','')}. Keywords: {kws}."
    return texts


def cosine_map(
    topic_text: dict[int, str],
    dim_text: dict[str, str],
    model_name: str,
    tau: float,
    top_m: int | None,
):
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer(model_name)
    topic_ids = sorted(topic_text)
    dim_ids = list(dim_text)
    t_emb = model.encode([topic_text[i] for i in topic_ids], normalize_embeddings=True)
    d_emb = model.encode([dim_text[i] for i in dim_ids], normalize_embeddings=True)
    sims = np.matmul(t_emb, d_emb.T)  # topics x dims

    mapping: dict[int, dict[str, float]] = {}
    for i, tid in enumerate(topic_ids):
        row = [(dim_ids[j], float(sims[i, j])) for j in range(len(dim_ids))]
        row = [(d, s if s >= tau else 0.0) for d, s in row]
        if top_m is not None:
            row_sorted = sorted(row, key=lambda x: x[1], reverse=True)
            keep = set(d for d, s in row_sorted[:top_m] if s > 0)
            row = [(d, s if d in keep else 0.0) for d, s in row]
        total = sum(s for _, s in row)
        if total <= 0:
            mapping[tid] = {d: 0.0 for d, _ in row}
        else:
            mapping[tid] = {d: s / total for d, s in row}
    return mapping


def city_dimension_scores(
    city_topics: dict[str, dict[int, float]],
    mapping: dict[int, dict[str, float]],
    dim_ids: list[str],
) -> dict[str, dict[str, float]]:
    out = {}
    for city, tscores in city_topics.items():
        dscore = {d: 0.0 for d in dim_ids}
        for tid, s in tscores.items():
            for d, m in mapping.get(int(tid), {}).items():
                dscore[d] += s * m
        out[city] = dscore
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=Path, required=True)
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--doc-topics", type=Path, required=True)
    ap.add_argument("--topics", type=Path, required=True)
    ap.add_argument("--dimensions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--top-m", type=int, default=2)
    ap.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pages = load_jsonl(args.pages)
    docs = load_jsonl(args.docs)
    doc_topics = load_jsonl(args.doc_topics)
    topics = json.loads(args.topics.read_text(encoding="utf-8"))
    dim_cfg = yaml.safe_load(args.dimensions.read_text(encoding="utf-8"))
    dim_ids = [d["id"] for d in dim_cfg["dimensions"]]

    vocab = build_topic_vocab(topics)
    pweights = page_topic_weights(pages, docs, doc_topics, vocab)
    ct = city_topic_scores(pages, pweights)
    mapping = cosine_map(
        topic_texts(topics),
        dimension_texts(dim_cfg),
        model_name=args.embedding_model,
        tau=args.tau,
        top_m=args.top_m,
    )
    cd = city_dimension_scores(ct, mapping, dim_ids)

    (args.out / "page_topic_weights.json").write_text(
        json.dumps({k: {str(kk): vv for kk, vv in v.items()} for k, v in pweights.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out / "city_topic_scores.json").write_text(
        json.dumps({k: {str(kk): vv for kk, vv in v.items()} for k, v in ct.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out / "topic_dimension_mapping.json").write_text(
        json.dumps({str(k): v for k, v in mapping.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out / "city_dimension_scores.json").write_text(
        json.dumps(cd, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # convenient CSV
    import csv

    with (args.out / "city_dimension_scores.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["city_id", *dim_ids])
        w.writeheader()
        for city, scores in sorted(cd.items()):
            row = {"city_id": city}
            row.update({d: round(scores[d], 6) for d in dim_ids})
            w.writerow(row)

    report = {
        "n_pages": len(pages),
        "n_cities": len(ct),
        "tau": args.tau,
        "top_m": args.top_m,
        "unassigned_pages": sum(1 for v in pweights.values() if not v),
    }
    (args.out / "score_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
