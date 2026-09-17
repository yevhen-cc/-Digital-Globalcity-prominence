# -*- coding: utf-8 -*-
"""Page-file → MiniLM-sized chunks → embed ALL text → HDBSCAN topics.

Unlike the old doc pipeline (whole page <5000 words as one doc, MiniLM truncates
to ~256 tokens), EVERY page is split into short chunks so each chunk fits the
encoder window. Clustering is over chunks; keywords (impression units) that
appear inside a chunk inherit that chunk's topic.

Run id suggestion: page_chunk_fullencode_v1
Does NOT overwrite down_v2 / best_mcs65_eom / unit_ctx_minilm_v1.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

PIPE = Path(__file__).resolve().parents[1]
ROOT = PIPE.parent
sys.path.insert(0, str(PIPE / "src"))

from run_doc_bertopic import (  # noqa: E402
    DEFAULT_ZIP,
    DocRecord,
    iter_pages,
    page_id_of,
    split_chunks,
    word_count,
)
from select_best_doc_clustering import metrics_for_labels  # noqa: E402
from select_best_unit_clustering import encode_local, write_trials_csv  # noqa: E402

OUTPUT_ROOT = PIPE / "output" / "bertopic"
DEFAULT_CFG = PIPE / "configs" / "doc_bertopic.yaml"
DEFAULT_UNITS = PIPE / "output" / "bertopic" / "runs" / "unit_select_v1" / "units_filtered.jsonl"


@dataclass
class ChunkRec:
    chunk_id: str
    page_id: str
    city_id: str
    city_name: str
    rank: int
    url: str
    chunk_index: int
    chunk_total: int
    text: str
    word_count: int
    source_file: str


def build_fullencode_chunks(
    zip_path: Path,
    *,
    min_chars: int = 300,
    chunk_words: int = 180,
    chunk_min_words: int = 40,
    max_pages_per_city: int | None = None,
) -> tuple[list[ChunkRec], dict]:
    """Split EVERY kept page into MiniLM-sized windows (always chunk if long enough)."""
    docs: list[ChunkRec] = []
    stats = {
        "total_pages": 0,
        "skipped_short": 0,
        "pages_kept": 0,
        "single_chunk_pages": 0,
        "multi_chunk_pages": 0,
        "total_chunks": 0,
        "chunk_words": chunk_words,
        "chunk_min_words": chunk_min_words,
        "note": "All pages split so each chunk fits MiniLM (~256 wordpieces); not only >5000-word pages.",
    }
    for page in iter_pages(zip_path, max_pages_per_city):
        stats["total_pages"] += 1
        text = (page.get("text") or "").strip()
        if len(text) < min_chars:
            stats["skipped_short"] += 1
            continue
        stats["pages_kept"] += 1
        city_id = str(page.get("city_id") or "")
        city_name = str(page.get("city_name") or city_id)
        rank = int(page.get("rank") or 0)
        url = str(page.get("url") or "")
        pid = page_id_of(city_id, rank, url)
        wc = word_count(text)
        if wc <= chunk_words:
            chunks = [text]
            stats["single_chunk_pages"] += 1
        else:
            chunks = split_chunks(text, chunk_words, chunk_min_words)
            stats["multi_chunk_pages"] += 1
        total = len(chunks)
        for ci, chunk in enumerate(chunks):
            docs.append(
                ChunkRec(
                    chunk_id=f"{pid}__c{ci:03d}",
                    page_id=pid,
                    city_id=city_id,
                    city_name=city_name,
                    rank=rank,
                    url=url,
                    chunk_index=ci,
                    chunk_total=total,
                    text=chunk,
                    word_count=word_count(chunk),
                    source_file=str(page.get("_source_file") or ""),
                )
            )
    stats["total_chunks"] = len(docs)
    return docs, stats


def link_units_to_chunks(
    chunks: list[ChunkRec],
    labels: np.ndarray,
    units_path: Path,
) -> tuple[dict[int, Counter[str]], list[dict], dict]:
    """Assign filtered units to chunks by page_id + unit_text substring match."""
    by_page_chunks: dict[str, list[tuple[int, ChunkRec, str]]] = defaultdict(list)
    for i, ch in enumerate(chunks):
        by_page_chunks[ch.page_id].append((i, ch, ch.text.lower()))

    topic_kw: dict[int, Counter[str]] = defaultdict(Counter)
    chunk_kw_rows: list[dict] = []
    n_units = 0
    n_linked = 0
    n_unlinked = 0

    # also build occurrence-style rows
    occ_rows: list[dict] = []

    with units_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            n_units += 1
            pid = o.get("page_id") or ""
            unit = (o.get("unit_text") or "").strip()
            if not pid or not unit:
                n_unlinked += 1
                continue
            ul = unit.lower()
            cands = by_page_chunks.get(pid) or []
            hit_i = None
            # prefer source_sentence containment
            sent = (o.get("source_sentence") or "").strip().lower()
            for i, ch, text_l in cands:
                if sent and sent in text_l:
                    hit_i = i
                    break
            if hit_i is None:
                for i, ch, text_l in cands:
                    if ul in text_l:
                        hit_i = i
                        break
            if hit_i is None:
                n_unlinked += 1
                continue
            tid = int(labels[hit_i])
            n_linked += 1
            ch = chunks[hit_i]
            if tid >= 0:
                topic_kw[tid][unit] += 1
            occ_rows.append(
                {
                    **{k: o.get(k) for k in (
                        "unit_id", "unit_text", "page_id", "city_id", "city_name",
                        "rank", "url", "source_sentence", "source_file",
                    )},
                    "chunk_id": ch.chunk_id,
                    "chunk_index": ch.chunk_index,
                    "topic_id": tid,
                }
            )

    # per-chunk keyword bags for linked units
    by_chunk_units: dict[str, Counter[str]] = defaultdict(Counter)
    for r in occ_rows:
        if int(r["topic_id"]) >= 0:
            by_chunk_units[r["chunk_id"]][r["unit_text"]] += 1

    for i, ch in enumerate(chunks):
        tid = int(labels[i])
        kws = by_chunk_units.get(ch.chunk_id) or Counter()
        chunk_kw_rows.append(
            {
                "chunk_id": ch.chunk_id,
                "page_id": ch.page_id,
                "city_id": ch.city_id,
                "topic_id": tid,
                "word_count": ch.word_count,
                "n_keywords": len(kws),
                "keywords": ", ".join(u for u, _ in kws.most_common(20)),
            }
        )

    stats = {
        "n_unit_rows": n_units,
        "n_linked": n_linked,
        "n_unlinked": n_unlinked,
        "link_rate": round(n_linked / n_units, 4) if n_units else 0,
    }
    return topic_kw, occ_rows, {"chunk_rows": chunk_kw_rows, **stats}


def export_topics(topic_kw: dict[int, Counter[str]], chunk_labels: np.ndarray, out_dir: Path) -> list[dict]:
    size = Counter(int(x) for x in chunk_labels if int(x) >= 0)
    rows = []
    for tid in sorted(topic_kw):
        if tid < 0:
            continue
        ranked = topic_kw[tid].most_common(20)
        rows.append(
            {
                "topic_id": tid,
                "name": f"{tid}_{'_'.join(u for u, _ in ranked[:4])}",
                "n_chunks": int(size.get(tid, 0)),
                "n_unique_units": len(topic_kw[tid]),
                "n_occurrences": int(sum(topic_kw[tid].values())),
                "representative_keywords": [{"unit": u, "score": float(c)} for u, c in ranked],
                "top_units_by_freq": [{"unit": u, "freq": c} for u, c in ranked],
            }
        )
    # topics with chunks but no linked keywords
    for tid, n in size.items():
        if tid not in topic_kw:
            rows.append(
                {
                    "topic_id": tid,
                    "name": f"{tid}_empty",
                    "n_chunks": int(n),
                    "n_unique_units": 0,
                    "n_occurrences": 0,
                    "representative_keywords": [],
                    "top_units_by_freq": [],
                }
            )
    rows.sort(key=lambda r: r["topic_id"])
    (out_dir / "topics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "topics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["topic_id", "name", "n_chunks", "n_unique_units", "n_occurrences", "top_units"],
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "topic_id": r["topic_id"],
                    "name": r["name"],
                    "n_chunks": r["n_chunks"],
                    "n_unique_units": r["n_unique_units"],
                    "n_occurrences": r["n_occurrences"],
                    "top_units": ", ".join(x["unit"] for x in r["top_units_by_freq"][:8]),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--units", type=Path, default=DEFAULT_UNITS)
    ap.add_argument("--run-id", type=str, default="page_chunk_fullencode_v1")
    ap.add_argument("--chunk-words", type=int, default=180)
    ap.add_argument("--chunk-min-words", type=int, default=40)
    ap.add_argument("--mcs-min", type=int, default=15)
    ap.add_argument("--mcs-max", type=int, default=100)
    ap.add_argument("--mcs-step", type=int, default=5)
    ap.add_argument("--max-pages-per-city", type=int, default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = OUTPUT_ROOT / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "EXP").write_text(
        "Page file → MiniLM-window chunks → full-text embed → HDBSCAN\n"
        "Keywords linked from impression units inside each chunk.\n",
        encoding="utf-8",
    )

    print("1. Build MiniLM-sized chunks from every page...", flush=True)
    chunks, prep = build_fullencode_chunks(
        args.zip,
        min_chars=int(cfg.get("min_chars", 300)),
        chunk_words=args.chunk_words,
        chunk_min_words=args.chunk_min_words,
        max_pages_per_city=args.max_pages_per_city,
    )
    print(f"   prep={prep}", flush=True)
    (out_dir / "prep_stats.json").write_text(json.dumps(prep, indent=2), encoding="utf-8")
    with (out_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(asdict(ch), ensure_ascii=False) + "\n")

    texts = [ch.text for ch in chunks]
    emb_path = out_dir / "embeddings.npy"
    umap_path = out_dir / "umap_embeddings.npy"
    if emb_path.exists() and np.load(emb_path).shape[0] == len(texts):
        print(f"2. reuse {emb_path}", flush=True)
        emb_hi = np.load(emb_path)
    else:
        print(f"2. embed {len(texts)} chunks (local MiniLM)...", flush=True)
        emb_hi = encode_local(texts, cfg["embedding_model"], int(cfg.get("embedding_batch_size", 64)))
        np.save(emb_path, emb_hi)

    from hdbscan import HDBSCAN
    from umap import UMAP

    umap_cfg = dict(cfg["umap"])
    if umap_path.exists() and np.load(umap_path).shape[0] == len(texts):
        print(f"3. reuse {umap_path}", flush=True)
        emb_lo = np.load(umap_path)
    else:
        print(f"3. UMAP once: {umap_cfg}", flush=True)
        emb_lo = UMAP(**umap_cfg).fit_transform(emb_hi)
        np.save(umap_path, emb_lo)

    print("4. HDBSCAN sweep (no target K)...", flush=True)
    trials = []
    best = None
    table_path = out_dir / "model_selection_table.csv"
    for method in ("eom", "leaf"):
        for mcs in range(args.mcs_min, args.mcs_max + 1, args.mcs_step):
            hp = {
                "min_cluster_size": mcs,
                "cluster_selection_method": method,
                "metric": "euclidean",
                "prediction_data": False,
            }
            name = f"mcs{mcs}_{method}"
            labels = HDBSCAN(**hp).fit_predict(emb_lo)
            metrics = metrics_for_labels(labels, emb_hi, emb_lo)
            row = {"run_name": name, **hp, **metrics}
            trials.append(row)
            print(
                f"  {name:16s}  K={row['n_topics']:3d}  out={row['outlier_ratio']:.3f}  "
                f"sil={row['silhouette_sbert_cosine']}  dbcv={row['dbcv_umap']}  "
                f"score={row['selection_score']}",
                flush=True,
            )
            write_trials_csv(table_path, trials)
            if best is None or row["selection_score"] > best[1]["selection_score"]:
                best = (labels.copy(), row, hp)
                np.save(out_dir / "best_labels.npy", best[0])

    assert best is not None
    best_labels, best_row, best_hp = best
    np.save(out_dir / "best_labels.npy", best_labels)
    write_trials_csv(table_path, trials)
    (out_dir / "best_params.json").write_text(
        json.dumps({"hdbscan": best_hp, "metrics": best_row}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "model_selection_report.json").write_text(
        json.dumps(
            {
                "run_id": args.run_id,
                "prep": prep,
                "best": best_row,
                "runners_up": sorted(trials, key=lambda x: -x["selection_score"])[:8],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    with (out_dir / "chunk_topics.jsonl").open("w", encoding="utf-8") as f:
        for ch, tid in zip(chunks, best_labels):
            f.write(
                json.dumps(
                    {
                        "chunk_id": ch.chunk_id,
                        "page_id": ch.page_id,
                        "city_id": ch.city_id,
                        "city_name": ch.city_name,
                        "rank": ch.rank,
                        "url": ch.url,
                        "chunk_index": ch.chunk_index,
                        "chunk_total": ch.chunk_total,
                        "word_count": ch.word_count,
                        "topic_id": int(tid),
                        "text_preview": ch.text[:240],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print("5. Link impression-unit keywords into chunks/topics...", flush=True)
    topic_kw, occ_rows, link_meta = link_units_to_chunks(chunks, best_labels, args.units)
    chunk_rows = link_meta.pop("chunk_rows")
    links = out_dir / "links"
    links.mkdir(exist_ok=True)
    with (links / "occurrence_topics.jsonl").open("w", encoding="utf-8") as f:
        for r in occ_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (links / "chunk_to_topic_keywords.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(chunk_rows[0].keys()))
        w.writeheader()
        w.writerows(chunk_rows)

    # keyword → topic majority
    kw_votes: dict[str, Counter[int]] = defaultdict(Counter)
    for r in occ_rows:
        tid = int(r["topic_id"])
        if tid >= 0:
            kw_votes[(r.get("unit_text") or "").lower()][tid] += 1
    kw_rows = []
    for u, votes in kw_votes.items():
        tid, n = votes.most_common(1)[0]
        tot = sum(votes.values())
        kw_rows.append(
            {
                "keyword": u,
                "topic_id": tid,
                "n_in_topic": n,
                "n_total": tot,
                "share_in_topic": round(n / tot, 4),
            }
        )
    kw_rows.sort(key=lambda r: -r["n_total"])
    with (links / "keyword_to_topic.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["keyword", "topic_id", "n_in_topic", "n_total", "share_in_topic"]
        )
        w.writeheader()
        w.writerows(kw_rows)

    topic_summary = []
    for tid, ctr in sorted(topic_kw.items()):
        ranked = ctr.most_common(20)
        topic_summary.append(
            {
                "topic_id": tid,
                "n_chunks": int(sum(1 for x in best_labels if int(x) == tid)),
                "n_unique_keywords": len(ctr),
                "n_keyword_occurrences": int(sum(ctr.values())),
                "top_keywords": ", ".join(u for u, _ in ranked[:12]),
            }
        )
    with (links / "topic_to_keywords.csv").open("w", encoding="utf-8-sig", newline="") as f:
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
        w.writerows(topic_summary)

    (links / "link_report.json").write_text(
        json.dumps(link_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    export_topics(topic_kw, best_labels, out_dir)
    # copy for naming
    (links / "topics_for_naming.json").write_text(
        (out_dir / "topics.json").read_text(encoding="utf-8"), encoding="utf-8"
    )

    expl = [
        f"最佳方案: {best_row['run_name']}",
        f"  n_topics={best_row['n_topics']}  score={best_row['selection_score']}",
        f"  sil={best_row['silhouette_sbert_cosine']}  dbcv={best_row['dbcv_umap']}  "
        f"out={best_row['outlier_ratio']}",
        f"  pages_kept={prep['pages_kept']}  chunks={prep['total_chunks']}  "
        f"chunk_words≈{args.chunk_words}",
        f"  keyword link_rate={link_meta['link_rate']}  "
        f"linked={link_meta['n_linked']}/{link_meta['n_unit_rows']}",
        "",
        "对象=整页切成可被 MiniLM 完整编码的 chunk（覆盖全文，非 unit 原句）。",
    ]
    (out_dir / "best_explanation.txt").write_text("\n".join(expl), encoding="utf-8")
    (out_dir / "PIPELINE_README.md").write_text(
        "\n".join(
            [
                "# page_chunk_fullencode_v1",
                "",
                "正确含义：每个网页文件切成短 chunk → 全部嵌入 → 聚类。",
                "不是 EXP-004 里用 impression unit 的 source_sentence 当 chunk。",
                "",
                "## 流程",
                "",
                "1. 网页正文 → ~180 词 chunk（保证 MiniLM 不截断）",
                "2. SBERT 嵌入全部 chunk",
                "3. UMAP + HDBSCAN 无目标 K 扫描",
                "4. 过滤后的 impression unit 按「同页 + 文本命中」挂到 chunk/主题",
                "5. LLM 读主题下 keywords 命名（下一步 `name_unit_topics_modobj.py`）",
                "",
                "## 文件",
                "",
                "| 文件 | 含义 |",
                "|------|------|",
                "| `chunks.jsonl` | 全部 chunk 文本与元数据 |",
                "| `chunk_topics.jsonl` | chunk → topic_id |",
                "| `links/` | chunk↔keyword↔topic |",
                "| `topics.json` | 主题下 keywords |",
                "| `model_selection_table.csv` | 选模表 |",
                "",
                *expl,
            ]
        ),
        encoding="utf-8",
    )
    print("\n".join(expl))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
