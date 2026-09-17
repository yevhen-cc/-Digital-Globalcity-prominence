"""
Document BERTopic — steps 1–3 only (auto-select best HDBSCAN run).

  1. SBERT: document → embedding
  2. UMAP
  3. HDBSCAN (parameter grid) → pick best by selection_score
     Topic count is discovered, not fixed (may or may not be 49).

Step 4 (unit-level c-TF-IDF) is NOT done here — see represent_unit_ctfidf.py

Usage (from OnlineCityWorld root):
  .\\.venv\\Scripts\\python.exe impression_units\\src\\run_doc_bertopic.py --run-id doc_v1
  .\\.venv\\Scripts\\python.exe impression_units\\src\\run_doc_bertopic.py --run-id doc_pilot --max-pages-per-city 5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PIPE = Path(__file__).resolve().parents[1]
ROOT = PIPE.parent
DEFAULT_ZIP = ROOT / "1last_data.zip"
DEFAULT_CFG = PIPE / "configs" / "doc_bertopic.yaml"
OUTPUT_ROOT = PIPE / "output" / "doc_bertopic"

TOKEN_RE = re.compile(r"\b\w+\b", flags=re.UNICODE)


@dataclass
class DocRecord:
    doc_id: str
    page_id: str
    city_id: str
    city_name: str
    rank: int
    url: str
    chunk_index: int
    chunk_total: int
    text: str
    word_count: int
    char_count: int
    source_file: str


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def word_count(text: str) -> int:
    return len(TOKEN_RE.findall(text))


def page_id_of(city_id: str, rank: int, url: str) -> str:
    h = hashlib.md5((url or "").encode("utf-8")).hexdigest()[:8]
    return f"{city_id}__rank{int(rank):03d}__{h}"


def split_chunks(text: str, target: int, min_words: int) -> list[str]:
    words = re.findall(r"\S+", text)
    if not words:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + target, len(words))
        chunk = " ".join(words[start:end])
        wc = word_count(chunk)
        if wc >= min_words or end == len(words):
            chunks.append(chunk)
        elif chunks:
            chunks[-1] = chunks[-1] + " " + chunk
        else:
            chunks.append(chunk)
        start = end
    return chunks


def iter_pages(zip_path: Path, max_pages_per_city: int | None):
    from collections import Counter

    per_city: Counter[str] = Counter()
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".jsonl"))
        for name in names:
            with zf.open(name) as fh:
                for raw in fh:
                    line = raw.decode("utf-8").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    city_id = str(obj.get("city_id") or "")
                    if max_pages_per_city is not None and per_city[city_id] >= max_pages_per_city:
                        continue
                    per_city[city_id] += 1
                    obj["_source_file"] = Path(name).name
                    yield obj


def build_documents(cfg: dict, zip_path: Path, max_pages_per_city: int | None):
    min_chars = int(cfg.get("min_chars", 300))
    max_whole = int(cfg.get("max_words_whole_doc", 5000))
    target = int(cfg.get("chunk_target_words", 650))
    chunk_min = int(cfg.get("chunk_min_words", 500))

    docs: list[DocRecord] = []
    stats = {
        "total_pages": 0,
        "skipped_short": 0,
        "whole_doc": 0,
        "chunked_pages": 0,
        "total_documents": 0,
    }
    doc_i = 0
    for page in iter_pages(zip_path, max_pages_per_city):
        stats["total_pages"] += 1
        text = (page.get("text") or "").strip()
        if len(text) < min_chars:
            stats["skipped_short"] += 1
            continue
        city_id = str(page.get("city_id") or "")
        city_name = str(page.get("city_name") or city_id)
        rank = int(page.get("rank") or 0)
        url = str(page.get("url") or "")
        pid = page_id_of(city_id, rank, url)
        wc = word_count(text)
        if wc < max_whole:
            chunks = [text]
            stats["whole_doc"] += 1
        else:
            chunks = split_chunks(text, target, chunk_min)
            stats["chunked_pages"] += 1
        total = len(chunks)
        for ci, chunk in enumerate(chunks):
            doc_i += 1
            docs.append(
                DocRecord(
                    doc_id=f"doc_{doc_i:06d}",
                    page_id=pid,
                    city_id=city_id,
                    city_name=city_name,
                    rank=rank,
                    url=url,
                    chunk_index=ci,
                    chunk_total=total,
                    text=chunk,
                    word_count=word_count(chunk),
                    char_count=len(chunk),
                    source_file=str(page.get("_source_file") or ""),
                )
            )
    stats["total_documents"] = len(docs)
    return docs, stats


def evaluate(topics: list[int], embeddings: np.ndarray, topic_model, target_n: int) -> dict[str, Any]:
    from sklearn.metrics import silhouette_score

    arr = np.asarray(topics)
    n = len(arr)
    n_out = int((arr == -1).sum())
    outlier_ratio = n_out / n if n else 1.0
    info = topic_model.get_topic_info()
    real = info[info["Topic"] != -1]
    n_topics = len(real)

    silhouette = None
    mask = arr != -1
    if mask.sum() >= 20 and len(set(arr[mask])) >= 2:
        idx = np.where(mask)[0]
        if len(idx) > 4000:
            rng = np.random.default_rng(42)
            idx = rng.choice(idx, size=4000, replace=False)
        try:
            silhouette = float(
                silhouette_score(
                    embeddings[idx],
                    arr[idx],
                    metric="cosine",
                    sample_size=min(len(idx), 2500),
                )
            )
        except Exception:
            silhouette = None

    if n_topics > 0:
        sizes = real["Count"].astype(float).values
        cv = float(sizes.std() / sizes.mean()) if sizes.mean() > 0 else None
        min_size = int(sizes.min())
    else:
        cv, min_size = None, 0

    sil = silhouette if silhouette is not None else 0.0
    cv_pen = min(cv if cv is not None else 3.0, 3.0)
    topic_pen = abs(n_topics - target_n) / max(target_n, 1)
    score = (1 - outlier_ratio) * 2.0 + sil * 1.5 - topic_pen * 0.8 - cv_pen * 0.2

    return {
        "n_documents": n,
        "n_topics": n_topics,
        "n_outliers": n_out,
        "outlier_ratio": round(outlier_ratio, 4),
        "silhouette_cosine": round(silhouette, 4) if silhouette is not None else None,
        "min_topic_size": min_size,
        "topic_size_cv": round(cv, 4) if cv is not None else None,
        "selection_score": round(score, 4),
    }


def make_model(emb_model, cfg: dict, hdbscan_params: dict):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    vec = cfg.get("vectorizer") or {}
    return BERTopic(
        embedding_model=emb_model,
        umap_model=UMAP(**dict(cfg["umap"])),
        hdbscan_model=HDBSCAN(
            min_cluster_size=int(hdbscan_params["min_cluster_size"]),
            cluster_selection_method=hdbscan_params["cluster_selection_method"],
            metric=hdbscan_params.get("metric", "euclidean"),
            prediction_data=bool(hdbscan_params.get("prediction_data", True)),
        ),
        vectorizer_model=CountVectorizer(
            stop_words="english",
            ngram_range=tuple(vec.get("ngram_range", [1, 1])),
            min_df=int(vec.get("min_df", 5)),
            max_df=float(vec.get("max_df", 0.7)),
        ),
        calculate_probabilities=bool(cfg.get("calculate_probabilities", False)),
        verbose=True,
    )


def export_assignments(docs: list[DocRecord], topics: list[int], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for doc, tid in zip(docs, topics):
            row = asdict(doc)
            # keep text out of giant optional? keep for debugging join; it's large but useful
            row["topic_id"] = int(tid)
            row["is_outlier"] = int(tid) == -1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_topic_info(topic_model, path: Path) -> list[dict]:
    info = topic_model.get_topic_info()
    rows = []
    for _, r in info.iterrows():
        tid = int(r["Topic"])
        words = []
        if tid != -1:
            words = [w for w, _ in (topic_model.get_topic(tid) or [])[:15]]
        rows.append(
            {
                "topic_id": tid,
                "count": int(r["Count"]),
                "name": str(r.get("Name", "")),
                "placeholder_words": words,  # not final; step-4 replaces with units
            }
        )
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def mirror_latest(run_dir: Path) -> None:
    latest = OUTPUT_ROOT / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(
        run_dir,
        latest,
        ignore=shutil.ignore_patterns("bertopic_model", "embeddings.npy"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Document BERTopic steps 1–3 with auto sweep")
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--max-pages-per-city", type=int, default=None)
    parser.add_argument("--no-save-model", action="store_true")
    parser.add_argument("--no-sweep", action="store_true", help="use single hdbscan block from config")
    parser.add_argument("--min-cluster-size", type=int, default=None)
    parser.add_argument("--cluster-selection-method", type=str, default=None)
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=None,
        help="reuse existing embeddings.npy (must match document order from same zip/prep)",
    )
    parser.add_argument(
        "--no-mirror-latest",
        action="store_true",
        help="do not copy this run onto doc_bertopic/latest",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_cfg(args.config)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_ROOT / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Build documents from zip...")
    docs, prep = build_documents(cfg, args.zip, args.max_pages_per_city)
    texts = [d.text for d in docs]
    print(f"   prep={prep}")
    (out_dir / "preparation_stats.json").write_text(
        json.dumps(prep, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    emb_name = cfg["embedding_model"]
    batch = int(cfg.get("embedding_batch_size", 64))
    from sentence_transformers import SentenceTransformer

    emb_model = SentenceTransformer(emb_name)
    if args.embeddings is not None:
        print(f"2. Load embeddings: {args.embeddings}")
        embeddings = np.load(args.embeddings)
        if embeddings.shape[0] != len(docs):
            raise SystemExit(
                f"embeddings rows={embeddings.shape[0]} != n_docs={len(docs)}"
            )
    else:
        print(f"2. SBERT encode ({emb_name})...")
        embeddings = emb_model.encode(
            texts,
            batch_size=batch,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        embeddings = np.asarray(embeddings)
        if cfg.get("save_embeddings", True):
            np.save(out_dir / "embeddings.npy", embeddings)
    if args.embeddings is not None and cfg.get("save_embeddings", True):
        # keep a copy in this run for provenance
        np.save(out_dir / "embeddings.npy", embeddings)

    sweep_cfg = cfg.get("sweep") or {}
    do_sweep = bool(sweep_cfg.get("enabled", True)) and not args.no_sweep
    target_n = int(sweep_cfg.get("target_n_topics", 30))
    base_hdb = dict(cfg.get("hdbscan") or {})
    base_hdb.setdefault("metric", "euclidean")
    base_hdb.setdefault("prediction_data", True)
    if args.min_cluster_size is not None:
        base_hdb["min_cluster_size"] = args.min_cluster_size
    if args.cluster_selection_method is not None:
        base_hdb["cluster_selection_method"] = args.cluster_selection_method

    # Pinning min_cluster_size = single-run test (skip sweep).
    if args.min_cluster_size is not None:
        do_sweep = False

    trials: list[dict] = []
    best = None  # (model, topics, metrics, params)

    if do_sweep:
        grid = sweep_cfg.get("grid") or [base_hdb]
        print(f"3. HDBSCAN sweep ({len(grid)} runs), target_n_topics≈{target_n} (not fixed)...")
        for params in grid:
            hp = {**base_hdb, **params}
            label = f"mcs{hp['min_cluster_size']}_{hp['cluster_selection_method']}"
            print(f"   >>> {label}")
            model = make_model(emb_model, cfg, hp)
            topics, _ = model.fit_transform(texts, embeddings)
            metrics = evaluate(list(topics), embeddings, model, target_n)
            metrics.update(
                {
                    "run_name": label,
                    "min_cluster_size": hp["min_cluster_size"],
                    "cluster_selection_method": hp["cluster_selection_method"],
                }
            )
            trials.append(metrics)
            print(
                f"       topics={metrics['n_topics']} outliers={metrics['n_outliers']} "
                f"score={metrics['selection_score']}"
            )
            trial_dir = out_dir / "param_runs" / label
            trial_dir.mkdir(parents=True, exist_ok=True)
            export_topic_info(model, trial_dir / "topic_info.json")
            (trial_dir / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if best is None or metrics["selection_score"] > best[2]["selection_score"]:
                best = (model, list(topics), metrics, hp)
        topic_model, topics, metrics, hp = best
    else:
        print("3. Fit single HDBSCAN...")
        hp = base_hdb
        topic_model = make_model(emb_model, cfg, hp)
        topics_arr, _ = topic_model.fit_transform(texts, embeddings)
        topics = list(topics_arr)
        metrics = evaluate(topics, embeddings, topic_model, target_n)
        metrics.update(
            {
                "run_name": f"mcs{hp['min_cluster_size']}_{hp['cluster_selection_method']}",
                "min_cluster_size": hp["min_cluster_size"],
                "cluster_selection_method": hp["cluster_selection_method"],
            }
        )
        trials = [metrics]

    print(
        f"\nBEST: {metrics['run_name']} → n_topics={metrics['n_topics']} "
        f"(auto), score={metrics['selection_score']}"
    )

    print("4. Export document assignments...")
    export_assignments(docs, topics, out_dir / "document_topic_assignments.jsonl")
    export_topic_info(topic_model, out_dir / "topic_info_placeholder.json")
    (out_dir / "param_comparison.json").write_text(
        json.dumps(trials, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if cfg.get("save_model", True) and not args.no_save_model:
        print("5. Save model...")
        topic_model.save(
            str(out_dir / "bertopic_model"),
            serialization="safetensors",
            save_ctfidf=True,
            save_embedding_model=emb_name,
        )

    report = {
        "run_id": run_id,
        "pipeline_stage": "steps_1_to_3_documents_only",
        "zip": str(args.zip),
        "embedding_model": emb_name,
        "preparation_stats": prep,
        "best": metrics,
        "hdbscan_selected": {
            "min_cluster_size": metrics["min_cluster_size"],
            "cluster_selection_method": metrics["cluster_selection_method"],
        },
        "trials": trials,
        "note": "Topic count is selected by sweep score, not preset. Step-4 unit keywords: represent_unit_ctfidf.py",
        "outputs": {
            "document_topic_assignments": str(out_dir / "document_topic_assignments.jsonl"),
            "param_comparison": str(out_dir / "param_comparison.json"),
            "report": str(out_dir / "report.json"),
        },
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "config_resolved.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not args.no_mirror_latest:
        mirror_latest(out_dir)
        print(f"\nDone. latest -> {OUTPUT_ROOT / 'latest'}")
    else:
        print(f"\nDone. run_dir -> {out_dir} (latest not mirrored)")
    print(json.dumps({"run_id": run_id, "best": metrics, "trials": trials}, ensure_ascii=False, indent=2))
    print(
        "Next: "
        f'.\\.venv\\Scripts\\python.exe impression_units\\src\\represent_unit_ctfidf.py '
        f'--doc-topics "{out_dir / "document_topic_assignments.jsonl"}" --run-id {run_id}_unit_ctfidf'
    )


if __name__ == "__main__":
    main()
