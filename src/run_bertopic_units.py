"""
Impression Units → BERTopic

Each unique unit_text is one document. Occurrence rows keep city/rank metadata
and inherit the topic of their unit_text.

Usage (from OnlineCityWorld root):
  .\\.venv\\Scripts\\python.exe impression_units\\src\\run_bertopic_units.py
  .\\.venv\\Scripts\\python.exe impression_units\\src\\run_bertopic_units.py --run-id pilot --min-unit-freq 3 --max-unique 3000
  .\\.venv\\Scripts\\python.exe impression_units\\src\\run_bertopic_units.py --sweep --run-id full_sweep
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR
from typing import Any

import numpy as np
import yaml

DEFAULT_UNITS = PIPE / "output" / "latest" / "units.jsonl"
DEFAULT_CFG = CONFIGS_DIR / "bertopic.yaml"
OUTPUT_ROOT = PIPE / "output" / "bertopic"


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_units(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def unique_corpus(
    rows: list[dict],
    min_unit_freq: int,
    max_unique: int | None,
) -> tuple[list[str], dict[str, int], list[dict]]:
    """Return unique texts for clustering, freq map, and all occurrence rows."""
    freq: Counter[str] = Counter()
    for r in rows:
        t = (r.get("unit_text") or "").strip()
        if t:
            freq[t.lower()] += 1

    # canonical casing: first-seen original among matching lower key
    canon: dict[str, str] = {}
    for r in rows:
        t = (r.get("unit_text") or "").strip()
        if not t:
            continue
        key = t.lower()
        if key not in canon:
            canon[key] = t

    eligible = [k for k, c in freq.items() if c >= min_unit_freq]
    eligible.sort(key=lambda k: (-freq[k], k))
    if max_unique is not None:
        eligible = eligible[:max_unique]

    docs = [canon[k] for k in eligible]
    return docs, dict(freq), rows


def city_stopwords(rows: list[dict]) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    stops = set(ENGLISH_STOP_WORDS)
    for r in rows:
        for raw in (r.get("city_id"), r.get("city_name")):
            if not raw:
                continue
            parts = str(raw).replace("_", " ").replace("-", " ").lower().split()
            stops.update(parts)
            stops.add("".join(parts))
    stops.update(
        {
            "city",
            "cities",
            "capital",
            "downtown",
            "metro",
            "metropolitan",
            "region",
            "country",
            "province",
            "state",
            "town",
            "area",
        }
    )
    return sorted(stops)


def encode_docs(docs: list[str], model_name: str, batch_size: int) -> tuple[Any, np.ndarray]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    emb = model.encode(
        docs,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    return model, np.asarray(emb)


UNIT_SPACE = "_"


def unit_to_token(text: str) -> str:
    """Encode a multi-word impression unit so space-joined topic docs stay separable."""
    return " ".join((text or "").strip().lower().split()).replace(" ", UNIT_SPACE)


def token_to_unit(token: str) -> str:
    return (token or "").replace(UNIT_SPACE, " ").strip()


def unit_token_analyzer(doc: str) -> list[str]:
    """Tokenizer for step-4: each whitespace-separated token is one impression unit."""
    return [t for t in (doc or "").lower().split() if t]


def make_vectorizer(cfg: dict, stop_words: list[str]):
    from sklearn.feature_extraction.text import CountVectorizer

    mode = (cfg.get("representation") or {}).get("mode", "unit_ctfidf")
    vec_cfg = cfg.get("vectorizer") or {}
    if mode in ("unit_ctfidf", "unit_freq"):
        # Docs must be pre-encoded with unit_to_token(); topic concat then splits cleanly.
        return CountVectorizer(
            analyzer=unit_token_analyzer,
            min_df=1,
            binary=False,
        )
    return CountVectorizer(
        stop_words=stop_words,
        ngram_range=tuple(vec_cfg.get("ngram_range", [1, 2])),
        min_df=int(vec_cfg.get("min_df", 2)),
        max_df=float(vec_cfg.get("max_df", 0.95)),
    )


def make_topic_model(
    embedding_model,
    cfg: dict,
    stop_words: list[str],
    hdbscan_params: dict,
):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    umap_cfg = dict(cfg["umap"])
    hdbscan_model = HDBSCAN(
        min_cluster_size=int(hdbscan_params["min_cluster_size"]),
        cluster_selection_method=hdbscan_params["cluster_selection_method"],
        metric=hdbscan_params.get("metric", "euclidean"),
        prediction_data=bool(hdbscan_params.get("prediction_data", True)),
    )
    return BERTopic(
        embedding_model=embedding_model,
        umap_model=UMAP(**umap_cfg),
        hdbscan_model=hdbscan_model,
        vectorizer_model=make_vectorizer(cfg, stop_words),
        top_n_words=int(cfg.get("top_n_words", 20)),
        calculate_probabilities=bool(cfg.get("calculate_probabilities", False)),
        verbose=True,
    )


def refresh_unit_representation(
    topic_model,
    docs: list[str],
    topics: list[int],
    freq: dict[str, int],
    cfg: dict,
    stop_words: list[str],
) -> None:
    """
    Step 4: representative keywords = impression units (adj+noun).

    BERTopic joins topic docs with spaces, so units are encoded as street_food tokens.
    """
    rep = cfg.get("representation") or {}
    mode = rep.get("mode", "unit_ctfidf")
    if mode != "unit_ctfidf":
        return

    weight = bool(rep.get("weight_by_occurrence", True))
    max_w = int(rep.get("max_weight", 30))
    w_docs: list[str] = []
    w_topics: list[int] = []
    for doc, tid in zip(docs, topics):
        if int(tid) == -1:
            continue
        tok = unit_to_token(doc)
        n = min(max(freq.get(doc.lower(), 1), 1), max_w) if weight else 1
        w_docs.extend([tok] * n)
        w_topics.extend([int(tid)] * n)

    if not w_docs:
        return
    topic_model.update_topics(
        w_docs,
        topics=w_topics,
        vectorizer_model=make_vectorizer(cfg, stop_words),
        top_n_words=int(cfg.get("top_n_words", 20)),
    )


def evaluate(topics: list[int], embeddings: np.ndarray, topic_model) -> dict[str, Any]:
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

    # Prefer ~20–40 topics, low outliers, higher silhouette
    topic_penalty = abs(n_topics - 30) / 30
    sil = silhouette if silhouette is not None else 0.0
    score = (1 - outlier_ratio) * 2.0 + sil * 1.5 - topic_penalty * 0.8

    return {
        "n_documents": n,
        "n_topics": n_topics,
        "n_outliers": n_out,
        "outlier_ratio": round(outlier_ratio, 4),
        "silhouette_cosine": round(silhouette, 4) if silhouette is not None else None,
        "selection_score": round(score, 4),
    }


def top_units_by_topic(
    docs: list[str],
    topics: list[int],
    freq: dict[str, int],
    top_n: int,
) -> dict[int, list[tuple[str, int]]]:
    buckets: dict[int, Counter[str]] = defaultdict(Counter)
    for doc, tid in zip(docs, topics):
        buckets[int(tid)][doc] += freq.get(doc.lower(), 1)
    out: dict[int, list[tuple[str, int]]] = {}
    for tid, ctr in buckets.items():
        out[tid] = ctr.most_common(top_n)
    return out


def export_topics(
    topic_model,
    docs: list[str],
    topics: list[int],
    freq: dict[str, int],
    out_dir: Path,
    top_n_units: int,
    top_n_words: int,
    representation_mode: str = "unit_ctfidf",
) -> list[dict]:
    unit_tops = top_units_by_topic(docs, topics, freq, top_n_units)
    info = topic_model.get_topic_info()
    rows: list[dict] = []
    for _, r in info.iterrows():
        tid = int(r["Topic"])
        # Step-4 keywords: for unit_* modes these are full adj+noun phrases
        if tid == -1:
            keywords: list[dict] = []
        else:
            raw = topic_model.get_topic(tid) or []
            keywords = []
            for w, s in raw[: max(top_n_words * 3, top_n_words)]:
                unit = token_to_unit(str(w))
                if not unit:
                    continue
                keywords.append({"unit": unit, "score": float(s)})
                if len(keywords) >= top_n_words:
                    break

        exemplars = unit_tops.get(tid, [])
        unique_in_topic = sum(1 for t in topics if int(t) == tid)
        occ_in_topic = sum(freq.get(d.lower(), 1) for d, t in zip(docs, topics) if int(t) == tid)

        if representation_mode == "unit_freq":
            # Frequency ranking is the official step-4 output
            rep = [{"unit": u, "score": float(c)} for u, c in exemplars[:top_n_words]]
        else:
            # unit_ctfidf / word_ngrams: model get_topic is step-4
            rep = keywords

        name_bits = [x["unit"] for x in rep[:4]] or [u for u, _ in exemplars[:4]]
        name = f"{tid}_{'_'.join(name_bits)}" if tid != -1 else "-1_outlier"
        rows.append(
            {
                "topic_id": tid,
                "name": name,
                "n_unique_units": unique_in_topic,
                "n_occurrences": occ_in_topic,
                "representation_mode": representation_mode,
                "representative_keywords": rep,
                "top_units_by_freq": [{"unit": u, "freq": c} for u, c in exemplars],
                # backward-compatible aliases
                "top_units": [{"unit": u, "freq": c} for u, c in exemplars],
                "top_words": [x["unit"] for x in rep],
            }
        )

    (out_dir / "topics.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    import csv

    with (out_dir / "topics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "topic_id",
                "name",
                "n_unique_units",
                "n_occurrences",
                "representative_keywords",
                "top_units_by_freq",
            ]
        )
        for row in rows:
            w.writerow(
                [
                    row["topic_id"],
                    row["name"],
                    row["n_unique_units"],
                    row["n_occurrences"],
                    " | ".join(
                        f"{x['unit']}({x['score']:.4f})" if isinstance(x.get("score"), float) else x["unit"]
                        for x in row["representative_keywords"][:12]
                    ),
                    " | ".join(f"{x['unit']}({x['freq']})" for x in row["top_units_by_freq"][:10]),
                ]
            )
    return rows


def export_unique_assignments(
    docs: list[str],
    topics: list[int],
    freq: dict[str, int],
    path: Path,
) -> None:
    with path.open("w", encoding="utf-8") as f:
        for doc, tid in zip(docs, topics):
            f.write(
                json.dumps(
                    {
                        "unit_text": doc,
                        "unit_key": doc.lower(),
                        "topic_id": int(tid),
                        "freq": freq.get(doc.lower(), 1),
                        "is_outlier": int(tid) == -1,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def export_occurrence_assignments(
    rows: list[dict],
    unit_to_topic: dict[str, int],
    path: Path,
) -> dict[str, Any]:
    n = 0
    n_mapped = 0
    n_outlier = 0
    n_unmapped = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            text = (r.get("unit_text") or "").strip()
            key = text.lower()
            n += 1
            if key not in unit_to_topic:
                n_unmapped += 1
                tid = None
            else:
                n_mapped += 1
                tid = int(unit_to_topic[key])
                if tid == -1:
                    n_outlier += 1
            out = {
                "unit_id": r.get("unit_id"),
                "unit_text": text,
                "page_id": r.get("page_id"),
                "city_id": r.get("city_id"),
                "city_name": r.get("city_name"),
                "rank": r.get("rank"),
                "topic_id": tid,
                "is_outlier": tid == -1 if tid is not None else None,
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    return {
        "n_occurrences": n,
        "n_mapped": n_mapped,
        "n_unmapped": n_unmapped,
        "n_outlier_occurrences": n_outlier,
        "outlier_rate_mapped": round(n_outlier / max(n_mapped, 1), 4),
    }


def export_city_topic_matrix(
    rows: list[dict],
    unit_to_topic: dict[str, int],
    path: Path,
) -> None:
    import csv

    # city -> topic -> count (occurrence-weighted; skip unmapped / outliers optional keep)
    counts: dict[str, Counter[int]] = defaultdict(Counter)
    city_names: dict[str, str] = {}
    for r in rows:
        key = (r.get("unit_text") or "").strip().lower()
        tid = unit_to_topic.get(key)
        if tid is None or tid == -1:
            continue
        cid = r.get("city_id") or ""
        counts[cid][int(tid)] += 1
        city_names[cid] = r.get("city_name") or cid

    topics = sorted({t for c in counts.values() for t in c})
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["city_id", "city_name", *[f"topic_{t}" for t in topics], "total"])
        for cid in sorted(counts):
            row_counts = [counts[cid].get(t, 0) for t in topics]
            w.writerow([cid, city_names.get(cid, cid), *row_counts, sum(row_counts)])


def mirror_latest(run_dir: Path) -> None:
    latest = OUTPUT_ROOT / "latest"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(run_dir, latest, ignore=shutil.ignore_patterns("bertopic_model", "*.npy"))


def run_once(
    docs: list[str],
    embeddings: np.ndarray,
    emb_model,
    cfg: dict,
    stop_words: list[str],
    hdbscan_params: dict,
    freq: dict[str, int] | None = None,
) -> tuple[Any, list[int], dict[str, Any]]:
    # Steps 1–3: SBERT embeddings (precomputed on natural phrases) → UMAP → HDBSCAN
    # For unit-level c-TF-IDF, fit on underscore-encoded docs so joined topic bags stay separable.
    mode = (cfg.get("representation") or {}).get("mode", "unit_ctfidf")
    fit_docs = [unit_to_token(d) for d in docs] if mode in ("unit_ctfidf", "unit_freq") else docs

    topic_model = make_topic_model(emb_model, cfg, stop_words, hdbscan_params)
    topics, _probs = topic_model.fit_transform(fit_docs, embeddings)
    # Step 4: representative keywords = adj+noun impression units
    if freq is not None:
        refresh_unit_representation(topic_model, docs, list(topics), freq, cfg, stop_words)
    metrics = evaluate(list(topics), embeddings, topic_model)
    metrics.update(
        {
            "min_cluster_size": hdbscan_params["min_cluster_size"],
            "cluster_selection_method": hdbscan_params["cluster_selection_method"],
            "representation_mode": mode,
        }
    )
    return topic_model, list(topics), metrics


def assign_remaining(
    topic_model,
    emb_model,
    docs_fit: list[str],
    topics_fit: list[int],
    all_freq: dict[str, int],
    min_unit_freq: int,
) -> dict[str, int]:
    """Map fit docs; optionally transform lower-freq unique phrases."""
    unit_to_topic = {d.lower(): int(t) for d, t in zip(docs_fit, topics_fit)}
    remaining = [canon for key, c in all_freq.items() if c < min_unit_freq and key not in unit_to_topic]
    # rebuild canonical from keys only (lower); use key as text
    remaining_texts = sorted({k for k, c in all_freq.items() if c < min_unit_freq and k not in unit_to_topic})
    if not remaining_texts:
        return unit_to_topic
    try:
        topics_new, _ = topic_model.transform(remaining_texts)
        for text, tid in zip(remaining_texts, topics_new):
            unit_to_topic[text] = int(tid)
    except Exception as exc:
        print(f"[warn] transform remaining units failed: {exc}", file=sys.stderr)
    return unit_to_topic


def main() -> None:
    parser = argparse.ArgumentParser(description="BERTopic on impression units")
    parser.add_argument("--units", type=Path, default=DEFAULT_UNITS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CFG)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--min-unit-freq", type=int, default=None)
    parser.add_argument("--max-unique", type=int, default=None, help="cap unique docs (pilot)")
    parser.add_argument("--min-cluster-size", type=int, default=None)
    parser.add_argument("--cluster-selection-method", type=str, default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--no-save-model", action="store_true")
    parser.add_argument("--skip-remaining-transform", action="store_true")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_cfg(args.config)
    min_freq = args.min_unit_freq if args.min_unit_freq is not None else int(cfg.get("min_unit_freq", 2))
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_ROOT / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Load units: {args.units}")
    rows = load_units(args.units)
    docs, freq, rows = unique_corpus(rows, min_freq, args.max_unique)
    print(f"   occurrences={len(rows)} unique_total={len(freq)} fit_docs={len(docs)} min_freq={min_freq}")

    stops = city_stopwords(rows)
    emb_name = cfg["embedding_model"]
    batch = int(cfg.get("embedding_batch_size", 64))

    print(f"2. Embed ({emb_name})...")
    emb_model, embeddings = encode_docs(docs, emb_name, batch)
    np.save(out_dir / "embeddings.npy", embeddings)

    base_hdb = dict(cfg["hdbscan"])
    if args.min_cluster_size is not None:
        base_hdb["min_cluster_size"] = args.min_cluster_size
    if args.cluster_selection_method is not None:
        base_hdb["cluster_selection_method"] = args.cluster_selection_method

    do_sweep = args.sweep or bool(cfg.get("sweep", {}).get("enabled", False))
    trials: list[dict] = []

    if do_sweep:
        print("3. Parameter sweep...")
        grid = cfg.get("sweep", {}).get("grid") or [base_hdb]
        best_model = None
        best_topics = None
        best_metrics = None
        for params in grid:
            hp = {**base_hdb, **params}
            label = f"mcs{hp['min_cluster_size']}_{hp['cluster_selection_method']}"
            print(f"   >>> {label}")
            model, topics, metrics = run_once(docs, embeddings, emb_model, cfg, stops, hp, freq)
            metrics["run_name"] = label
            trials.append(metrics)
            trial_dir = out_dir / "param_runs" / label
            trial_dir.mkdir(parents=True, exist_ok=True)
            rep_mode = (cfg.get("representation") or {}).get("mode", "unit_ctfidf")
            export_topics(
                model,
                docs,
                topics,
                freq,
                trial_dir,
                int(cfg.get("top_n_units_per_topic", 20)),
                int(cfg.get("top_n_words", 20)),
                representation_mode=rep_mode,
            )
            if best_metrics is None or metrics["selection_score"] > best_metrics["selection_score"]:
                best_model, best_topics, best_metrics = model, topics, metrics
        topic_model, topics, metrics = best_model, best_topics, best_metrics
        (out_dir / "param_comparison.json").write_text(
            json.dumps(trials, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    else:
        print("3. Fit BERTopic (UMAP + HDBSCAN)...")
        topic_model, topics, metrics = run_once(
            docs, embeddings, emb_model, cfg, stops, base_hdb, freq
        )
        trials = [metrics]

    print(
        f"   topics={metrics['n_topics']} outliers={metrics['n_outliers']} "
        f"({metrics['outlier_ratio']}) score={metrics['selection_score']}"
    )

    rep_mode = (cfg.get("representation") or {}).get("mode", "unit_ctfidf")
    print(f"4. Export topics (step-4 keywords = impression units, mode={rep_mode})...")
    topic_rows = export_topics(
        topic_model,
        docs,
        topics,
        freq,
        out_dir,
        int(cfg.get("top_n_units_per_topic", 20)),
        int(cfg.get("top_n_words", 20)),
        representation_mode=rep_mode,
    )
    export_unique_assignments(docs, topics, freq, out_dir / "unique_unit_topics.jsonl")

    if args.skip_remaining_transform:
        unit_to_topic = {d.lower(): int(t) for d, t in zip(docs, topics)}
    else:
        print("5. Assign remaining (lower-freq) units via transform...")
        # rebuild full freq keys for transform; docs use canonical casing
        # For remaining we only have lowercase keys in freq
        unit_to_topic = {d.lower(): int(t) for d, t in zip(docs, topics)}
        remaining = sorted(k for k, c in freq.items() if k not in unit_to_topic)
        if remaining and args.max_unique is None:
            try:
                t_new, _ = topic_model.transform(remaining)
                for text, tid in zip(remaining, t_new):
                    unit_to_topic[text] = int(tid)
                print(f"   transformed {len(remaining)} remaining unique units")
            except Exception as exc:
                print(f"   [warn] transform failed: {exc}")
        elif remaining:
            print(f"   skip transform for {len(remaining)} remaining (pilot max-unique)")

    occ_stats = export_occurrence_assignments(
        rows, unit_to_topic, out_dir / "occurrence_topics.jsonl"
    )
    export_city_topic_matrix(rows, unit_to_topic, out_dir / "city_topic_counts.csv")

    if cfg.get("save_model", True) and not args.no_save_model:
        print("6. Save model...")
        topic_model.save(
            str(out_dir / "bertopic_model"),
            serialization="safetensors",
            save_ctfidf=True,
            save_embedding_model=emb_name,
        )

    non_out = [t for t in topic_rows if t["topic_id"] != -1]
    report = {
        "run_id": run_id,
        "units_path": str(args.units),
        "embedding_model": emb_name,
        "min_unit_freq": min_freq,
        "max_unique": args.max_unique,
        "n_occurrences": len(rows),
        "n_unique_total": len(freq),
        "n_fit_docs": len(docs),
        "best": metrics,
        "trials": trials,
        "occurrence_assignment": occ_stats,
        "representation_mode": rep_mode,
        "pipeline": [
            "1 SBERT embed impression units",
            "2 UMAP reduce",
            "3 HDBSCAN cluster",
            "4 representative keywords = adj+noun impression units",
        ],
        "top_topics": [
            {
                "topic_id": t["topic_id"],
                "n_occurrences": t["n_occurrences"],
                "representative_keywords": [x["unit"] for x in t["representative_keywords"][:8]],
                "top_units_by_freq": [x["unit"] for x in t["top_units_by_freq"][:8]],
            }
            for t in sorted(non_out, key=lambda x: -x["n_occurrences"])[:25]
        ],
        "outputs": {
            "topics_csv": str(out_dir / "topics.csv"),
            "topics_json": str(out_dir / "topics.json"),
            "unique_unit_topics": str(out_dir / "unique_unit_topics.jsonl"),
            "occurrence_topics": str(out_dir / "occurrence_topics.jsonl"),
            "city_topic_counts": str(out_dir / "city_topic_counts.csv"),
            "report": str(out_dir / "report.json"),
        },
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "config_resolved.json").write_text(
        json.dumps({**cfg, "min_unit_freq_resolved": min_freq, "hdbscan_resolved": metrics}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    mirror_latest(out_dir)
    print(json.dumps({"run_id": run_id, "best": metrics, "top_topics": report["top_topics"][:10]}, ensure_ascii=False, indent=2))
    print(f"\nDone. latest -> {OUTPUT_ROOT / 'latest'}")


if __name__ == "__main__":
    main()
