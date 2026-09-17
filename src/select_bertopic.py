"""E2 with parameter selection + full keyword export.

1) Embed documents once
2) Sweep HDBSCAN settings and pick a better topic count
3) Export ALL c-TF-IDF keywords per topic (score > 0), not only top-10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS


def load_documents(path: Path):
    texts, metas = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])
            metas.append(obj)
    return texts, metas


def city_stopwords(metas: list[dict]) -> list[str]:
    stops = set(ENGLISH_STOP_WORDS)
    for m in metas:
        for raw in (m.get("city_id"), m.get("city_name")):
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
        }
    )
    return sorted(stops)


def score_run(n_topics: int, outlier_rate: float) -> float:
    """Scheme-aligned heuristic: reasonable K, not too many outliers."""
    score = 0.0
    # Prefer a mid-sized topic space (merge target later ~25)
    if 20 <= n_topics <= 45:
        score += 3.0
    elif 15 <= n_topics <= 60:
        score += 2.0
    elif 10 <= n_topics <= 80:
        score += 1.0
    else:
        score -= 1.0

    if 0.02 <= outlier_rate <= 0.12:
        score += 3.0
    elif outlier_rate <= 0.18:
        score += 1.5
    elif outlier_rate <= 0.25:
        score += 0.5
    else:
        score -= 1.0

    # slight preference for fewer topics when scores tie-ish
    score -= abs(n_topics - 30) * 0.01
    return score


def extract_all_keywords(topic_model, top_n: int | None = None) -> list[dict]:
    """Export all positive c-TF-IDF terms for each topic."""
    info = topic_model.get_topic_info()
    rows = []
    for _, r in info.iterrows():
        tid = int(r["Topic"])
        count = int(r["Count"])
        name = str(r.get("Name", ""))
        if tid == -1:
            rows.append(
                {
                    "topic_id": tid,
                    "count": count,
                    "name": name,
                    "n_keywords": 0,
                    "keywords": [],
                    "keyword_scores": {},
                }
            )
            continue

        pairs = topic_model.get_topic(tid) or []
        # get_topic already returns ranked (word, score); keep score>0
        pairs = [(w, float(s)) for w, s in pairs if s is not None and float(s) > 0]
        if top_n is not None:
            pairs = pairs[:top_n]
        rows.append(
            {
                "topic_id": tid,
                "count": count,
                "name": name,
                "n_keywords": len(pairs),
                "keywords": [w for w, _ in pairs],
                "keyword_scores": {w: s for w, s in pairs},
            }
        )
    return rows


def extract_all_keywords_from_matrix(topic_model) -> list[dict]:
    """True full vocabulary dump from c-TF-IDF matrix (all nonzero terms)."""
    info = topic_model.get_topic_info()
    vocab = list(topic_model.vectorizer_model.get_feature_names_out())
    ctf = topic_model.c_tf_idf_
    # BERTopic topic order in c_tf_idf_ follows topic_labels_ / get_topics mapping
    # Safer: use get_topic which may be truncated; fall back to matrix if available
    topic_id_to_row = {}
    # In recent BERTopic, c_tf_idf_ rows align with topic_labels_
    labels = getattr(topic_model, "topic_labels_", None)
    if labels is None:
        # fallback to get_topic path
        return extract_all_keywords(topic_model, top_n=None)

    # topic_labels_ maps topic -> label string; need row index
    # Use representation from topic_model.topics_ and topicwise matrix
    # BERTopic stores topics_ sorted by size in get_topic_info order excluding consistency
    rows = []
    topics_dict = topic_model.get_topics()  # topic_id -> list[(word, score)]
    for _, r in info.iterrows():
        tid = int(r["Topic"])
        count = int(r["Count"])
        name = str(r.get("Name", ""))
        if tid == -1:
            rows.append(
                {
                    "topic_id": tid,
                    "count": count,
                    "name": name,
                    "n_keywords": 0,
                    "keywords": [],
                    "keyword_scores": {},
                }
            )
            continue

        # Prefer dense matrix extraction when shape matches
        pairs = []
        try:
            # topics_ dict keys are topic ids
            matrix_topics = list(topic_model.get_topics().keys())
            if tid in topics_dict:
                # Expand via matrix: find row for topic
                # topic_model.topic_representations_representations - use c_tf_idf_ and topic mapping
                pass
        except Exception:
            pass

        # Robust approach: rebuild from c-TF-IDF using topic frequency order in info
        # Map get_topic_info order (without -1 first sometimes) to matrix rows.
        # BERTopic: self.c_tf_idf_ includes outlier row if calculate...
        # Use get_topic with nr_words very large instead.
        pairs = topic_model.get_topic(tid, full=True) if False else None

    # Final robust method used below in main via nr_words
    return extract_all_keywords(topic_model, top_n=None)


def fit_one(
    texts,
    embeddings,
    stop_words,
    min_cluster_size: int,
    cluster_selection_method: str,
):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="euclidean",
        cluster_selection_method=cluster_selection_method,
        prediction_data=True,
    )
    vectorizer_model = CountVectorizer(
        stop_words=stop_words,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.7,
    )
    topic_model = BERTopic(
        embedding_model=None,  # precomputed
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        calculate_probabilities=False,
        verbose=False,
    )
    topics, _ = topic_model.fit_transform(texts, embeddings=embeddings)
    topics = np.asarray(topics)
    n_docs = len(topics)
    n_out = int((topics == -1).sum())
    n_topics = len(set(topics.tolist()) - {-1})
    outlier_rate = n_out / max(n_docs, 1)
    return topic_model, topics, {
        "min_cluster_size": min_cluster_size,
        "cluster_selection_method": cluster_selection_method,
        "n_topics": n_topics,
        "n_outliers": n_out,
        "outlier_rate": outlier_rate,
        "score": score_run(n_topics, outlier_rate),
    }


def export_assignments(metas, topics, out_path: Path):
    outlier = 0
    with out_path.open("w", encoding="utf-8") as f:
        for meta, tid in zip(metas, topics):
            tid = int(tid)
            if tid == -1:
                outlier += 1
            f.write(
                json.dumps(
                    {
                        "doc_id": meta["doc_id"],
                        "page_id": meta["page_id"],
                        "city_id": meta["city_id"],
                        "rank": meta["rank"],
                        "topic_id": tid,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return {"n_docs": len(topics), "n_outliers": outlier, "outlier_rate": outlier / max(len(topics), 1)}


def dump_full_keywords(topic_model, out_json: Path, out_csv: Path):
    """Dump all words with positive c-TF-IDF for each topic."""
    from bertopic.representation import KeyBERTInspired  # noqa: F401 — not required

    info = topic_model.get_topic_info()
    vocab = topic_model.vectorizer_model.get_feature_names_out()
    ctf = topic_model.c_tf_idf_

    # Align matrix rows to topic ids via topic_model.topic_representations / topics representation
    # In BERTopic >=0.16, `topic_model._extract_words_per_topic` uses c_tf_idf_
    # Practical approach: ask get_topic with a huge nr_words via private API
    # Public API: get_topic(topic) returns default top_n words only.
    # So extract from matrix:
    # topic_model.topics_ is not row mapping; use topic_labels_ and topic_sizes order
    topic_ids_in_info = [int(x) for x in info["Topic"].tolist()]

    # BERTopic stores c_tf_idf_ with rows corresponding to sorted unique topics
    # as in self._sorted? Check length
    unique_topics = sorted(set(topic_model.topics_))
    # Confirm: many versions use topic order = sorted(topic_sizes.keys())
    from collections import Counter

    sizes = Counter(topic_model.topics_)
    ordered = sorted(sizes.keys())  # includes -1
    assert ctf.shape[0] == len(ordered), f"ctf rows {ctf.shape[0]} != topics {len(ordered)}"
    row_of = {tid: i for i, tid in enumerate(ordered)}

    rows = []
    for tid in topic_ids_in_info:
        count = int(sizes[tid])
        if tid == -1:
            rows.append(
                {
                    "topic_id": tid,
                    "count": count,
                    "name": str(info.loc[info["Topic"] == tid, "Name"].iloc[0]),
                    "n_keywords": 0,
                    "keywords": [],
                    "keyword_scores": {},
                }
            )
            continue
        i = row_of[tid]
        row = np.asarray(ctf[i].todense()).ravel() if hasattr(ctf[i], "todense") else np.asarray(ctf[i]).ravel()
        idx = np.where(row > 0)[0]
        pairs = sorted(((vocab[j], float(row[j])) for j in idx), key=lambda x: -x[1])
        rows.append(
            {
                "topic_id": int(tid),
                "count": count,
                "name": str(info.loc[info["Topic"] == tid, "Name"].iloc[0]),
                "n_keywords": len(pairs),
                "keywords": [w for w, _ in pairs],
                "keyword_scores": {w: s for w, s in pairs},
            }
        )

    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # long CSV: one row per topic-keyword
    import csv

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["topic_id", "count", "keyword_rank", "keyword", "ctfidf_score"])
        for t in rows:
            if t["topic_id"] == -1:
                continue
            for rank, kw in enumerate(t["keywords"], start=1):
                w.writerow(
                    [
                        t["topic_id"],
                        t["count"],
                        rank,
                        kw,
                        t["keyword_scores"][kw],
                    ]
                )
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    ap.add_argument("--reuse-embeddings", type=Path, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    texts, metas = load_documents(args.docs)
    stops = city_stopwords(metas)

    emb_path = args.reuse_embeddings or (args.out / "embeddings.npy")
    if emb_path.exists():
        print(f"Loading embeddings: {emb_path}", flush=True)
        embeddings = np.load(emb_path)
        assert embeddings.shape[0] == len(texts)
    else:
        from sentence_transformers import SentenceTransformer

        print("Encoding documents...", flush=True)
        model = SentenceTransformer(args.embedding_model)
        embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        np.save(emb_path, embeddings)
        print(f"Saved embeddings: {emb_path}", flush=True)

    grid = []
    for mcs in [15, 20, 25, 30, 40, 50]:
        for method in ["eom", "leaf"]:
            grid.append((mcs, method))

    trials = []
    best = None
    best_model = None
    best_topics = None
    for mcs, method in grid:
        print(f"Fitting min_cluster_size={mcs}, method={method} ...", flush=True)
        topic_model, topics, summary = fit_one(texts, embeddings, stops, mcs, method)
        trials.append(summary)
        print(
            f"  -> n_topics={summary['n_topics']} outlier={summary['outlier_rate']:.4f} score={summary['score']:.3f}",
            flush=True,
        )
        if best is None or summary["score"] > best["score"]:
            best = summary
            best_model = topic_model
            best_topics = topics

    (args.out / "param_sweep.json").write_text(
        json.dumps({"trials": trials, "selected": best}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    assert best_model is not None and best is not None
    print(f"Selected: {best}", flush=True)

    # compact topics.json (keywords list only, all words)
    full_rows = dump_full_keywords(
        best_model,
        args.out / "topics_full_keywords.json",
        args.out / "topics_full_keywords.csv",
    )
    compact = [
        {
            "topic_id": t["topic_id"],
            "count": t["count"],
            "name": t["name"],
            "n_keywords": t["n_keywords"],
            "keywords": t["keywords"],  # ALL keywords
            "top_keywords": t["keywords"][:10],
        }
        for t in full_rows
    ]
    (args.out / "topics.json").write_text(
        json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    assign_stats = export_assignments(metas, best_topics, args.out / "doc_topics.jsonl")
    best_model.save(args.out / "bertopic_model", serialization="safetensors", save_ctfidf=True)

    report = {
        "method": "bertopic+sbert+umap+hdbscan+param_sweep",
        "selected": best,
        "n_documents": len(texts),
        "assignment": assign_stats,
        "embedding_model": args.embedding_model,
        "keyword_export": "all positive c-TF-IDF terms per topic",
        "n_topics": best["n_topics"],
        "trials": trials,
    }
    (args.out / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
