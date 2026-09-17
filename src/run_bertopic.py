"""E2: unified BERTopic over all-city documents."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS


def load_documents(path: Path) -> tuple[list[str], list[dict]]:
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


def fit_bertopic(
    texts: list[str],
    stop_words: list[str] | None = None,
    min_cluster_size: int = 30,
    cluster_selection_method: str = "eom",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    calculate_probabilities: bool = False,
):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from umap import UMAP

    emb_model = SentenceTransformer(embedding_model)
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
        stop_words=stop_words or "english",
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.7,
    )
    topic_model = BERTopic(
        embedding_model=emb_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        calculate_probabilities=calculate_probabilities,
        verbose=True,
    )
    topics, probs = topic_model.fit_transform(texts)
    return topic_model, topics, probs


def export_topics(topic_model, out_dir: Path, top_n: int = 10) -> list[dict]:
    info = topic_model.get_topic_info()
    rows = []
    for _, r in info.iterrows():
        tid = int(r["Topic"])
        if tid == -1:
            kws = []
        else:
            kws = [w for w, _ in topic_model.get_topic(tid)[:top_n]]
        rows.append(
            {
                "topic_id": tid,
                "count": int(r["Count"]),
                "name": str(r.get("Name", "")),
                "top_keywords": kws,
            }
        )
    (out_dir / "topics.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    info.to_csv(out_dir / "topic_info.csv", index=False)
    return rows


def export_assignments(
    metas: list[dict],
    topics: list[int],
    out_path: Path,
) -> dict:
    outlier = 0
    with out_path.open("w", encoding="utf-8") as f:
        for meta, tid in zip(metas, topics):
            if int(tid) == -1:
                outlier += 1
            row = {
                "doc_id": meta["doc_id"],
                "page_id": meta["page_id"],
                "city_id": meta["city_id"],
                "rank": meta["rank"],
                "topic_id": int(tid),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"n_docs": len(topics), "n_outliers": outlier, "outlier_rate": outlier / max(len(topics), 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-cluster-size", type=int, default=30)
    parser.add_argument("--cluster-selection-method", default="eom")
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.out.mkdir(parents=True, exist_ok=True)
    texts, metas = load_documents(args.docs)
    stops = city_stopwords(metas)
    topic_model, topics, _probs = fit_bertopic(
        texts,
        stop_words=stops,
        min_cluster_size=args.min_cluster_size,
        cluster_selection_method=args.cluster_selection_method,
        embedding_model=args.embedding_model,
    )
    topic_rows = export_topics(topic_model, args.out)
    assign_stats = export_assignments(metas, topics, args.out / "doc_topics.jsonl")
    topic_model.save(args.out / "bertopic_model", serialization="safetensors", save_ctfidf=True)

    non_outlier = [t for t in topic_rows if t["topic_id"] != -1]
    report = {
        "method": "bertopic+sbert+umap+hdbscan",
        "n_documents": len(texts),
        "n_topics": len(non_outlier),
        "min_cluster_size": args.min_cluster_size,
        "cluster_selection_method": args.cluster_selection_method,
        "embedding_model": args.embedding_model,
        "n_stopwords": len(stops),
        "assignment": assign_stats,
        "top_topics": non_outlier[:20],
    }
    (args.out / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out / "config.json").write_text(
        json.dumps(
            {
                "min_cluster_size": args.min_cluster_size,
                "cluster_selection_method": args.cluster_selection_method,
                "embedding_model": args.embedding_model,
                "n_documents": len(texts),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
