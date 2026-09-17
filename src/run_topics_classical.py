"""E2 tracer-bullet topic model without neural embeddings.

Mirrors BERTopic stages with classical methods so the full scoring pipeline
can run while torch/SBERT installs:

  TF-IDF vectors -> TruncatedSVD -> Agglomerative/HDBSCAN clustering
  -> class-based TF-IDF keywords

Replace with `run_bertopic.py` (SBERT+UMAP+HDBSCAN) for the scheme-faithful run.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def load_documents(path: Path):
    texts, metas = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])
            metas.append(obj)
    return texts, metas


def city_stopwords(metas: list[dict]) -> set[str]:
    """Exclude city lexical identity so clusters capture themes, not city names."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    stops = set(ENGLISH_STOP_WORDS)
    for m in metas:
        for raw in (m.get("city_id"), m.get("city_name")):
            if not raw:
                continue
            parts = str(raw).replace("_", " ").replace("-", " ").lower().split()
            stops.update(parts)
            stops.add("".join(parts))
    # common geo boilerplate that collapses topics into place-identity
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
    return stops


def c_tfidf_keywords(texts: list[str], labels: np.ndarray, stop_words, top_n: int = 10):
    """Approximate c-TF-IDF keywords per cluster."""
    analyzer = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.7,
        stop_words=list(stop_words),
    ).build_analyzer()

    # document-level token counts
    doc_tokens = [Counter(analyzer(t)) for t in texts]
    vocab = sorted({tok for c in doc_tokens for tok in c})
    vocab_index = {t: i for i, t in enumerate(vocab)}
    n_docs = len(texts)
    # class term counts
    classes = sorted(set(int(x) for x in labels if int(x) != -1))
    class_tf = {c: np.zeros(len(vocab), dtype=float) for c in classes}
    class_size = Counter(int(x) for x in labels if int(x) != -1)
    for toks, lab in zip(doc_tokens, labels):
        lab = int(lab)
        if lab == -1:
            continue
        for tok, cnt in toks.items():
            class_tf[lab][vocab_index[tok]] += cnt

    # A = average words per class, f_x = word count across classes
    A = np.mean([class_tf[c].sum() for c in classes]) if classes else 1.0
    f = np.zeros(len(vocab), dtype=float)
    for c in classes:
        f += class_tf[c]
    f = np.maximum(f, 1.0)

    out = {}
    for c in classes:
        t = class_tf[c]
        # c-TF-IDF ~ (t / sum_t) * log(1 + A / f)
        scores = (t / max(t.sum(), 1.0)) * np.log(1.0 + A / f)
        idx = np.argsort(scores)[::-1][:top_n]
        out[c] = [vocab[i] for i in idx if scores[i] > 0]
    return out


def fit_topics(
    texts: list[str],
    stop_words,
    n_topics: int = 40,
    svd_dim: int = 50,
    random_state: int = 42,
):
    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.6,
        stop_words=list(stop_words),
    )
    X = vectorizer.fit_transform(texts)
    svd = TruncatedSVD(n_components=min(svd_dim, X.shape[1] - 1), random_state=random_state)
    Z = normalize(svd.fit_transform(X))

    # Prefer HDBSCAN if available; else agglomerative with fixed K
    labels = None
    method = None
    try:
        import hdbscan

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=max(25, len(texts) // (n_topics * 3)),
            metric="euclidean",
            cluster_selection_method="eom",
        )
        labels = clusterer.fit_predict(Z)
        method = "tfidf+svd+hdbscan"
        # if too many outliers / too few clusters, fall through
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        if n_clusters < 8:
            labels = None
    except Exception:
        labels = None

    if labels is None:
        model = AgglomerativeClustering(n_clusters=n_topics)
        labels = model.fit_predict(Z)
        method = "tfidf+svd+agglomerative"

    labels = np.asarray(labels, dtype=int)
    kws = c_tfidf_keywords(texts, labels, stop_words=stop_words, top_n=10)
    return labels, kws, method


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-topics", type=int, default=40)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    texts, metas = load_documents(args.docs)
    stops = city_stopwords(metas)
    labels, kws, method = fit_topics(texts, stop_words=stops, n_topics=args.n_topics)

    topic_rows = []
    counts = Counter(int(x) for x in labels)
    for tid, count in sorted(counts.items()):
        topic_rows.append(
            {
                "topic_id": int(tid),
                "count": int(count),
                "name": f"{tid}_" + "_".join(kws.get(int(tid), [])[:4]),
                "top_keywords": kws.get(int(tid), [])
            }
        )
    (args.out / "topics.json").write_text(
        json.dumps(topic_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    outlier = 0
    with (args.out / "doc_topics.jsonl").open("w", encoding="utf-8") as f:
        for meta, tid in zip(metas, labels):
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

    non_out = [t for t in topic_rows if t["topic_id"] != -1]
    report = {
        "method": method,
        "provisional": True,
        "note": "Replace with SBERT BERTopic (src/run_bertopic.py) when torch is available.",
        "n_documents": len(texts),
        "n_topics": len(non_out),
        "n_outliers": outlier,
        "outlier_rate": outlier / max(len(texts), 1),
        "top_topics": non_out[:15],
    }
    (args.out / "run_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
