"""
BERTopic 初始主题建模（第一阶段）
按 要求 文档：合并全城市语料、文档切分、多组 HDBSCAN 参数对比、输出初始主题。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from bertopic import BERTopic
from hdbscan import HDBSCAN
from nltk.corpus import wordnet as wn
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_score
from umap import UMAP

# ---------------------------------------------------------------------------
# 路径与常量（与 要求 一致）
# ---------------------------------------------------------------------------
MIN_CHARS = 300
MAX_WORDS_WHOLE_DOC = 5000
CHUNK_MIN_WORDS = 500
CHUNK_MAX_WORDS = 800
CHUNK_TARGET_WORDS = 650

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
UMAP_PARAMS = {
    "n_neighbors": 15,
    "n_components": 5,
    "min_dist": 0.0,
    "metric": "cosine",
    "random_state": 42,
}

# 导出主题词时额外过滤的虚词/无意义词（含英文停用词）
EXTRA_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "as", "by", "with", "from", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "shall", "can",
    "it", "its", "this", "that", "these", "those", "i", "you", "he",
    "she", "we", "they", "them", "his", "her", "our", "your", "their",
    "my", "me", "him", "us", "also", "just", "more", "most", "other",
    "some", "such", "no", "not", "only", "own", "same", "so", "than",
    "too", "very", "de", "la", "le", "al", "el", "text", "title",
    "www", "http", "https", "com", "org", "html",
    "like", "ll", "ve", "re", "don", "doesn", "didn", "won",
    # 图库/网页噪声，以及 WordNet 易误判为形容词的弱词
    "free", "stock", "royalty", "available", "related", "based", "used",
    "known", "including", "following", "various", "several", "many",
    "much", "few", "able", "unable", "ready", "open", "closed",
    "located", "designed", "filled", "spent", "looking", "taking",
    "walking", "living", "animal", "set", "past", "light", "right",
    "away", "near", "far", "center", "centre", "home", "star",
    "choice", "sunset", "chicken", "bay", "world", "made", "given",
    "said", "left", "done", "seen", "found", "come", "went",
    "ain", "neo", "live", "loved", "starting", "sure", "single",
    "additional", "complete", "built", "shaped", "transformed",
    "inspired", "packed", "inside", "outside", "future", "better",
}
TOPIC_STOPWORDS = set(ENGLISH_STOP_WORDS) | EXTRA_STOPWORDS

# 主题代表词仅保留形容词（WordNet ADJ / ADJ-SAT）
KEYWORDS_ADJECTIVES_ONLY = True

# BERTopic 在 c-TF-IDF 层提取代表词的上限（官方默认 10，最大建议 100）
BERTOPIC_TOP_N_WORDS = 100

# WordNet 形容词判定缓存
_ADJECTIVE_CACHE: dict[str, bool] = {}

HDBSCAN_GRID = [
    {"min_cluster_size": 10, "cluster_selection_method": "eom"},
    {"min_cluster_size": 15, "cluster_selection_method": "eom"},
    {"min_cluster_size": 20, "cluster_selection_method": "eom"},
    {"min_cluster_size": 30, "cluster_selection_method": "eom"},
    {"min_cluster_size": 50, "cluster_selection_method": "eom"},
    {"min_cluster_size": 15, "cluster_selection_method": "leaf"},
    {"min_cluster_size": 30, "cluster_selection_method": "leaf"},
]


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text, flags=re.UNICODE))


def split_into_chunks(text: str, target_words: int = CHUNK_TARGET_WORDS) -> list[str]:
    words = re.findall(r"\S+", text)
    if not words:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + target_words, len(words))
        chunk = " ".join(words[start:end])
        if word_count(chunk) >= CHUNK_MIN_WORDS or end == len(words):
            chunks.append(chunk)
        elif chunks:
            chunks[-1] = chunks[-1] + " " + chunk
        else:
            chunks.append(chunk)
        start = end
    return chunks


def make_page_id(city_id: str, rank: int, url: str) -> str:
    url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
    return f"{city_id}_{rank}_{url_hash}"


@dataclass
class DocumentRecord:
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


def load_pages(data_dir: Path) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    for jsonl_path in sorted(data_dir.glob("*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{jsonl_path}:{line_no} JSON 解析失败") from exc
                row["_source_file"] = jsonl_path.name
                pages.append(row)
    return pages


def build_documents(pages: list[dict[str, Any]]) -> tuple[list[DocumentRecord], dict[str, int]]:
    stats = {
        "total_pages": len(pages),
        "skipped_short": 0,
        "whole_doc": 0,
        "chunked_pages": 0,
        "total_documents": 0,
    }
    documents: list[DocumentRecord] = []
    doc_counter = 0

    for page in pages:
        text = (page.get("text") or "").strip()
        if len(text) < MIN_CHARS:
            stats["skipped_short"] += 1
            continue

        city_id = page.get("city_id", "")
        city_name = page.get("city_name", city_id)
        rank = int(page.get("rank", 0))
        url = page.get("url", "")
        source_file = page.get("_source_file", "")
        page_id = make_page_id(city_id, rank, url)
        wc = word_count(text)

        if wc < MAX_WORDS_WHOLE_DOC:
            chunks = [text]
            stats["whole_doc"] += 1
        else:
            chunks = split_into_chunks(text)
            stats["chunked_pages"] += 1

        chunk_total = len(chunks)
        for chunk_index, chunk_text in enumerate(chunks):
            doc_counter += 1
            documents.append(
                DocumentRecord(
                    doc_id=f"doc_{doc_counter:06d}",
                    page_id=page_id,
                    city_id=city_id,
                    city_name=city_name,
                    rank=rank,
                    url=url,
                    chunk_index=chunk_index,
                    chunk_total=chunk_total,
                    text=chunk_text,
                    word_count=word_count(chunk_text),
                    char_count=len(chunk_text),
                    source_file=source_file,
                )
            )

    stats["total_documents"] = len(documents)
    return documents, stats


def documents_to_dataframe(documents: list[DocumentRecord]) -> pd.DataFrame:
    return pd.DataFrame([doc.__dict__ for doc in documents])


def is_adjective(word: str) -> bool:
    """用 WordNet 判断词是否主要为形容词。

    规则：存在形容词义项，且满足其一——
    1) 首义为形容词；或
    2) 无名词义项；或
    3) 形容词义项数严格多于名词义项数（避免 bay/world/chicken 等名词误入）。
    """
    w = word.strip().lower()
    if w in _ADJECTIVE_CACHE:
        return _ADJECTIVE_CACHE[w]
    # 仅对单词语做 POS 判定；短语一律不视为形容词代表词
    if not w or " " in w or not w.isalpha():
        _ADJECTIVE_CACHE[w] = False
        return False
    try:
        syns = wn.synsets(w)
    except LookupError as exc:
        raise SystemExit(
            "未找到 NLTK WordNet。请先运行: "
            "python -c \"import nltk; nltk.download('wordnet')\""
        ) from exc
    if not syns:
        _ADJECTIVE_CACHE[w] = False
        return False

    adj_syns = [s for s in syns if s.pos() in ("a", "s")]
    noun_syns = [s for s in syns if s.pos() == "n"]
    if not adj_syns:
        ok = False
    elif syns[0].pos() in ("a", "s"):
        ok = True
    elif not noun_syns:
        ok = True
    else:
        ok = len(adj_syns) > len(noun_syns)

    _ADJECTIVE_CACHE[w] = ok
    return ok


def is_valid_topic_keyword(word: str) -> bool:
    w = word.strip().lower()
    if not w or len(w) < 2:
        return False
    if w in TOPIC_STOPWORDS:
        return False
    if w.isdigit():
        return False
    if len(w) <= 2 and not w.isalpha():
        return False
    if KEYWORDS_ADJECTIVES_ONLY and not is_adjective(w):
        return False
    return True


def adjective_analyzer(text: str) -> list[str]:
    """CountVectorizer 分析器：只保留英文形容词 unigram，供 c-TF-IDF 使用。"""
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    return [t for t in tokens if len(t) >= 2 and t not in TOPIC_STOPWORDS and is_adjective(t)]


def extract_filtered_keywords(topic_model: BERTopic, topic_id: int) -> list[str]:
    """从 c-TF-IDF 矩阵按分值降序取代表词（最多 BERTOPIC_TOP_N_WORDS）。

    默认仅保留形容词，过滤虚词与图库噪声词。
    """
    if topic_id == -1 or topic_id not in topic_model.topic_representations_:
        return []

    topic_keys = sorted(topic_model.topic_representations_.keys())
    row_idx = topic_keys.index(topic_id)

    row = topic_model.c_tf_idf_[row_idx]
    scores = row.toarray().ravel() if sp.issparse(row) else np.asarray(row).ravel()
    features = topic_model.vectorizer_model.get_feature_names_out()
    max_words = max(getattr(topic_model, "top_n_words", BERTOPIC_TOP_N_WORDS), BERTOPIC_TOP_N_WORDS)

    keywords: list[str] = []
    seen: set[str] = set()
    for idx in np.argsort(-scores):
        if scores[idx] <= 0:
            break
        w = str(features[idx]).strip()
        wl = w.lower()
        if is_valid_topic_keyword(w) and wl not in seen:
            seen.add(wl)
            keywords.append(wl)
            if len(keywords) >= max_words:
                break
    return keywords


def topic_keywords_table(topic_model: BERTopic) -> pd.DataFrame:
    """输出主题代表词（默认仅形容词，已去虚词）。"""
    rows = []
    topic_info = topic_model.get_topic_info()
    all_keywords: list[list[str]] = []

    for _, row in topic_info.iterrows():
        topic_id = int(row["Topic"])
        keywords = [] if topic_id == -1 else extract_filtered_keywords(topic_model, topic_id)
        all_keywords.append(keywords)
        if topic_id == -1:
            name = f"-1_outlier"
        elif keywords:
            name = f"{topic_id}_{'_'.join(keywords[:5])}"
        else:
            name = f"{topic_id}_no_keywords"
        rows.append(
            {
                "topic_id": topic_id,
                "count": int(row["Count"]),
                "name": name,
                "keyword_count": len(keywords),
                "top_keywords": ", ".join(keywords),
            }
        )

    max_kw = max((len(kw) for kw in all_keywords), default=0)
    for i, row in enumerate(rows):
        for j in range(max_kw):
            row[f"kw_{j + 1}"] = all_keywords[i][j] if j < len(all_keywords[i]) else ""
    return pd.DataFrame(rows)


def make_bertopic_model(embedding_model: SentenceTransformer, hdbscan_model: HDBSCAN) -> BERTopic:
    umap_model = UMAP(**UMAP_PARAMS)
    # 形容词模式：c-TF-IDF 词表仅含形容词，避免城市名等名词主导代表词
    if KEYWORDS_ADJECTIVES_ONLY:
        vectorizer_model = CountVectorizer(
            analyzer=adjective_analyzer,
            ngram_range=(1, 1),
            min_df=2,
        )
    else:
        vectorizer_model = CountVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2)
    return BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        top_n_words=BERTOPIC_TOP_N_WORDS,
        calculate_probabilities=True,
        verbose=False,
    )


def evaluate_run(
    topics: list[int],
    embeddings: np.ndarray,
    topic_model: BERTopic,
) -> dict[str, Any]:
    topics_arr = np.array(topics)
    n_outliers = int((topics_arr == -1).sum())
    n_docs = len(topics_arr)
    outlier_ratio = n_outliers / n_docs if n_docs else 1.0

    topic_info = topic_model.get_topic_info()
    real_topics = topic_info[topic_info["Topic"] != -1]
    n_topics = len(real_topics)

    # 非离群文档的轮廓系数（样本过大时子采样）
    silhouette = np.nan
    mask = topics_arr != -1
    if mask.sum() >= 20 and len(set(topics_arr[mask])) >= 2:
        idx = np.where(mask)[0]
        if len(idx) > 3000:
            rng = np.random.default_rng(42)
            idx = rng.choice(idx, size=3000, replace=False)
        try:
            silhouette = float(
                silhouette_score(
                    embeddings[idx],
                    topics_arr[idx],
                    metric="cosine",
                    sample_size=min(len(idx), 2000),
                )
            )
        except Exception:
            silhouette = np.nan

    # 主题规模均衡性：越小越好（用变异系数）
    if n_topics > 0:
        sizes = real_topics["Count"].astype(float).values
        cv_size = float(sizes.std() / sizes.mean()) if sizes.mean() > 0 else np.nan
        min_topic_size = int(sizes.min())
    else:
        cv_size = np.nan
        min_topic_size = 0

    # 综合评分：主题数适中、离群率低、轮廓系数高、规模不太悬殊
    topic_penalty = abs(n_topics - 25) / 25  # 期望约 20-30 个主题
    score = (
        (1 - outlier_ratio) * 2.0
        + (silhouette if not np.isnan(silhouette) else 0) * 1.5
        - topic_penalty * 0.8
        - min(cv_size, 3.0) * 0.2
    )

    return {
        "n_documents": n_docs,
        "n_topics": n_topics,
        "n_outliers": n_outliers,
        "outlier_ratio": round(outlier_ratio, 4),
        "silhouette_cosine": round(silhouette, 4) if not np.isnan(silhouette) else None,
        "min_topic_size": min_topic_size,
        "topic_size_cv": round(cv_size, 4) if not np.isnan(cv_size) else None,
        "selection_score": round(score, 4),
    }


def run_parameter_grid(
    docs: list[str],
    embeddings: np.ndarray,
    embedding_model: SentenceTransformer,
    output_dir: Path,
) -> tuple[pd.DataFrame, BERTopic, dict[str, Any]]:
    comparison_rows = []
    best_model: BERTopic | None = None
    best_meta: dict[str, Any] | None = None
    best_topics: list[int] | None = None
    best_probs: np.ndarray | None = None

    grid_dir = output_dir / "param_runs"
    grid_dir.mkdir(parents=True, exist_ok=True)

    for params in HDBSCAN_GRID:
        run_name = f"mcs{params['min_cluster_size']}_{params['cluster_selection_method']}"
        print(f"\n>>> 运行参数组合: {run_name}")

        hdbscan_model = HDBSCAN(
            min_cluster_size=params["min_cluster_size"],
            cluster_selection_method=params["cluster_selection_method"],
            prediction_data=True,
        )
        topic_model = make_bertopic_model(embedding_model, hdbscan_model)
        topics, probs = topic_model.fit_transform(docs, embeddings)
        metrics = evaluate_run(topics, embeddings, topic_model)
        row = {**params, "run_name": run_name, **metrics}
        comparison_rows.append(row)

        # 保存该组参数的主题关键词
        kw_df = topic_keywords_table(topic_model)
        kw_df.to_csv(grid_dir / f"topics_{run_name}.csv", index=False, encoding="utf-8-sig")

        if best_meta is None or row["selection_score"] > best_meta["selection_score"]:
            best_model = topic_model
            best_meta = row
            best_topics = list(topics)
            best_probs = probs

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        "selection_score", ascending=False
    )
    assert best_model is not None and best_meta is not None
    assert best_topics is not None

    return comparison_df, best_model, {
        "best_run": best_meta,
        "topics": best_topics,
        "probs": best_probs,
    }


def save_document_assignments(
    doc_df: pd.DataFrame,
    topics: list[int],
    probs: np.ndarray | None,
    output_path: Path,
) -> None:
    records = doc_df.copy()
    records["topic_id"] = topics
    records["is_outlier"] = records["topic_id"] == -1

    if probs is not None:
        if probs.ndim == 1:
            records["topic_probability"] = probs
        else:
            assigned_prob = []
            for topic_id, row_probs in zip(topics, probs):
                if topic_id == -1 or row_probs is None:
                    assigned_prob.append(None)
                elif topic_id < len(row_probs):
                    assigned_prob.append(float(row_probs[topic_id]))
                else:
                    assigned_prob.append(float(np.max(row_probs)))
            records["topic_probability"] = assigned_prob
    else:
        records["topic_probability"] = None

    records.to_json(output_path, orient="records", lines=True, force_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="BERTopic 初始主题建模")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "website" / "data" / "1last_data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
    )
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    parser.add_argument(
        "--regenerate-keywords-only",
        action="store_true",
        help="仅从已保存的 bertopic_model_best 重新导出主题词（不重新训练）",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    model_dir = args.output_dir / "bertopic_model_best"
    if args.regenerate_keywords_only:
        if not model_dir.exists():
            raise SystemExit(f"未找到已保存模型: {model_dir}")
        mode = "仅形容词" if KEYWORDS_ADJECTIVES_ONLY else "全部词性"
        print(f"从已保存模型重新导出主题词（{mode}、过滤虚词）...")
        best_model = BERTopic.load(str(model_dir))
        topics_df = topic_keywords_table(best_model)
        topics_df.to_csv(
            args.output_dir / "topics_initial.csv",
            index=False,
            encoding="utf-8-sig",
        )
        grid_dir = args.output_dir / "param_runs"
        if grid_dir.exists():
            for csv_path in grid_dir.glob("topics_*.csv"):
                # param_runs 需完整重跑才能更新；此处仅更新主结果
                pass
        print(f"   主题数: {len(topics_df)}")
        print(f"   平均关键词数: {topics_df['keyword_count'].mean():.1f}")
        print(f"   示例 Topic 8: {topics_df.loc[topics_df['topic_id'] == 8, 'top_keywords'].iloc[0]}")
        print(f"\n完成。已更新: {args.output_dir / 'topics_initial.csv'}")
        return

    print("1. 加载城市网页数据...")
    pages = load_pages(args.data_dir)
    print(f"   共加载 {len(pages)} 条网页记录（{len(list(args.data_dir.glob('*.jsonl')))} 个城市文件）")

    print("2. 按规则构建 document（合并全语料）...")
    documents, prep_stats = build_documents(pages)
    doc_df = documents_to_dataframe(documents)
    docs = doc_df["text"].tolist()

    doc_df.to_json(
        args.output_dir / "documents_prepared.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )
    with (args.output_dir / "preparation_stats.json").open("w", encoding="utf-8") as f:
        json.dump(prep_stats, f, ensure_ascii=False, indent=2)

    print(f"   有效 document 数: {prep_stats['total_documents']}")
    print(f"   丢弃（<{MIN_CHARS} 字符）: {prep_stats['skipped_short']}")
    print(f"   整页 document: {prep_stats['whole_doc']}")
    print(f"   切分长页: {prep_stats['chunked_pages']}")

    print("3. SBERT 向量化...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = embedding_model.encode(
        docs,
        batch_size=args.embedding_batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    np.save(args.output_dir / "embeddings.npy", embeddings)

    print("4. 多组 HDBSCAN 参数建模与对比...")
    comparison_df, best_model, best_result = run_parameter_grid(
        docs, embeddings, embedding_model, args.output_dir
    )
    comparison_df.to_csv(
        args.output_dir / "hdbscan_param_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    best_run = best_result["best_run"]
    best_topics = best_result["topics"]
    best_probs = best_result["probs"]

    print("\n5. 保存最优模型结果...")
    print(
        f"   最优参数: min_cluster_size={best_run['min_cluster_size']}, "
        f"method={best_run['cluster_selection_method']}"
    )
    print(
        f"   主题数={best_run['n_topics']}, 离群率={best_run['outlier_ratio']}, "
        f"评分={best_run['selection_score']}"
    )

    topics_df = topic_keywords_table(best_model)
    topics_df.to_csv(
        args.output_dir / "topics_initial.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_document_assignments(
        doc_df,
        best_topics,
        best_probs,
        args.output_dir / "document_topic_assignments.jsonl",
    )
    best_model.save(
        str(args.output_dir / "bertopic_model_best"),
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=EMBEDDING_MODEL_NAME,
    )

    summary = {
        "run_timestamp_utc": run_ts,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "umap_params": UMAP_PARAMS,
        "hdbscan_grid": HDBSCAN_GRID,
        "preparation_stats": prep_stats,
        "best_run": best_run,
        "data_dir": str(args.data_dir),
        "n_cities": len(list(args.data_dir.glob("*.jsonl"))),
    }
    with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n完成。输出目录: {args.output_dir}")


if __name__ == "__main__":
    main()
