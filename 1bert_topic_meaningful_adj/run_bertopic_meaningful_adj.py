"""
第 1 步：有意义形容词 BERTopic（本轮独立重跑）

拍板：
- 不做 LLM 合并
- 只用黑名单（无白名单）
- 代表词导出全部（过滤后全部正分形容词）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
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
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.metrics import silhouette_score
from umap import UMAP

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DEFAULT_ZIP = PROJECT / "1last_data.zip"
DEFAULT_DATA = ROOT / "data" / "1last_data"
DEFAULT_OUTPUT = ROOT / "output"

MIN_CHARS = 300
MAX_WORDS_WHOLE_DOC = 5000
CHUNK_MIN_WORDS = 500
CHUNK_TARGET_WORDS = 650

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
UMAP_PARAMS = {
    "n_neighbors": 15,
    "n_components": 5,
    "min_dist": 0.0,
    "metric": "cosine",
    "random_state": 42,
}

# 空壳 / 无意义形容词黑名单（本轮只用黑名单，无白名单）
IMPRESSION_BLACKLIST = {
    # 空壳评价
    "best", "great", "good", "nice", "amazing", "perfect", "excellent",
    "awesome", "fantastic", "wonderful", "incredible", "outstanding",
    "superb", "fabulous", "lovely", "fine", "okay", "ok",
    # 弱通用尺度
    "new", "old", "big", "small", "large", "little", "major", "main",
    "huge", "tiny", "long", "short", "high", "low", "higher", "lower",
    "largest", "smallest", "biggest", "oldest", "latest", "early", "late",
    "later", "earlier", "greater", "lesser", "more", "most", "many", "much",
    "few", "several", "various", "different", "same", "other", "such",
    "real", "true", "actual", "general", "common", "special", "important",
    "significant", "necessary", "essential", "additional", "extra",
    "entire", "whole", "full", "half", "complete", "total",
    # 网页/图库噪声
    "free", "stock", "royalty", "available", "related", "based", "used",
    "known", "including", "following", "able", "unable", "ready",
    "open", "closed", "located", "designed", "filled", "spent",
    "looking", "taking", "walking", "living", "made", "given", "said",
    "left", "done", "seen", "found", "come", "went", "taken", "held",
    "moved", "opened", "established", "considered", "according",
    "situated", "surrounded", "covered", "connected", "included",
    "required", "owned", "signed", "announced", "published", "ranked",
    "working", "running", "moving", "changing", "increasing",
    # 易误判/弱印象
    "right", "left", "light", "dark", "black", "white", "blue", "red",
    "green", "yellow", "golden", "past", "future", "present",
    "home", "star", "world", "center", "centre", "bay", "set",
    "ain", "neo", "sure", "single", "double", "personal", "private",
    "public", "official", "original", "local", "national", "international",
    "global", "foreign", "domestic", "regional", "federal", "municipal",
    "united", "average", "median", "primary", "secondary", "central",
    "northern", "southern", "eastern", "western", "nearby", "close",
    "far", "away", "inside", "outside", "online", "digital",
    "better", "worse", "easier", "harder", "hard", "easy", "quick",
    "ultimate", "ideal", "perfect", "possible", "likely", "certain",
}

TOPIC_STOPWORDS = set(ENGLISH_STOP_WORDS) | IMPRESSION_BLACKLIST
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


def safe_print(msg: str) -> None:
    try:
        print(msg, flush=True)
    except UnicodeEncodeError:
        sys.stdout.buffer.write((msg + "\n").encode("utf-8", errors="replace"))
        sys.stdout.flush()


def ensure_data_dir(zip_path: Path, data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    existing = list(data_dir.glob("*.jsonl"))
    if len(existing) >= 40:
        return data_dir
    if not zip_path.exists():
        raise SystemExit(f"找不到语料 zip: {zip_path}")
    safe_print(f"解压语料到 {data_dir} ...")
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.endswith(".jsonl"):
                continue
            target = data_dir / Path(name).name
            with zf.open(name) as src, target.open("wb") as dst:
                dst.write(src.read())
    return data_dir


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
                row = json.loads(line)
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
    w = word.strip().lower()
    if w in _ADJECTIVE_CACHE:
        return _ADJECTIVE_CACHE[w]
    if not w or " " in w or not w.isalpha():
        _ADJECTIVE_CACHE[w] = False
        return False
    try:
        syns = wn.synsets(w)
    except LookupError as exc:
        raise SystemExit(
            "未找到 NLTK WordNet。请先运行: "
            "python -c \"import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')\""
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


def is_valid_impression_adj(word: str) -> bool:
    w = word.strip().lower()
    if not w or len(w) < 3:
        return False
    if w in TOPIC_STOPWORDS or w in IMPRESSION_BLACKLIST:
        return False
    if w.isdigit() or not w.isalpha():
        return False
    if not is_adjective(w):
        return False
    return True


def adjective_analyzer(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    return [t for t in tokens if is_valid_impression_adj(t)]


def extract_all_impression_keywords(topic_model: BERTopic, topic_id: int) -> list[tuple[str, float]]:
    """导出该主题全部通过过滤的正分形容词（不截断 top-K）。"""
    if topic_id == -1 or topic_id not in topic_model.topic_representations_:
        return []
    topic_keys = sorted(topic_model.topic_representations_.keys())
    row_idx = topic_keys.index(topic_id)
    row = topic_model.c_tf_idf_[row_idx]
    scores = row.toarray().ravel() if sp.issparse(row) else np.asarray(row).ravel()
    features = topic_model.vectorizer_model.get_feature_names_out()

    pairs: list[tuple[str, float]] = []
    seen: set[str] = set()
    for idx in np.argsort(-scores):
        if scores[idx] <= 0:
            break
        w = str(features[idx]).strip().lower()
        if is_valid_impression_adj(w) and w not in seen:
            seen.add(w)
            pairs.append((w, float(scores[idx])))
    return pairs


def topic_keywords_table(topic_model: BERTopic) -> pd.DataFrame:
    rows = []
    topic_info = topic_model.get_topic_info()
    all_pairs: list[list[tuple[str, float]]] = []
    for _, row in topic_info.iterrows():
        topic_id = int(row["Topic"])
        pairs = [] if topic_id == -1 else extract_all_impression_keywords(topic_model, topic_id)
        all_pairs.append(pairs)
        keywords = [w for w, _ in pairs]
        if topic_id == -1:
            name = "-1_outlier"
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
                "all_keywords": ", ".join(keywords),
            }
        )
    max_kw = max((len(p) for p in all_pairs), default=0)
    for i, row in enumerate(rows):
        for j in range(max_kw):
            if j < len(all_pairs[i]):
                row[f"kw_{j + 1}"] = all_pairs[i][j][0]
                row[f"score_{j + 1}"] = all_pairs[i][j][1]
            else:
                row[f"kw_{j + 1}"] = ""
                row[f"score_{j + 1}"] = ""
    return pd.DataFrame(rows)


def topic_keywords_long(topic_model: BERTopic) -> pd.DataFrame:
    rows = []
    topic_info = topic_model.get_topic_info()
    sizes = {int(r["Topic"]): int(r["Count"]) for _, r in topic_info.iterrows()}
    for topic_id, count in sizes.items():
        if topic_id == -1:
            continue
        pairs = extract_all_impression_keywords(topic_model, topic_id)
        for rank, (kw, score) in enumerate(pairs, start=1):
            rows.append(
                {
                    "topic_id": topic_id,
                    "topic_doc_count": count,
                    "keyword_rank": rank,
                    "keyword": kw,
                    "ctfidf_score": score,
                }
            )
    return pd.DataFrame(rows)


def make_bertopic_model(embedding_model: SentenceTransformer, hdbscan_model: HDBSCAN) -> BERTopic:
    umap_model = UMAP(**UMAP_PARAMS)
    vectorizer_model = CountVectorizer(
        analyzer=adjective_analyzer,
        ngram_range=(1, 1),
        min_df=3,
    )
    return BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        top_n_words=100,  # 模型内部缓存；导出时用矩阵取「全部」
        calculate_probabilities=True,
        verbose=False,
    )


def evaluate_run(topics: list[int], embeddings: np.ndarray, topic_model: BERTopic) -> dict[str, Any]:
    topics_arr = np.array(topics)
    n_outliers = int((topics_arr == -1).sum())
    n_docs = len(topics_arr)
    outlier_ratio = n_outliers / n_docs if n_docs else 1.0
    topic_info = topic_model.get_topic_info()
    real_topics = topic_info[topic_info["Topic"] != -1]
    n_topics = len(real_topics)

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

    if n_topics > 0:
        sizes = real_topics["Count"].astype(float).values
        cv_size = float(sizes.std() / sizes.mean()) if sizes.mean() > 0 else np.nan
        min_topic_size = int(sizes.min())
    else:
        cv_size = np.nan
        min_topic_size = 0

    topic_penalty = abs(n_topics - 25) / 25
    score = (
        (1 - outlier_ratio) * 2.0
        + (silhouette if not np.isnan(silhouette) else 0) * 1.5
        - topic_penalty * 0.8
        - min(cv_size if not np.isnan(cv_size) else 3.0, 3.0) * 0.2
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
        safe_print(f"\n>>> 参数组合: {run_name}")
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
        kw_df = topic_keywords_table(topic_model)
        kw_df.to_csv(grid_dir / f"topics_{run_name}.csv", index=False, encoding="utf-8-sig")
        if best_meta is None or row["selection_score"] > best_meta["selection_score"]:
            best_model = topic_model
            best_meta = row
            best_topics = list(topics)
            best_probs = probs

    comparison_df = pd.DataFrame(comparison_rows).sort_values("selection_score", ascending=False)
    assert best_model is not None and best_meta is not None and best_topics is not None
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


def write_output_readme(output_dir: Path, summary: dict[str, Any], topics_df: pd.DataFrame) -> None:
    best = summary["best_run"]
    non = topics_df[topics_df["topic_id"] != -1]
    lines = [
        "# 本轮第 1 步产出速览",
        "",
        f"- 运行时间 (UTC): `{summary['run_timestamp_utc']}`",
        f"- 决策: 不做 LLM 合并；只用黑名单；代表词=全部有意义形容词",
        f"- 最优参数: `min_cluster_size={best['min_cluster_size']}`, "
        f"`method={best['cluster_selection_method']}`",
        f"- 主题数: **{best['n_topics']}**；离群率: **{best['outlier_ratio']}**",
        f"- 文档数: {best['n_documents']}",
        f"- 非离群主题平均词数: {non['keyword_count'].mean():.1f}",
        "",
        "## 主结果文件",
        "",
        "| 文件 | 说明 |",
        "|------|------|",
        "| `topics_all_keywords.csv` | 每主题全部印象形容词（宽表） |",
        "| `topics_all_keywords_long.csv` | 一行一词（长表） |",
        "| `document_topic_assignments.jsonl` | 文档→主题 |",
        "| `run_summary.json` | 运行摘要 |",
        "| `hdbscan_param_comparison.csv` | 参数对比 |",
        "| `impression_blacklist.json` | 本轮黑名单 |",
        "",
        "## 示例主题（前 5 个非离群）",
        "",
    ]
    for _, r in non.head(5).iterrows():
        preview = ", ".join(str(r["all_keywords"]).split(", ")[:12])
        lines.append(f"- Topic {int(r['topic_id'])} (n={int(r['count'])}): {preview}")
    (output_dir / "README_OUTPUT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="有意义形容词 BERTopic（第1步独立重跑）")
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--embedding-batch-size", type=int, default=64)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # 保存本轮黑名单，保证可复现
    blacklist_path = args.output_dir / "impression_blacklist.json"
    blacklist_path.write_text(
        json.dumps(
            {
                "policy": "blacklist_only_no_whitelist",
                "n_terms": len(IMPRESSION_BLACKLIST),
                "terms": sorted(IMPRESSION_BLACKLIST),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    data_dir = ensure_data_dir(args.zip_path, args.data_dir)
    safe_print("1. 加载城市网页数据...")
    pages = load_pages(data_dir)
    safe_print(f"   网页记录: {len(pages)}；城市文件: {len(list(data_dir.glob('*.jsonl')))}")

    safe_print("2. 构建 documents...")
    documents, prep_stats = build_documents(pages)
    doc_df = documents_to_dataframe(documents)
    docs = doc_df["text"].tolist()
    doc_df.to_json(args.output_dir / "documents_prepared.jsonl", orient="records", lines=True, force_ascii=False)
    (args.output_dir / "preparation_stats.json").write_text(
        json.dumps(prep_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    safe_print(f"   documents={prep_stats['total_documents']}")

    safe_print("3. SBERT 向量化...")
    # Prefer project-local NLTK data (avoids hung downloads mid-run).
    local_nltk = ROOT / "nltk_data"
    if local_nltk.exists():
        import nltk

        nltk.data.path.insert(0, str(local_nltk))
    try:
        wn.synsets("happy")
    except LookupError as exc:
        raise SystemExit(
            "未找到可用 WordNet。请先运行: "
            f"python {ROOT / '_install_wordnet.py'}"
        ) from exc

    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = embedding_model.encode(
        docs,
        batch_size=args.embedding_batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    np.save(args.output_dir / "embeddings.npy", embeddings)

    safe_print("4. HDBSCAN 参数扫描...")
    comparison_df, best_model, best_result = run_parameter_grid(
        docs, embeddings, embedding_model, args.output_dir
    )
    comparison_df.to_csv(
        args.output_dir / "hdbscan_param_comparison.csv", index=False, encoding="utf-8-sig"
    )
    best_run = best_result["best_run"]
    best_topics = best_result["topics"]
    best_probs = best_result["probs"]
    safe_print(
        f"   最优: mcs={best_run['min_cluster_size']} {best_run['cluster_selection_method']} "
        f"topics={best_run['n_topics']} outlier={best_run['outlier_ratio']}"
    )

    safe_print("5. 导出全部有意义形容词代表词...")
    topics_df = topic_keywords_table(best_model)
    topics_df.to_csv(args.output_dir / "topics_all_keywords.csv", index=False, encoding="utf-8-sig")
    long_df = topic_keywords_long(best_model)
    long_df.to_csv(args.output_dir / "topics_all_keywords_long.csv", index=False, encoding="utf-8-sig")
    # 兼容旧文件名，便于对照
    topics_df.to_csv(args.output_dir / "topics_initial.csv", index=False, encoding="utf-8-sig")

    save_document_assignments(
        doc_df, best_topics, best_probs, args.output_dir / "document_topic_assignments.jsonl"
    )
    best_model.save(
        str(args.output_dir / "bertopic_model_best"),
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=EMBEDDING_MODEL_NAME,
    )

    summary = {
        "run_timestamp_utc": run_ts,
        "round_decisions": {
            "llm_merge": False,
            "filter_mode": "blacklist_only",
            "keyword_export": "all_positive_impression_adjectives",
            "scope": "step1_only",
        },
        "embedding_model": EMBEDDING_MODEL_NAME,
        "umap_params": UMAP_PARAMS,
        "hdbscan_grid": HDBSCAN_GRID,
        "vectorizer": {"analyzer": "impression_adjective_blacklist", "min_df": 3},
        "preparation_stats": prep_stats,
        "best_run": best_run,
        "data_dir": str(data_dir),
        "n_cities": len(list(data_dir.glob("*.jsonl"))),
        "blacklist_size": len(IMPRESSION_BLACKLIST),
        "outputs": {
            "topics_all_keywords_csv": "topics_all_keywords.csv",
            "topics_all_keywords_long_csv": "topics_all_keywords_long.csv",
            "assignments": "document_topic_assignments.jsonl",
            "param_comparison": "hdbscan_param_comparison.csv",
            "model": "bertopic_model_best/",
        },
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_output_readme(args.output_dir, summary, topics_df)
    safe_print(f"\n完成。输出目录: {args.output_dir}")
    safe_print("请先看: output/README_OUTPUT.md 与 topics_all_keywords.csv")


if __name__ == "__main__":
    main()
