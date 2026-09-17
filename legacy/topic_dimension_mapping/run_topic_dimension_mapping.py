"""
Topic-to-dimension mapping.

Build E_k / D_d, cosine similarity, threshold, row-normalise to M_{k,d},
then DimensionScore_{c,d} = sum_k TopicScore_{c,k} * M_{k,d}.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_KW = 10
EVIDENCE_PER_TOPIC = 3
SNIPPET_LEN = 250


def load_dimensions(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_dimension_text(dim: dict[str, Any], *, include_exclusion: bool = False) -> str:
    """Assemble D_d for embedding. Exclusion is omitted by default (kept in JSON for docs)."""
    parts = [
        f"Dimension: {dim['name']}",
        f"Definition: {dim['definition']}",
        f"Inclusion criteria: {dim['inclusion']}",
    ]
    if include_exclusion:
        parts.append(f"Exclusion criteria: {dim['exclusion']}")
    parts.append(f"Representative keywords: {', '.join(dim['keywords'])}")
    return "\n".join(parts)


def extract_title(text: str) -> str:
    m = re.search(r"TITLE:(.*?)TEXT:", text, flags=re.DOTALL)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    return ""


def extract_snippet(text: str, max_len: int = SNIPPET_LEN) -> str:
    m = re.search(r"TEXT:(.*)", text, flags=re.DOTALL)
    body = m.group(1) if m else text
    body = re.sub(r"\s+", " ", body).strip()
    return body[:max_len]


def collect_topic_evidence(assignments_path: Path) -> dict[int, list[dict[str, str]]]:
    by_topic: dict[int, list[dict[str, Any]]] = {}
    with assignments_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            tid = row.get("topic_id_merged")
            if tid is None or int(tid) < 0:
                continue
            tid = int(tid)
            by_topic.setdefault(tid, []).append(row)

    evidence: dict[int, list[dict[str, str]]] = {}
    for tid, rows in by_topic.items():
        rows.sort(key=lambda r: float(r.get("topic_probability") or 0), reverse=True)
        picked = []
        for row in rows[:EVIDENCE_PER_TOPIC]:
            text = row.get("text", "")
            picked.append(
                {
                    "city_id": row.get("city_id", ""),
                    "rank": str(row.get("rank", "")),
                    "title": extract_title(text),
                    "snippet": extract_snippet(text),
                    "url": row.get("url", ""),
                }
            )
        evidence[tid] = picked
    return evidence


def build_topic_explanation(
    topic_row: pd.Series,
    expanded_kw: str,
    evidence: list[dict[str, str]],
) -> dict[str, Any]:
    top_kw = [
        str(topic_row[f"kw_{i}"]).strip()
        for i in range(1, MAX_KW + 1)
        if f"kw_{i}" in topic_row and pd.notna(topic_row[f"kw_{i}"]) and str(topic_row[f"kw_{i}"]).strip()
    ]
    label = str(topic_row.get("label", ""))
    description = (
        f"This topic represents city-related web discourse about '{label}'. "
        f"It is characterized by keywords such as {', '.join(top_kw[:10])}. "
        f"The topic aggregates content from multiple source pages about urban places, "
        f"travel, geography, and city-specific narratives."
    )
    evidence_text = " | ".join(
        f"{e.get('title') or e.get('snippet', '')[:80]}" for e in evidence if e.get("title") or e.get("snippet")
    )
    return {
        "topic_id": int(topic_row["topic_id"]),
        "label": label,
        "keywords": top_kw,
        "expanded_keywords": expanded_kw,
        "evidence": evidence,
        "description": description,
        "explanation_text": (
            f"Topic label: {label}\n"
            f"Top keywords: {', '.join(top_kw)}\n"
            f"Expanded keywords: {expanded_kw}\n"
            f"Representative evidence: {evidence_text}\n"
            f"Semantic description: {description}"
        ),
    }


def apply_threshold(sim: np.ndarray, tau: float) -> np.ndarray:
    filtered = sim.copy()
    filtered[filtered < tau] = 0.0
    return filtered


def normalize_rows(sim_filtered: np.ndarray, top_n: int | None = None) -> np.ndarray:
    m = np.zeros_like(sim_filtered)
    for i in range(sim_filtered.shape[0]):
        row = sim_filtered[i].copy()
        if top_n is not None and top_n > 0:
            if row.max() > 0:
                idx = np.argsort(row)[::-1][:top_n]
                mask = np.zeros_like(row, dtype=bool)
                mask[idx] = True
                row[~mask] = 0.0
        s = row.sum()
        if s > 0:
            m[i] = row / s
    return m


def run_tau_sensitivity(sim: np.ndarray, taus: list[float]) -> pd.DataFrame:
    rows = []
    for tau in taus:
        filt = apply_threshold(sim, tau)
        m = normalize_rows(filt)
        nonzero = (filt > 0).sum()
        row_sums = m.sum(axis=1)
        rows.append(
            {
                "tau": tau,
                "nonzero_pairs": int(nonzero),
                "avg_active_dims_per_topic": round(nonzero / sim.shape[0], 2),
                "topics_with_full_mapping": int((row_sums > 0.999).sum()),
                "mean_max_sim": round(float((filt.max(axis=1)).mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def compute_city_dimension_scores(
    city_topic_scores_path: Path,
    mapping_df: pd.DataFrame,
    topic_ids: list[int],
    dim_ids: list[int],
) -> pd.DataFrame:
    city_df = pd.read_csv(city_topic_scores_path)
    m = mapping_df.set_index("topic_id")
    rows = []
    for _, city in city_df.iterrows():
        row = {"city_id": city["city_id"], "city_name": city["city_name"]}
        for d in dim_ids:
            col = f"M_{d}"
            score = 0.0
            for k in topic_ids:
                topic_col = f"TopicScore_{k}"
                if topic_col in city and k in m.index and col in m.columns:
                    score += float(city[topic_col]) * float(m.loc[k, col])
            row[f"DimensionScore_{d}"] = round(score, 6)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Topic-to-dimension mapping")
    repo = Path(__file__).resolve().parents[2]
    down = repo / "impression_units" / "output" / "pipeline" / "runs" / "unit_ctx_enlocal_tr_down_relabel_v1"
    parser.add_argument("--topics-merged", type=Path, default=down / "02_merged" / "topics_merged.csv")
    parser.add_argument(
        "--topic-keywords",
        type=Path,
        default=down / "04_topic_dimension_mapping" / "topic_keywords_expanded.csv",
    )
    parser.add_argument("--assignments", type=Path, default=down / "02_merged" / "document_topic_assignments_merged.jsonl")
    parser.add_argument(
        "--city-topic-scores",
        type=Path,
        default=down / "03_city_topic_scores" / "city_topic_scores.csv",
    )
    parser.add_argument("--dimensions", type=Path, default=repo / "configs" / "dimensions.json")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output")
    parser.add_argument("--tau", type=float, default=0.30, help="Cosine similarity threshold tau")
    parser.add_argument("--top-n-dims", type=int, default=None, help="Keep only top-n dimensions per topic before normalising")
    parser.add_argument("--embedding-model", type=str, default=EMBEDDING_MODEL)
    excl = parser.add_mutually_exclusive_group()
    excl.add_argument(
        "--include-exclusion",
        dest="include_exclusion",
        action="store_true",
        help="Append Exclusion criteria to D_d (off by default)",
    )
    excl.add_argument(
        "--no-exclusion",
        dest="include_exclusion",
        action="store_false",
        help="Do not append Exclusion (default)",
    )
    parser.set_defaults(include_exclusion=False)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    include_exclusion = bool(args.include_exclusion)

    print("1. Load topics and dimension definitions...")
    topics_df = pd.read_csv(args.topics_merged)
    topics_df.columns = [c.strip() for c in topics_df.columns]
    kw_df = pd.read_csv(args.topic_keywords)
    kw_map = {int(r["topic_id"]): str(r["keywords"]) for _, r in kw_df.iterrows()}
    dimensions = load_dimensions(args.dimensions)
    dim_ids = [d["dimension_id"] for d in dimensions]

    evidence_map = collect_topic_evidence(args.assignments)

    topic_explanations = []
    topic_texts = []
    for _, row in topics_df.iterrows():
        tid = int(row["topic_id"])
        exp = build_topic_explanation(row, kw_map.get(tid, ""), evidence_map.get(tid, []))
        topic_explanations.append(exp)
        topic_texts.append(exp["explanation_text"])

    dim_texts = [build_dimension_text(d, include_exclusion=include_exclusion) for d in dimensions]

    with (args.output_dir / "topic_explanations.jsonl").open("w", encoding="utf-8") as f:
        for exp in topic_explanations:
            f.write(json.dumps(exp, ensure_ascii=False) + "\n")

    dim_records = [
        {
            "dimension_id": d["dimension_id"],
            **d,
            "definition_text": build_dimension_text(d, include_exclusion=include_exclusion),
        }
        for d in dimensions
    ]
    with (args.output_dir / "dimension_definitions.json").open("w", encoding="utf-8") as f:
        json.dump(dim_records, f, ensure_ascii=False, indent=2)

    print(f"   topics: {len(topic_texts)}, dimensions: {len(dim_texts)}")

    print("2. Encode texts and cosine similarity sim_{k,d}...")
    model = SentenceTransformer(args.embedding_model)
    topic_emb = model.encode(topic_texts, normalize_embeddings=True, show_progress_bar=True)
    dim_emb = model.encode(dim_texts, normalize_embeddings=True, show_progress_bar=True)
    sim = cosine_similarity(topic_emb, dim_emb)

    topic_ids = [int(t["topic_id"]) for t in topic_explanations]
    sim_df = pd.DataFrame(sim, index=topic_ids, columns=dim_ids)
    sim_df.index.name = "topic_id"
    sim_df.to_csv(args.output_dir / "similarity_matrix.csv", encoding="utf-8-sig")

    print("3. Tau sensitivity...")
    tau_grid = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    sens_df = run_tau_sensitivity(sim, tau_grid)
    sens_df.to_csv(args.output_dir / "tau_sensitivity.csv", index=False, encoding="utf-8-sig")

    print(f"4. Apply tau={args.tau} and row-normalise M_{{k,d}}...")
    sim_filtered = apply_threshold(sim, args.tau)
    m_matrix = normalize_rows(sim_filtered, top_n=args.top_n_dims)

    # All-zero rows after the threshold fall back to the max-similarity dimension
    for i in range(m_matrix.shape[0]):
        if m_matrix[i].sum() == 0:
            j = int(np.argmax(sim[i]))
            m_matrix[i, j] = 1.0

    filt_df = pd.DataFrame(sim_filtered, index=topic_ids, columns=dim_ids)
    filt_df.index.name = "topic_id"
    filt_df.to_csv(args.output_dir / "similarity_filtered.csv", encoding="utf-8-sig")

    m_df = pd.DataFrame(m_matrix, index=topic_ids, columns=[f"M_{d}" for d in dim_ids])
    m_df.index.name = "topic_id"
    m_df.reset_index().to_csv(args.output_dir / "topic_dimension_mapping_M.csv", index=False, encoding="utf-8-sig")

    # Long table: which dimensions each topic maps to
    map_long = []
    dim_name = {d["dimension_id"]: d["name"] for d in dimensions}
    topic_label = {t["topic_id"]: t["label"] for t in topic_explanations}
    for i, tid in enumerate(topic_ids):
        for j, did in enumerate(dim_ids):
            if m_matrix[i, j] > 0:
                map_long.append(
                    {
                        "topic_id": tid,
                        "topic_label": topic_label[tid],
                        "dimension_id": did,
                        "dimension_name": dim_name[did],
                        "sim": round(float(sim[i, j]), 4),
                        "sim_filtered": round(float(sim_filtered[i, j]), 4),
                        "M_kd": round(float(m_matrix[i, j]), 4),
                    }
                )
    pd.DataFrame(map_long).to_csv(args.output_dir / "topic_dimension_mapping_long.csv", index=False, encoding="utf-8-sig")

    print("5. City dimension scores...")
    city_dim_df = compute_city_dimension_scores(args.city_topic_scores, m_df.reset_index(), topic_ids, dim_ids)
    city_dim_df.to_csv(args.output_dir / "city_dimension_scores.csv", index=False, encoding="utf-8-sig")

    long_rows = []
    for _, row in city_dim_df.iterrows():
        for d in dim_ids:
            long_rows.append(
                {
                    "city_id": row["city_id"],
                    "city_name": row["city_name"],
                    "dimension_id": d,
                    "dimension_name": dim_name[d],
                    "DimensionScore": row[f"DimensionScore_{d}"],
                }
            )
    pd.DataFrame(long_rows).to_csv(args.output_dir / "city_dimension_scores_long.csv", index=False, encoding="utf-8-sig")

    matrix = city_dim_df.set_index("city_id")[[f"DimensionScore_{d}" for d in dim_ids]].copy()
    matrix.columns = [f"D{d}_{dim_name[d][:25]}" for d in dim_ids]
    matrix.to_csv(args.output_dir / "city_dimension_score_matrix.csv", encoding="utf-8-sig")

    summary = {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        "embedding_model": args.embedding_model,
        "tau": args.tau,
        "top_n_dims": args.top_n_dims,
        "include_exclusion": include_exclusion,
        "n_topics": len(topic_ids),
        "n_dimensions": len(dim_ids),
        "n_cities": len(city_dim_df),
        "mapping_formula": "M_{k,d} = sim'_{k,d} / sum_d sim'_{k,d}, sim'=0 if sim<τ",
        "city_dimension_formula": "DimensionScore_{c,d} = sum_k TopicScore_{c,k} * M_{k,d}",
        "tau_sensitivity": sens_df.to_dict(orient="records"),
        "inputs": {
            "topics_merged": str(args.topics_merged),
            "dimensions": str(args.dimensions),
            "city_topic_scores": str(args.city_topic_scores),
        },
    }
    with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
