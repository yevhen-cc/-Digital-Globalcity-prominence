"""
Step 04: Topic → world-model dimension mapping (same logic as legacy folder 6).

Formulas:
  sim_{k,d} = cos(Emb(E_k), Emb(D_d))
  sim'_{k,d} = sim if sim >= tau else 0
  M_{k,d} = sim'_{k,d} / sum_d sim'_{k,d}
  DimensionScore_{c,d} = sum_k TopicScore_{c,k} * M_{k,d}   (= S_{c,d})

Inputs (down_v2 by default):
  - topics_merged.csv
  - document_topic_assignments_merged.jsonl
  - city_topic_scores.csv
  - configs/dimensions.json  (provisional 10 dims)

Outputs under pipeline/<run>/04_topic_dimension_mapping/
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_CFG = CONFIGS_DIR / "downstream.yaml"
OUTPUT_ROOT = PIPE / "output" / "pipeline"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_KW = 10
EVIDENCE_PER_TOPIC = 3
SNIPPET_LEN = 250


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    if path.as_posix().startswith("configs/"):
        return CONFIGS_DIR / path.name
    return PIPE / path


def load_dimensions(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def expanded_keywords_map(
    topics_merged: Path,
    topics_initial: Path | None,
    lineage_path: Path | None,
    matching_json: Path | None,
) -> dict[int, str]:
    """Prefer 03 matching keywords; else expand via lineage like legacy 345."""
    if matching_json and matching_json.exists():
        data = json.loads(matching_json.read_text(encoding="utf-8"))
        return {
            int(t["topic_id"]): ", ".join(t.get("keywords") or [])
            for t in data
        }

    merged = pd.read_csv(topics_merged)
    merged.columns = [c.strip() for c in merged.columns]
    initial_kw: dict[int, list[str]] = {}
    if topics_initial and topics_initial.exists():
        init = pd.read_csv(topics_initial)
        init.columns = [c.strip() for c in init.columns]
        kw_cols = [c for c in init.columns if re.match(r"^kw_\d+$", c)]
        for _, row in init.iterrows():
            tid = int(row["topic_id"])
            if tid == -1:
                continue
            initial_kw[tid] = [
                str(row[c]).strip().lower()
                for c in kw_cols
                if c in row and pd.notna(row[c]) and str(row[c]).strip()
            ]
    lineage: dict[str, list[int]] = {}
    if lineage_path and lineage_path.exists():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))

    out: dict[int, str] = {}
    kw_cols_m = [c for c in merged.columns if re.match(r"^kw_\d+$", c)]
    for _, row in merged.iterrows():
        tid = int(row["topic_id"])
        kws = [
            str(row[c]).strip().lower()
            for c in kw_cols_m
            if c in row and pd.notna(row[c]) and str(row[c]).strip()
        ]
        for src in lineage.get(str(tid), []):
            kws.extend(initial_kw.get(int(src), []))
        seen: set[str] = set()
        deduped = []
        for k in kws:
            if k and k not in seen:
                seen.add(k)
                deduped.append(k)
        out[tid] = ", ".join(deduped)
    return out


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
    label = str(topic_row.get("label") or topic_row.get("name") or "")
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
        "original_name": str(topic_row.get("name") or ""),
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
    ap = argparse.ArgumentParser(description="Topic → dimension mapping (legacy step 6 logic)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--topics-merged", type=Path, default=None)
    ap.add_argument("--assignments", type=Path, default=None)
    ap.add_argument("--city-topic-scores", type=Path, default=None)
    ap.add_argument("--topics-initial", type=Path, default=None)
    ap.add_argument("--lineage", type=Path, default=None)
    ap.add_argument("--matching-json", type=Path, default=None)
    ap.add_argument("--dimensions", type=Path, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--top-n-dims", type=int, default=None)
    ap.add_argument("--embedding-model", type=str, default=None)
    excl = ap.add_mutually_exclusive_group()
    excl.add_argument(
        "--include-exclusion",
        dest="include_exclusion",
        action="store_true",
        help="Include Exclusion criteria in D_d embedding text (default: omit)",
    )
    excl.add_argument(
        "--no-exclusion",
        dest="include_exclusion",
        action="store_false",
        help="Omit Exclusion from D_d (default)",
    )
    ap.set_defaults(include_exclusion=None)
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_cfg(args.config)
    mcfg = cfg.get("mapping") or {}
    run_dir = OUTPUT_ROOT / "runs" / args.run_id

    topics_merged = args.topics_merged or (run_dir / "02_merged" / "topics_merged.csv")
    assignments = args.assignments or (run_dir / "02_merged" / "document_topic_assignments_merged.jsonl")
    city_scores = args.city_topic_scores or (run_dir / "03_city_topic_scores" / "city_topic_scores.csv")
    topics_initial = args.topics_initial or (run_dir / "01_topics_initial" / "topics_initial.csv")
    lineage = args.lineage or (run_dir / "02_merged" / "topic_lineage.json")
    matching_json = args.matching_json or (run_dir / "03_city_topic_scores" / "topics_used_for_matching.json")
    dimensions_path = args.dimensions or resolve(mcfg.get("dimensions", "configs/dimensions.json"))
    tau = float(args.tau if args.tau is not None else mcfg.get("tau", 0.30))
    top_n = args.top_n_dims if args.top_n_dims is not None else mcfg.get("top_n_dims")
    top_n = int(top_n) if top_n is not None else None
    emb_model = args.embedding_model or str(mcfg.get("embedding_model", EMBEDDING_MODEL))
    if args.include_exclusion is None:
        include_exclusion = bool(mcfg.get("include_exclusion", False))
    else:
        include_exclusion = bool(args.include_exclusion)

    out_dir = run_dir / "04_topic_dimension_mapping"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Load topics + dimensions...")
    topics_df = pd.read_csv(topics_merged)
    topics_df.columns = [c.strip() for c in topics_df.columns]
    kw_map = expanded_keywords_map(topics_merged, topics_initial, lineage, matching_json)
    dimensions = load_dimensions(dimensions_path)
    dim_ids = [d["dimension_id"] for d in dimensions]

    evidence_map = collect_topic_evidence(assignments)
    topic_explanations = []
    topic_texts = []
    for _, row in topics_df.iterrows():
        tid = int(row["topic_id"])
        exp = build_topic_explanation(row, kw_map.get(tid, ""), evidence_map.get(tid, []))
        topic_explanations.append(exp)
        topic_texts.append(exp["explanation_text"])
    dim_texts = [build_dimension_text(d, include_exclusion=include_exclusion) for d in dimensions]

    with (out_dir / "topic_explanations.jsonl").open("w", encoding="utf-8") as f:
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
    (out_dir / "dimension_definitions.json").write_text(
        json.dumps(dim_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # also export expanded keywords like legacy 345
    pd.DataFrame(
        [{"topic_id": tid, "keywords": kw} for tid, kw in sorted(kw_map.items())]
    ).to_csv(out_dir / "topic_keywords_expanded.csv", index=False, encoding="utf-8-sig")

    print(f"   topics={len(topic_texts)} dims={len(dim_texts)} tau={tau}")

    print("2. Embeddings + cosine similarity...")
    model = SentenceTransformer(emb_model)
    topic_emb = model.encode(topic_texts, normalize_embeddings=True, show_progress_bar=True)
    dim_emb = model.encode(dim_texts, normalize_embeddings=True, show_progress_bar=True)
    sim = cosine_similarity(topic_emb, dim_emb)

    topic_ids = [int(t["topic_id"]) for t in topic_explanations]
    sim_df = pd.DataFrame(sim, index=topic_ids, columns=dim_ids)
    sim_df.index.name = "topic_id"
    sim_df.to_csv(out_dir / "similarity_matrix.csv", encoding="utf-8-sig")

    print("3. Tau sensitivity...")
    tau_grid = list(mcfg.get("tau_grid") or [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45])
    sens_df = run_tau_sensitivity(sim, tau_grid)
    sens_df.to_csv(out_dir / "tau_sensitivity.csv", index=False, encoding="utf-8-sig")

    print(f"4. Threshold τ={tau} → M_{{k,d}}...")
    sim_filtered = apply_threshold(sim, tau)
    m_matrix = normalize_rows(sim_filtered, top_n=top_n)
    for i in range(m_matrix.shape[0]):
        if m_matrix[i].sum() == 0:
            j = int(np.argmax(sim[i]))
            m_matrix[i, j] = 1.0

    filt_df = pd.DataFrame(sim_filtered, index=topic_ids, columns=dim_ids)
    filt_df.index.name = "topic_id"
    filt_df.to_csv(out_dir / "similarity_filtered.csv", encoding="utf-8-sig")

    m_df = pd.DataFrame(m_matrix, index=topic_ids, columns=[f"M_{d}" for d in dim_ids])
    m_df.index.name = "topic_id"
    m_df.reset_index().to_csv(out_dir / "topic_dimension_mapping_M.csv", index=False, encoding="utf-8-sig")

    dim_name = {d["dimension_id"]: d["name"] for d in dimensions}
    topic_label = {t["topic_id"]: t["label"] for t in topic_explanations}
    map_long = []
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
    pd.DataFrame(map_long).to_csv(out_dir / "topic_dimension_mapping_long.csv", index=False, encoding="utf-8-sig")

    print("5. City DimensionScore (= S_cd)...")
    city_dim_df = compute_city_dimension_scores(city_scores, m_df.reset_index(), topic_ids, dim_ids)
    city_dim_df.to_csv(out_dir / "city_dimension_scores.csv", index=False, encoding="utf-8-sig")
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
    pd.DataFrame(long_rows).to_csv(out_dir / "city_dimension_scores_long.csv", index=False, encoding="utf-8-sig")
    matrix = city_dim_df.set_index("city_id")[[f"DimensionScore_{d}" for d in dim_ids]].copy()
    matrix.columns = [f"D{d}_{dim_name[d][:25]}" for d in dim_ids]
    matrix.to_csv(out_dir / "city_dimension_score_matrix.csv", encoding="utf-8-sig")

    report = {
        "run_id": args.run_id,
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        "logic_source": "legacy/topic_dimension_mapping/run_topic_dimension_mapping.py",
        "embedding_model": emb_model,
        "tau": tau,
        "top_n_dims": top_n,
        "include_exclusion": include_exclusion,
        "n_topics": len(topic_ids),
        "n_dimensions": len(dim_ids),
        "n_cities": len(city_dim_df),
        "mapping_formula": "M_{k,d} = sim'_{k,d} / sum_d sim'_{k,d}, sim'=0 if sim<τ",
        "city_dimension_formula": "DimensionScore_{c,d} = sum_k TopicScore_{c,k} * M_{k,d}",
        "tau_sensitivity": sens_df.to_dict(orient="records"),
        "inputs": {
            "topics_merged": str(topics_merged),
            "assignments": str(assignments),
            "city_topic_scores": str(city_scores),
            "dimensions": str(dimensions_path),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    latest = OUTPUT_ROOT / "latest" / "04_topic_dimension_mapping"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out_dir, latest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nDone. {out_dir}")


if __name__ == "__main__":
    main()
