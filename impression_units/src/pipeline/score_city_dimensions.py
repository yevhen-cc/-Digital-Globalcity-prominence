"""
Step 05: City world-model dimension scores + visibility adjustment
(same logic as legacy folder 78).

Formulas:
  S_{c,d} = sum_k TopicScore_{c,k} * M_{k,d}
  Visibility'_c = Visibility_c / max_c Visibility_c
  AdjustedScore_{c,d} = S_{c,d} * Visibility'_c

Default Visibility: rank_weighted_text = sum_p w_{c,p} * text_length_p
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PIPE = Path(__file__).resolve().parents[2]
ROOT = PIPE.parent
DEFAULT_CFG = PIPE / "configs" / "downstream.yaml"
OUTPUT_ROOT = PIPE / "output" / "pipeline"

VISIBILITY_METHODS = {
    "rank_weighted_text": "sum_p w_{c,p} * text_length_p",
    "total_text_length": "sum_p text_length_p",
    "rank_weighted_pages": "sum_p w_{c,p}",
    "mean_relevance": "mean_p relevance_score_p",
    "composite": "rank_weighted_text * mean_relevance",
    "from_assignments": "derive from merged assignments text lengths (fallback)",
}


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (PIPE / path)


def rank_weight(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def load_city_page_stats(data_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for jsonl_path in sorted(data_dir.glob("*.jsonl")):
        total_len = 0
        total_rel = 0.0
        sum_w = 0.0
        sum_w_len = 0.0
        n = 0
        city_name = jsonl_path.stem
        for line in jsonl_path.open("r", encoding="utf-8"):
            row = json.loads(line)
            tl = int(row.get("text_length", len(row.get("text", ""))))
            rel = float(row.get("relevance_score", 0) or 0)
            rank = int(row.get("rank", 1))
            w = rank_weight(rank)
            total_len += tl
            total_rel += rel
            sum_w += w
            sum_w_len += w * tl
            n += 1
            city_name = row.get("city_name", city_name) or city_name
        rows.append(
            {
                "city_id": jsonl_path.stem,
                "city_name": city_name,
                "page_count": n,
                "total_text_length": total_len,
                "mean_relevance": total_rel / n if n else 0.0,
                "sum_rank_weight": sum_w,
                "rank_weighted_text_length": sum_w_len,
            }
        )
    return pd.DataFrame(rows)


def load_city_page_stats_from_assignments(assignments_path: Path) -> pd.DataFrame:
    """Fallback when 1last_data is unavailable: use merged assignment texts."""
    pages: dict[str, dict[str, Any]] = {}
    with assignments_path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pid = row.get("page_id")
            if not pid or pid in pages:
                continue
            pages[pid] = row

    by_city: dict[str, dict[str, Any]] = {}
    for row in pages.values():
        cid = str(row.get("city_id") or "")
        if not cid:
            continue
        if cid not in by_city:
            by_city[cid] = {
                "city_id": cid,
                "city_name": row.get("city_name") or cid,
                "page_count": 0,
                "total_text_length": 0,
                "mean_relevance": 0.0,
                "sum_rank_weight": 0.0,
                "rank_weighted_text_length": 0.0,
                "_rel_sum": 0.0,
            }
        text = row.get("text") or ""
        tl = len(text)
        rel = float(row.get("relevance_score", 0) or 0)
        rank = int(row.get("rank") or 1)
        w = rank_weight(rank)
        c = by_city[cid]
        c["page_count"] += 1
        c["total_text_length"] += tl
        c["sum_rank_weight"] += w
        c["rank_weighted_text_length"] += w * tl
        c["_rel_sum"] += rel
    rows = []
    for c in by_city.values():
        n = c["page_count"] or 1
        c["mean_relevance"] = c.pop("_rel_sum") / n
        rows.append(c)
    return pd.DataFrame(rows)


def compute_visibility(df: pd.DataFrame, method: str) -> pd.Series:
    if method in {"rank_weighted_text", "from_assignments"}:
        return df["rank_weighted_text_length"].astype(float)
    if method == "total_text_length":
        return df["total_text_length"].astype(float)
    if method == "rank_weighted_pages":
        return df["sum_rank_weight"].astype(float)
    if method == "mean_relevance":
        return df["mean_relevance"].astype(float)
    if method == "composite":
        return df["rank_weighted_text_length"].astype(float) * df["mean_relevance"].astype(float)
    raise ValueError(f"unknown visibility method: {method}")


def compute_S_cd(
    city_topic_scores: pd.DataFrame,
    mapping_m: pd.DataFrame,
    topic_ids: list[int],
    dim_ids: list[int],
) -> pd.DataFrame:
    m = mapping_m.set_index("topic_id")
    rows = []
    for _, city in city_topic_scores.iterrows():
        row: dict[str, Any] = {
            "city_id": city["city_id"],
            "city_name": city["city_name"],
        }
        for d in dim_ids:
            s = 0.0
            for k in topic_ids:
                tcol = f"TopicScore_{k}"
                mcol = f"M_{d}"
                if tcol in city and k in m.index and mcol in m.columns:
                    s += float(city[tcol]) * float(m.loc[k, mcol])
            row[f"S_{d}"] = round(s, 6)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="City dimension scores + visibility (legacy step 78)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--city-topic-scores", type=Path, default=None)
    ap.add_argument("--mapping-m", type=Path, default=None)
    ap.add_argument("--dimensions", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--assignments", type=Path, default=None)
    ap.add_argument("--visibility-method", type=str, default=None)
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_cfg(args.config)
    dcfg = cfg.get("dimensions_scoring") or {}
    run_dir = OUTPUT_ROOT / "runs" / args.run_id

    city_scores = args.city_topic_scores or (run_dir / "03_city_topic_scores" / "city_topic_scores.csv")
    mapping_m_path = args.mapping_m or (run_dir / "04_topic_dimension_mapping" / "topic_dimension_mapping_M.csv")
    dimensions_path = args.dimensions or resolve(
        (cfg.get("mapping") or {}).get("dimensions", "configs/dimensions.json")
    )
    data_dir = args.data_dir or resolve(
        dcfg.get("data_dir", str(ROOT / "1bert_topic_meaningful_adj" / "data" / "1last_data"))
    )
    # if relative path under PIPE failed / missing, try ROOT relative
    if not data_dir.exists():
        alt = ROOT / "1bert_topic_meaningful_adj" / "data" / "1last_data"
        if alt.exists():
            data_dir = alt
    assignments = args.assignments or (run_dir / "02_merged" / "document_topic_assignments_merged.jsonl")
    vis_method = args.visibility_method or str(dcfg.get("visibility_method", "rank_weighted_text"))

    out_dir = run_dir / "05_city_dimension_scores"
    out_dir.mkdir(parents=True, exist_ok=True)

    dimensions = json.loads(dimensions_path.read_text(encoding="utf-8"))
    dim_ids = [d["dimension_id"] for d in dimensions]
    dim_names = {d["dimension_id"]: d["name"] for d in dimensions}

    print("1. Load TopicScore + M...")
    city_topics = pd.read_csv(city_scores)
    city_topics.columns = [c.strip() for c in city_topics.columns]
    mapping_m = pd.read_csv(mapping_m_path)
    mapping_m.columns = [c.strip() for c in mapping_m.columns]
    topic_ids = sorted(mapping_m["topic_id"].astype(int).tolist())

    print("2. Compute S_{c,d}...")
    s_df = compute_S_cd(city_topics, mapping_m, topic_ids, dim_ids)
    s_df.to_csv(out_dir / "city_semantic_scores_S.csv", index=False, encoding="utf-8-sig")

    print(f"3. Visibility_c method={vis_method}...")
    source = "1last_data"
    if data_dir.exists() and any(data_dir.glob("*.jsonl")):
        page_stats = load_city_page_stats(data_dir)
    else:
        print(f"   warn: data_dir missing ({data_dir}); fallback to assignments")
        page_stats = load_city_page_stats_from_assignments(assignments)
        source = "assignments"
        if vis_method == "rank_weighted_text":
            vis_method = "from_assignments"

    page_stats["visibility_raw"] = compute_visibility(page_stats, vis_method)
    vmax = float(page_stats["visibility_raw"].max())
    page_stats["visibility_normalized"] = page_stats["visibility_raw"] / vmax if vmax > 0 else 0.0
    page_stats.to_csv(out_dir / "city_visibility.csv", index=False, encoding="utf-8-sig")

    print("4. AdjustedScore_{c,d} = S * Visibility'...")
    merged = s_df.merge(
        page_stats[["city_id", "visibility_raw", "visibility_normalized"]],
        on="city_id",
        how="left",
    )
    for d in dim_ids:
        merged[f"AdjustedScore_{d}"] = (merged[f"S_{d}"] * merged["visibility_normalized"]).round(6)

    out_cols = ["city_id", "city_name", "visibility_raw", "visibility_normalized"]
    out_cols += [f"S_{d}" for d in dim_ids]
    out_cols += [f"AdjustedScore_{d}" for d in dim_ids]
    merged[out_cols].to_csv(out_dir / "city_dimension_scores_final.csv", index=False, encoding="utf-8-sig")

    long_rows = []
    for _, row in merged.iterrows():
        for d in dim_ids:
            long_rows.append(
                {
                    "city_id": row["city_id"],
                    "city_name": row["city_name"],
                    "dimension_id": d,
                    "dimension_name": dim_names[d],
                    "visibility_normalized": row["visibility_normalized"],
                    "S_cd": row[f"S_{d}"],
                    "AdjustedScore_cd": row[f"AdjustedScore_{d}"],
                }
            )
    pd.DataFrame(long_rows).to_csv(out_dir / "city_dimension_scores_long.csv", index=False, encoding="utf-8-sig")

    s_matrix = merged.set_index("city_id")[[f"S_{d}" for d in dim_ids]].copy()
    s_matrix.columns = [f"D{d}" for d in dim_ids]
    s_matrix.to_csv(out_dir / "city_semantic_score_matrix.csv", encoding="utf-8-sig")

    adj_matrix = merged.set_index("city_id")[[f"AdjustedScore_{d}" for d in dim_ids]].copy()
    adj_matrix.columns = [f"D{d}" for d in dim_ids]
    adj_matrix.to_csv(out_dir / "city_adjusted_score_matrix.csv", encoding="utf-8-sig")

    # Compare with step-04 DimensionScore if present
    step4_path = run_dir / "04_topic_dimension_mapping" / "city_dimension_scores.csv"
    comparison_note = None
    if step4_path.exists():
        step4 = pd.read_csv(step4_path)
        step4.columns = [c.strip() for c in step4.columns]
        max_diff = 0.0
        for d in dim_ids:
            old_col = f"DimensionScore_{d}"
            new_col = f"S_{d}"
            if old_col in step4.columns and new_col in merged.columns:
                cmp_df = merged.merge(step4[["city_id", old_col]], on="city_id")
                diff = (cmp_df[new_col] - cmp_df[old_col]).abs().max()
                max_diff = max(max_diff, float(diff))
        comparison_note = f"vs 04 DimensionScore max abs diff: {max_diff:.8f}"

    report = {
        "run_id": args.run_id,
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        "logic_source": "legacy/78计算城市世界模型维度分值/run_city_dimension_scores.py",
        "semantic_formula": "S_{c,d} = sum_k TopicScore_{c,k} * M_{k,d}",
        "adjusted_formula": "AdjustedScore_{c,d} = S_{c,d} * Visibility'_c",
        "visibility_normalization": "Visibility'_c = Visibility_c / max_c(Visibility_c)",
        "visibility_method": vis_method,
        "visibility_method_description": VISIBILITY_METHODS.get(vis_method, vis_method),
        "visibility_source": source,
        "n_cities": len(merged),
        "n_dimensions": len(dim_ids),
        "visibility_raw_range": [
            float(page_stats["visibility_raw"].min()),
            float(page_stats["visibility_raw"].max()),
        ],
        "step4_comparison": comparison_note,
        "inputs": {
            "city_topic_scores": str(city_scores),
            "mapping_m": str(mapping_m_path),
            "dimensions": str(dimensions_path),
            "data_dir": str(data_dir),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    latest = OUTPUT_ROOT / "latest" / "05_city_dimension_scores"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out_dir, latest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if comparison_note:
        print(comparison_note)
    print(f"\nDone. {out_dir}")


if __name__ == "__main__":
    main()
