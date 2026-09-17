"""
第七至八阶段：计算城市世界模型维度分值
按 要求 文档：
  S_{c,d} = sum_k TopicScore_{c,k} * M_{k,d}
  AdjustedScore_{c,d} = S_{c,d} * Visibility'_c
其中 Visibility'_c = Visibility_c / max_c(Visibility_c)
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VISIBILITY_METHODS = {
    "rank_weighted_text": "sum_p w_{c,p} * text_length_p（排名加权网页覆盖量）",
    "total_text_length": "sum_p text_length_p（网页正文总字符量）",
    "rank_weighted_pages": "sum_p w_{c,p}（排名权重总和，各城相同）",
    "mean_relevance": "mean_p relevance_score_p（平均城市相关性）",
    "composite": "rank_weighted_text * mean_relevance（覆盖量×相关性）",
}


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
        rows.append(
            {
                "city_id": jsonl_path.stem,
                "city_name": row.get("city_name", jsonl_path.stem) if n else jsonl_path.stem,
                "page_count": n,
                "total_text_length": total_len,
                "mean_relevance": total_rel / n if n else 0.0,
                "sum_rank_weight": sum_w,
                "rank_weighted_text_length": sum_w_len,
            }
        )
    return pd.DataFrame(rows)


def compute_visibility(df: pd.DataFrame, method: str) -> pd.Series:
    if method == "rank_weighted_text":
        return df["rank_weighted_text_length"].astype(float)
    if method == "total_text_length":
        return df["total_text_length"].astype(float)
    if method == "rank_weighted_pages":
        return df["sum_rank_weight"].astype(float)
    if method == "mean_relevance":
        return df["mean_relevance"].astype(float)
    if method == "composite":
        return df["rank_weighted_text_length"].astype(float) * df["mean_relevance"].astype(float)
    raise ValueError(f"未知 visibility 方法: {method}")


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
    parser = argparse.ArgumentParser(description="计算城市世界模型维度分值（含可见度调整）")
    base = Path(__file__).resolve().parent
    parser.add_argument(
        "--city-topic-scores",
        type=Path,
        default=base.parent / "345网页、主题和城市之间的关系" / "output" / "city_topic_scores.csv",
    )
    parser.add_argument(
        "--mapping-m",
        type=Path,
        default=base.parent / "6主题到世界模型维度的映射" / "output" / "topic_dimension_mapping_M.csv",
    )
    parser.add_argument(
        "--dimensions",
        type=Path,
        default=base.parent / "6主题到世界模型维度的映射" / "world_model_dimensions.json",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=base.parent / "website" / "data" / "1last_data",
    )
    parser.add_argument("--output-dir", type=Path, default=base / "output")
    parser.add_argument(
        "--visibility-method",
        choices=list(VISIBILITY_METHODS.keys()),
        default="rank_weighted_text",
        help="城市在线关注度 Visibility_c 的构造方式",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.dimensions.open("r", encoding="utf-8") as f:
        dimensions = json.load(f)
    dim_ids = [d["dimension_id"] for d in dimensions]
    dim_names = {d["dimension_id"]: d["name"] for d in dimensions}

    print("1. 加载 TopicScore 与映射矩阵 M...")
    city_topics = pd.read_csv(args.city_topic_scores)
    city_topics.columns = [c.strip() for c in city_topics.columns]
    mapping_m = pd.read_csv(args.mapping_m)
    mapping_m.columns = [c.strip() for c in mapping_m.columns]
    topic_ids = sorted(mapping_m["topic_id"].astype(int).tolist())

    print("2. 计算内部语义构成分值 S_{c,d} = sum_k TopicScore_{c,k} * M_{k,d}...")
    s_df = compute_S_cd(city_topics, mapping_m, topic_ids, dim_ids)
    s_df.to_csv(args.output_dir / "city_semantic_scores_S.csv", index=False, encoding="utf-8-sig")

    print(f"3. 计算城市在线关注度 Visibility_c（方法: {args.visibility_method}）...")
    page_stats = load_city_page_stats(args.data_dir)
    page_stats["visibility_raw"] = compute_visibility(page_stats, args.visibility_method)
    vmax = page_stats["visibility_raw"].max()
    page_stats["visibility_normalized"] = page_stats["visibility_raw"] / vmax if vmax > 0 else 0.0
    page_stats.to_csv(args.output_dir / "city_visibility.csv", index=False, encoding="utf-8-sig")

    print("4. 计算可见性调整分值 AdjustedScore_{c,d} = S_{c,d} * Visibility'_c...")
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
    merged[out_cols].to_csv(args.output_dir / "city_dimension_scores_final.csv", index=False, encoding="utf-8-sig")

    # 长表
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
    pd.DataFrame(long_rows).to_csv(
        args.output_dir / "city_dimension_scores_long.csv", index=False, encoding="utf-8-sig"
    )

    # 矩阵：S 与 Adjusted
    s_matrix = merged.set_index("city_id")[[f"S_{d}" for d in dim_ids]].copy()
    s_matrix.columns = [f"D{d}" for d in dim_ids]
    s_matrix.to_csv(args.output_dir / "city_semantic_score_matrix.csv", encoding="utf-8-sig")

    adj_matrix = merged.set_index("city_id")[[f"AdjustedScore_{d}" for d in dim_ids]].copy()
    adj_matrix.columns = [f"D{d}" for d in dim_ids]
    adj_matrix.to_csv(args.output_dir / "city_adjusted_score_matrix.csv", encoding="utf-8-sig")

    # 与第六阶段结果对比（若存在）
    step6_path = base.parent / "6主题到世界模型维度的映射" / "output" / "city_dimension_scores.csv"
    comparison_note = None
    if step6_path.exists():
        step6 = pd.read_csv(step6_path)
        step6.columns = [c.strip() for c in step6.columns]
        max_diff = 0.0
        for d in dim_ids:
            old_col = f"DimensionScore_{d}"
            new_col = f"S_{d}"
            if old_col in step6.columns and new_col in merged.columns:
                cmp_df = merged.merge(step6[["city_id", old_col]], on="city_id")
                diff = (cmp_df[new_col] - cmp_df[old_col]).abs().max()
                max_diff = max(max_diff, float(diff))
        comparison_note = f"与第六阶段 DimensionScore 最大差异: {max_diff:.8f}"

    summary = {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        "semantic_formula": "S_{c,d} = sum_k TopicScore_{c,k} * M_{k,d}",
        "adjusted_formula": "AdjustedScore_{c,d} = S_{c,d} * Visibility'_c",
        "visibility_normalization": "Visibility'_c = Visibility_c / max_c(Visibility_c)",
        "visibility_method": args.visibility_method,
        "visibility_method_description": VISIBILITY_METHODS[args.visibility_method],
        "n_cities": len(merged),
        "n_dimensions": len(dim_ids),
        "visibility_raw_range": [
            float(page_stats["visibility_raw"].min()),
            float(page_stats["visibility_raw"].max()),
        ],
        "step6_comparison": comparison_note,
        "inputs": {
            "city_topic_scores": str(args.city_topic_scores),
            "mapping_m": str(args.mapping_m),
            "data_dir": str(args.data_dir),
        },
    }
    with (args.output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n完成。输出目录: {args.output_dir}")
    if comparison_note:
        print(f"  {comparison_note}")


if __name__ == "__main__":
    main()
