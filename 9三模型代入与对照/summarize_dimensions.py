# -*- coding: utf-8 -*-
"""Build per-dimension summary tables for the three-model substitution run."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "comparison"

MODELS = {
    "oxford": {
        "label": "Oxford Economics GCI 2025",
        "dims": [
            (1, "Economics", "经济", 0.30, "economics_rank"),
            (2, "Human Capital", "人力资本", 0.25, "human_capital_rank"),
            (3, "Quality of Life", "生活质量", 0.25, "quality_of_life_rank"),
            (4, "Environment", "环境", 0.10, "environment_rank"),
            (5, "Governance", "治理", 0.10, "governance_rank"),
        ],
    },
    "kearney": {
        "label": "Kearney GCI 2025",
        "dims": [
            (1, "Business Activity", "商业活动", 0.30, None),
            (2, "Human Capital", "人力资本", 0.30, None),
            (3, "Information Exchange", "信息交流", 0.15, None),
            (4, "Cultural Experience", "文化体验", 0.15, None),
            (5, "Political Engagement", "政治事务", 0.10, None),
        ],
    },
    "gcim": {
        "label": "GCIM Mid 2025",
        "dims": [
            (1, "Economics", "经济", 0.30, None),
            (2, "Political", "政治", 0.30, None),
            (3, "Cultural + Technological", "文化与科技", 0.25, None),
            (4, "Demographic", "人口", 0.15, None),
        ],
    },
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(ROOT / "output" / "comparison" / "comparison_metrics_all.csv")
    summary_rows = []
    long_rows = []

    for mid, spec in MODELS.items():
        scores = pd.read_csv(ROOT / "output" / mid / "city_scores.csv")
        mmap = pd.read_csv(ROOT / "output" / mid / "topic_dimension_mapping_long.csv")
        official = None
        if mid == "oxford":
            official = pd.read_csv(ROOT / "output" / mid / "city_vs_official.csv").set_index("city_name")
        for did, en, zh, w, offcol in spec["dims"]:
            s = scores[f"S_{did}"]
            r = scores[f"pred_rank_S_{did}"]
            tsub = mmap[mmap["dimension_id"] == did]
            n_topics = int((tsub["M_kd"] > 0).sum())
            top_topics = tsub.sort_values("M_kd", ascending=False).head(3)
            top_topic_str = "; ".join(
                f"{row.topic_label} ({row.M_kd:.2f})" for row in top_topics.itertuples()
            )
            rho = pval = None
            if mid == "oxford":
                key = f"dim{did}_{en} S-rank vs official dim rank"
                hit = metrics[metrics["comparison"] == key]
                if len(hit):
                    rho = hit.iloc[0]["spearman"]
                    pval = hit.iloc[0]["spearman_p"]
            ranked = scores.assign(_r=r).sort_values("_r")
            top5 = ranked.head(5)
            bot5 = ranked.tail(5).iloc[::-1]
            summary_rows.append(
                {
                    "model": mid,
                    "model_label": spec["label"],
                    "dimension_id": did,
                    "dimension_en": en,
                    "dimension_zh": zh,
                    "weight": w,
                    "mean_S": round(float(s.mean()), 4),
                    "mean_S_pct": round(float(s.mean()) * 100, 2),
                    "n_topics_mapped": n_topics,
                    "top_contributing_topics": top_topic_str,
                    "spearman_vs_official_dim": rho,
                    "spearman_p": pval,
                    "top5_by_S": "; ".join(top5["city_name"].tolist()),
                    "bottom5_by_S": "; ".join(bot5["city_name"].tolist()),
                }
            )
            off_in50 = None
            if official is not None and offcol:
                off_in50 = official[offcol].rank(method="min")
            for _, row in ranked.iterrows():
                rec = {
                    "model": mid,
                    "dimension_id": did,
                    "dimension_en": en,
                    "dimension_zh": zh,
                    "weight": w,
                    "city_name": row["city_name"],
                    "S_cd": row[f"S_{did}"],
                    "pred_rank_S": int(row[f"pred_rank_S_{did}"]),
                    "AdjustedScore_cd": row[f"AdjustedScore_{did}"],
                    "pred_rank_adj": int(row[f"pred_rank_adj_{did}"]),
                }
                if official is not None and offcol:
                    rec["official_dim_rank_global"] = int(official.loc[row["city_name"], offcol])
                    rec["official_dim_rank_in50"] = int(off_in50.loc[row["city_name"]])
                long_rows.append(rec)

    pd.DataFrame(summary_rows).to_csv(OUT / "dimension_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(long_rows).to_csv(OUT / "dimension_city_scores_long.csv", index=False, encoding="utf-8-sig")

    ox = pd.read_csv(ROOT / "output" / "oxford" / "city_vs_official.csv")
    ox_out = ox[["city_name"]].copy()
    for did, en, zh, w, offcol in MODELS["oxford"]["dims"]:
        ox_out[f"{en}_S"] = ox[f"S_{did}"]
        ox_out[f"{en}_pred_rank"] = ox[f"S_{did}"].rank(ascending=False, method="min").astype(int)
        ox_out[f"{en}_official_global"] = ox[offcol]
        ox_out[f"{en}_official_in50"] = ox[offcol].rank(method="min").astype(int)
    ox_out.to_csv(OUT / "oxford_dimension_vs_official.csv", index=False, encoding="utf-8-sig")

    print(pd.DataFrame(summary_rows)[
        ["model", "dimension_zh", "weight", "mean_S_pct", "spearman_vs_official_dim", "top5_by_S"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
