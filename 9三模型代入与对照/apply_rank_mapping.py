# -*- coding: utf-8 -*-
"""给已有对照表补上：样本内官方名次、分数→原始名次刻度的映射。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
import sys

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from rank_mapping import official_rank_in_sample, quantile_map_score_to_ranks

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def add_mapping(df: pd.DataFrame, score_col: str, official_col: str, prefix: str = "") -> pd.DataFrame:
    out = df.copy()
    in50 = f"{prefix}official_rank_in50" if prefix else "official_rank_in50"
    mapped = f"{prefix}mapped_official_rank" if prefix else "mapped_official_rank"
    out[in50] = official_rank_in_sample(out[official_col])
    out[mapped] = quantile_map_score_to_ranks(out[score_col], out[official_col])
    return out


def main() -> None:
    oxford = pd.read_csv(OUT / "oxford" / "city_vs_official.csv")
    oxford = add_mapping(oxford, "overall_S", "official_overall_rank")
    oxford.to_csv(OUT / "oxford" / "city_vs_official.csv", index=False, encoding="utf-8-sig")

    kearney = pd.read_csv(OUT / "kearney" / "city_vs_official.csv")
    kearney = add_mapping(kearney, "overall_S", "official_overall_rank")
    kearney.to_csv(OUT / "kearney" / "city_vs_official.csv", index=False, encoding="utf-8-sig")

    gcim = pd.read_csv(OUT / "gcim" / "city_vs_official.csv")
    gcim = add_mapping(gcim, "overall_S", "official_overall_rank")
    gcim["mapped_gcim_ordinal"] = quantile_map_score_to_ranks(gcim["overall_S"], gcim["gcim_ordinal"])
    gcim.to_csv(OUT / "gcim" / "city_vs_official.csv", index=False, encoding="utf-8-sig")

    gawc_path = OUT / "gawc" / "city_vs_official.csv"
    if gawc_path.exists():
        gawc = pd.read_csv(gawc_path)
        score_col = "aps_core_S" if "aps_core_S" in gawc.columns else "overall_S"
        gawc = add_mapping(gawc, score_col, "published_list_ordinal")
        gawc["mapped_class_ordinal"] = quantile_map_score_to_ranks(gawc[score_col], gawc["gawc_class_ordinal"])
        gawc.to_csv(gawc_path, index=False, encoding="utf-8-sig")
        ranks_g = pd.read_csv(OUT / "comparison" / "gawc_city_ranks.csv")
        extra = gawc[["city_name", "official_rank_in50", "mapped_official_rank", "mapped_class_ordinal"]]
        ranks_g = ranks_g.drop(columns=[c for c in extra.columns if c != "city_name" and c in ranks_g.columns])
        ranks_g = ranks_g.merge(extra, on="city_name", how="left")
        ranks_g.to_csv(OUT / "comparison" / "gawc_city_ranks.csv", index=False, encoding="utf-8-sig")

    wide = pd.read_csv(OUT / "comparison" / "city_ranks_three_models.csv")
    ox_m = oxford[["city_name", "official_rank_in50", "mapped_official_rank"]].rename(
        columns={"official_rank_in50": "oxford_official_rank_in50", "mapped_official_rank": "oxford_mapped_rank"}
    )
    ke_m = kearney[["city_name", "official_rank_in50", "mapped_official_rank"]].rename(
        columns={"official_rank_in50": "kearney_official_rank_in50", "mapped_official_rank": "kearney_mapped_rank"}
    )
    gc_m = gcim[["city_name", "official_rank_in50", "mapped_official_rank"]].rename(
        columns={"official_rank_in50": "gcim_official_rank_in50", "mapped_official_rank": "gcim_mapped_rank"}
    )
    for col in [
        "oxford_official_rank_in50",
        "oxford_mapped_rank",
        "kearney_official_rank_in50",
        "kearney_mapped_rank",
        "gcim_official_rank_in50",
        "gcim_mapped_rank",
    ]:
        if col in wide.columns:
            wide = wide.drop(columns=[col])
    wide = wide.merge(ox_m, on="city_name", how="left").merge(ke_m, on="city_name", how="left").merge(gc_m, on="city_name", how="left")
    wide.to_csv(OUT / "comparison" / "city_ranks_three_models.csv", index=False, encoding="utf-8-sig")

    show = oxford[["city_name", "overall_S", "pred_rank_S", "official_overall_rank", "official_rank_in50", "mapped_official_rank"]]
    show = show.sort_values("pred_rank_S")
    print("牛津：分数 → 原始 1000 城名次刻度（按 pred_rank_S 前 10）")
    print(show.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
