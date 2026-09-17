# -*- coding: utf-8 -*-
"""
将世界城市模型的维度代入第6步（主题→维度映射）与第7–8步（城市维度分），
再与官方名次/评级/等级对照。默认跑牛津 / 科尔尼 / GCIM；GaWC 用 --only gawc 单独跑。
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

import argparse
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

STEP6_DIR = LEGACY_DIR / "6主题到世界模型维度的映射"
STEP78_DIR = LEGACY_DIR / "78计算城市世界模型维度分值"
HERE = Path(__file__).resolve().parent

import sys

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from rank_mapping import official_rank_in_sample, quantile_map_score_to_ranks

GCIM_ORDINAL = {
    "1-S": 1,
    "1-A": 2,
    "1-B": 3,
    "1-C": 4,
    "2-A": 5,
    "2-B": 6,
    "2-C": 7,
    "3-A": 8,
    "3-B": 9,
    "3-C": 10,
}

# 1 = 最高一体化。GaWC 不公布 GNC 数值，只公布等级；等级内城市并列。
GAWC_CLASS_ORDINAL = {
    "Alpha++": 1,
    "Alpha+": 2,
    "Alpha": 3,
    "Alpha-": 4,
    "Beta+": 5,
    "Beta": 6,
    "Beta-": 7,
    "Gamma+": 8,
    "Gamma": 9,
    "Gamma-": 10,
    "High Sufficiency": 11,
    "Sufficiency": 12,
}


def load_step6():
    spec = importlib.util.spec_from_file_location(
        "step6_mapping", STEP6_DIR / "run_topic_dimension_mapping.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def spearman_kendall(a: pd.Series, b: pd.Series) -> dict[str, float | None]:
    pair = pd.DataFrame({"a": a, "b": b}).dropna()
    n = len(pair)
    if n < 3:
        return {"n": n, "spearman": None, "spearman_p": None, "kendall": None, "kendall_p": None}
    rho = float(pair["a"].corr(pair["b"], method="spearman"))
    tau = float(pair["a"].corr(pair["b"], method="kendall"))
    sp_p = kd_p = None
    try:
        from scipy import stats

        sp_p = float(stats.spearmanr(pair["a"], pair["b"]).pvalue)
        kd_p = float(stats.kendalltau(pair["a"], pair["b"]).pvalue)
    except Exception:
        pass
    return {
        "n": n,
        "spearman": round(rho, 4) if rho == rho else None,
        "spearman_p": round(sp_p, 4) if sp_p is not None else None,
        "kendall": round(tau, 4) if tau == tau else None,
        "kendall_p": round(kd_p, 4) if kd_p is not None else None,
    }


def topk_overlap(rank_a: pd.Series, rank_b: pd.Series, cities: pd.Series, k: int = 10) -> dict[str, Any]:
    pair = pd.DataFrame({"a": rank_a.to_numpy(), "b": rank_b.to_numpy(), "city": cities.to_numpy()}).dropna(subset=["a", "b"])
    set_a = set(pair.nsmallest(k, "a")["city"].astype(str))
    set_b = set(pair.nsmallest(k, "b")["city"].astype(str))
    inter = set_a & set_b
    return {"k": k, "overlap_n": len(inter), "overlap_cities": sorted(inter)}


def rank_desc(score: pd.Series) -> pd.Series:
    return score.rank(ascending=False, method="min").astype(int)


def build_topic_side(s6, args) -> tuple[list[dict], list[str], Any]:
    topics_df = pd.read_csv(args.topics_merged)
    topics_df.columns = [c.strip() for c in topics_df.columns]
    kw_df = pd.read_csv(args.topic_keywords)
    kw_map = {int(r["topic_id"]): str(r["keywords"]) for _, r in kw_df.iterrows()}
    evidence_map = s6.collect_topic_evidence(args.assignments)

    explanations = []
    texts = []
    for _, row in topics_df.iterrows():
        tid = int(row["topic_id"])
        exp = s6.build_topic_explanation(row, kw_map.get(tid, ""), evidence_map.get(tid, []))
        explanations.append(exp)
        texts.append(exp["explanation_text"])

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.embedding_model)
    topic_emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return explanations, texts, topic_emb, model


def map_one_model(
    s6,
    model_id: str,
    dims: list[dict],
    topic_emb,
    explanations,
    encoder,
    tau: float,
    top_n,
    out_dir: Path,
    *,
    include_exclusion: bool = False,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    dim_ids = [d["dimension_id"] for d in dims]
    dim_texts = [s6.build_dimension_text(d, include_exclusion=include_exclusion) for d in dims]
    dim_emb = encoder.encode(dim_texts, normalize_embeddings=True, show_progress_bar=False)
    sim = cosine_similarity(topic_emb, dim_emb)
    topic_ids = [int(t["topic_id"]) for t in explanations]

    sim_df = pd.DataFrame(sim, index=topic_ids, columns=dim_ids)
    sim_df.index.name = "topic_id"
    sim_df.to_csv(out_dir / "similarity_matrix.csv", encoding="utf-8-sig")

    tau_grid = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    sens = s6.run_tau_sensitivity(sim, tau_grid)
    sens.to_csv(out_dir / "tau_sensitivity.csv", index=False, encoding="utf-8-sig")

    sim_filtered = s6.apply_threshold(sim, tau)
    m_matrix = s6.normalize_rows(sim_filtered, top_n=top_n)
    n_fallback = 0
    for i in range(m_matrix.shape[0]):
        if m_matrix[i].sum() == 0:
            m_matrix[i, int(np.argmax(sim[i]))] = 1.0
            n_fallback += 1

    pd.DataFrame(sim_filtered, index=topic_ids, columns=dim_ids).rename_axis("topic_id").to_csv(
        out_dir / "similarity_filtered.csv", encoding="utf-8-sig"
    )
    m_df = pd.DataFrame(m_matrix, index=topic_ids, columns=[f"M_{d}" for d in dim_ids])
    m_df.index.name = "topic_id"
    m_df.reset_index().to_csv(out_dir / "topic_dimension_mapping_M.csv", index=False, encoding="utf-8-sig")

    dim_name = {d["dimension_id"]: d["name"] for d in dims}
    topic_label = {t["topic_id"]: t["label"] for t in explanations}
    long_rows = []
    for i, tid in enumerate(topic_ids):
        for j, did in enumerate(dim_ids):
            if m_matrix[i, j] > 0:
                long_rows.append(
                    {
                        "model": model_id,
                        "topic_id": tid,
                        "topic_label": topic_label[tid],
                        "dimension_id": did,
                        "dimension_name": dim_name[did],
                        "weight": dims[j]["weight"],
                        "sim": round(float(sim[i, j]), 4),
                        "M_kd": round(float(m_matrix[i, j]), 4),
                    }
                )
    pd.DataFrame(long_rows).to_csv(out_dir / "topic_dimension_mapping_long.csv", index=False, encoding="utf-8-sig")

    with (out_dir / "dimension_definitions.json").open("w", encoding="utf-8") as f:
        json.dump(
            [
                {
                    **d,
                    "definition_text": s6.build_dimension_text(d, include_exclusion=include_exclusion),
                }
                for d in dims
            ],
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {
        "topic_ids": topic_ids,
        "dim_ids": dim_ids,
        "m_df": m_df.reset_index(),
        "sim": sim,
        "n_fallback": n_fallback,
        "sens": sens,
        "dims": dims,
        "dim_name": dim_name,
    }


def compute_S(city_topics: pd.DataFrame, mapping_m: pd.DataFrame, topic_ids: list[int], dim_ids: list[int]) -> pd.DataFrame:
    m = mapping_m.set_index("topic_id")
    rows = []
    for _, city in city_topics.iterrows():
        row: dict[str, Any] = {"city_id": city["city_id"], "city_name": city["city_name"]}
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


def attach_visibility_and_overall(s_df: pd.DataFrame, vis: pd.DataFrame, dims: list[dict]) -> pd.DataFrame:
    merged = s_df.merge(vis[["city_id", "visibility_raw", "visibility_normalized"]], on="city_id", how="left")
    dim_ids = [d["dimension_id"] for d in dims]
    weights = {d["dimension_id"]: float(d["weight"]) for d in dims}
    merged["overall_S"] = 0.0
    for d in dim_ids:
        merged[f"AdjustedScore_{d}"] = (merged[f"S_{d}"] * merged["visibility_normalized"]).round(6)
        merged["overall_S"] = merged["overall_S"] + merged[f"S_{d}"] * weights[d]
    merged["overall_S"] = merged["overall_S"].round(6)
    merged["overall_adjusted"] = (merged["overall_S"] * merged["visibility_normalized"]).round(6)
    merged["pred_rank_S"] = rank_desc(merged["overall_S"])
    merged["pred_rank_adjusted"] = rank_desc(merged["overall_adjusted"])
    merged["pred_rank_visibility"] = rank_desc(merged["visibility_normalized"])
    for d in dim_ids:
        merged[f"pred_rank_S_{d}"] = rank_desc(merged[f"S_{d}"])
        merged[f"pred_rank_adj_{d}"] = rank_desc(merged[f"AdjustedScore_{d}"])
    return merged


def write_gawc_diagnostics(
    scored: pd.DataFrame,
    city_cmp: pd.DataFrame,
    mapped: dict[str, Any],
    out_m: Path,
    dims: list[dict],
) -> None:
    """GaWC 没有分维官方名次；按 2024 等级汇总 mean S，并写分维摘要。"""
    cmp = city_cmp.copy()
    if "aps_core_S" not in cmp.columns:
        cmp["aps_core_S"] = cmp["S_1"] + cmp["S_3"] + cmp["S_4"] + cmp["S_5"]
    rows = []
    for cls, sub in cmp.groupby("gawc_class", dropna=False):
        rec = {
            "gawc_class": cls,
            "gawc_class_ordinal": GAWC_CLASS_ORDINAL.get(cls),
            "n_cities": int(len(sub)),
            "mean_overall_S": round(float(sub["overall_S"].mean()), 6),
            "mean_aps_core_S": round(float(sub["aps_core_S"].mean()), 6),
            "mean_pred_rank_S": round(float(sub["pred_rank_S"].mean()), 2),
            "mean_pred_rank_aps_core": round(float(sub["pred_rank_aps_core"].mean()), 2)
            if "pred_rank_aps_core" in sub.columns
            else None,
            "mean_S_accountancy": round(float(sub["S_1"].mean()), 4),
            "mean_S_advertising": round(float(sub["S_2"].mean()), 4),
            "mean_S_finance": round(float(sub["S_3"].mean()), 4),
            "mean_S_law": round(float(sub["S_4"].mean()), 4),
            "mean_S_consultancy": round(float(sub["S_5"].mean()), 4),
            "cities": "; ".join(sorted(sub["city_name"].astype(str))),
        }
        rows.append(rec)
    class_df = pd.DataFrame(rows).sort_values("gawc_class_ordinal", na_position="last")
    class_df.to_csv(out_m / "class_mean_S.csv", index=False, encoding="utf-8-sig")

    mmap = pd.read_csv(out_m / "topic_dimension_mapping_long.csv")
    summary_rows = []
    for d in dims:
        did = d["dimension_id"]
        s = scored[f"S_{did}"]
        tsub = mmap[mmap["dimension_id"] == did]
        top_topics = tsub.sort_values("M_kd", ascending=False).head(3)
        ranked = scored.assign(_r=scored[f"pred_rank_S_{did}"]).sort_values("_r")
        summary_rows.append(
            {
                "model": "gawc",
                "dimension_id": did,
                "dimension_en": d["name"],
                "dimension_zh": d.get("name_zh", ""),
                "weight": d["weight"],
                "mean_S": round(float(s.mean()), 4),
                "mean_S_pct": round(float(s.mean()) * 100, 2),
                "n_topics_mapped": int((tsub["M_kd"] > 0).sum()),
                "n_fallback_topics": int(mapped.get("n_fallback", 0)),
                "top_contributing_topics": "; ".join(
                    f"{row.topic_label} ({row.M_kd:.2f})" for row in top_topics.itertuples()
                ),
                "top5_by_S": "; ".join(ranked.head(5)["city_name"].tolist()),
                "bottom5_by_S": "; ".join(ranked.tail(5).iloc[::-1]["city_name"].tolist()),
            }
        )
    pd.DataFrame(summary_rows).to_csv(out_m / "dimension_summary.csv", index=False, encoding="utf-8-sig")


def load_official() -> dict[str, pd.DataFrame]:
    survey = OFFICIAL_SCORES_DIR
    ox = pd.read_csv(survey / "04_oxford_economics_gci_2025_50cities.csv")
    ke = pd.read_csv(survey / "02_kearney_gci_gco_2025_50cities.csv")
    ke24 = pd.read_csv(survey / "02_kearney_gci_gco_2024_50cities.csv")
    gc = pd.read_csv(survey / "03_gcim_2025_50cities.csv")
    gw = pd.read_csv(survey / "01_gawc_2024_50cities.csv")
    for df in (ox, ke, ke24, gc, gw):
        df.columns = [c.strip() for c in df.columns]
    ke = ke.merge(ke24[["city", "gco_rank_2024"]], on="city", how="left")
    ox["official_overall_rank"] = pd.to_numeric(ox["overall_rank"], errors="coerce")
    for col in ["economics_rank", "human_capital_rank", "quality_of_life_rank", "environment_rank", "governance_rank"]:
        ox[col] = pd.to_numeric(ox[col], errors="coerce")
    ke["official_overall_rank"] = pd.to_numeric(ke["gci_rank_2025"], errors="coerce")
    gc["gcim_ordinal"] = gc["gcim_rating"].map(GCIM_ORDINAL)
    gc["official_overall_rank"] = pd.to_numeric(gc["global_rank_in_top150"], errors="coerce")
    gw["gawc_class_ordinal"] = gw["gawc_class"].map(GAWC_CLASS_ORDINAL)
    gw["official_overall_rank"] = gw["gawc_class_ordinal"]
    gw["published_list_ordinal"] = pd.to_numeric(gw["published_list_ordinal"], errors="coerce")
    return {"oxford": ox, "kearney": ke, "gcim": gc, "gawc": gw}


def compare_model(model_id: str, scored: pd.DataFrame, official: pd.DataFrame, dims: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    off = official.copy()
    off = off.rename(columns={"city": "city_name"})
    df = scored.merge(off, on="city_name", how="left", suffixes=("", "_off"))
    metrics = []

    def add(kind, pred, official_rank, note=""):
        stats = spearman_kendall(pred, official_rank)
        ov = topk_overlap(pred, official_rank, df["city_name"], 10)
        metrics.append(
            {
                "model": model_id,
                "comparison": kind,
                "n": stats["n"],
                "spearman": stats["spearman"],
                "spearman_p": stats["spearman_p"],
                "kendall": stats["kendall"],
                "kendall_p": stats["kendall_p"],
                "top10_overlap": ov["overlap_n"],
                "top10_cities": "; ".join(ov["overlap_cities"]),
                "note": note,
            }
        )

    add("overall_S vs official_rank", df["pred_rank_S"], df["official_overall_rank"], "双方均为名次，1=最好")
    add("overall_adjusted vs official_rank", df["pred_rank_adjusted"], df["official_overall_rank"], "S×可见度后再排名")
    add("visibility_only vs official_rank", df["pred_rank_visibility"], df["official_overall_rank"], "基线：只用在线可见度")

    if model_id == "gcim":
        add("overall_S vs gcim_rating_ordinal", df["pred_rank_S"], df["gcim_ordinal"], "1-S=1 … 3-B=9，覆盖全部50城")
        add("overall_adjusted vs gcim_rating_ordinal", df["pred_rank_adjusted"], df["gcim_ordinal"], "")
        add("visibility_only vs gcim_rating_ordinal", df["pred_rank_visibility"], df["gcim_ordinal"], "")

    if model_id == "gawc":
        add(
            "overall_S vs gawc_class_ordinal",
            df["pred_rank_S"],
            df["gawc_class_ordinal"],
            "等权合成在 TopicScore 与 M 均行归一化时近似恒定，名次主要由舍入误差决定，不宜解读",
        )
        add("overall_adjusted vs gawc_class_ordinal", df["pred_rank_adjusted"], df["gawc_class_ordinal"], "退化成可见度排序")
        add("visibility_only vs gawc_class_ordinal", df["pred_rank_visibility"], df["gawc_class_ordinal"], "")
        add(
            "overall_S vs published_list_ordinal",
            df["pred_rank_S"],
            df["published_list_ordinal"],
            "辅对照：官网分类名单按连通度排序的序号，不是官方名次",
        )
        # 等权 overall 退化后：用会计+金融+法律+咨询（剔除被文化主题占满的广告维）
        df["aps_core_S"] = df["S_1"] + df["S_3"] + df["S_4"] + df["S_5"]
        df["pred_rank_aps_core"] = rank_desc(df["aps_core_S"])
        add(
            "aps_core excl. advertising vs gawc_class_ordinal",
            df["pred_rank_aps_core"],
            df["gawc_class_ordinal"],
            "S_会计+金融+法律+咨询；广告维吃掉约60%语义且多来自文化主题",
        )
        add(
            "aps_core excl. advertising vs published_list_ordinal",
            df["pred_rank_aps_core"],
            df["published_list_ordinal"],
            "",
        )
        for d in dims:
            did = d["dimension_id"]
            add(
                f"dim{did}_{d['name']} S-rank vs gawc_class_ordinal",
                df[f"pred_rank_S_{did}"],
                df["gawc_class_ordinal"],
                "分维对照：网页语义在该 APS 行业上的份额 vs GaWC 2024 等级序",
            )

    if model_id == "oxford":
        mapping = [
            (1, "economics_rank"),
            (2, "human_capital_rank"),
            (3, "quality_of_life_rank"),
            (4, "environment_rank"),
            (5, "governance_rank"),
        ]
        for did, col in mapping:
            add(
                f"dim{did}_{dims[did - 1]['name']} S-rank vs official dim rank",
                df[f"pred_rank_S_{did}"],
                df[col],
                "50城内重排名对照OEGCI全球名次的相对顺序",
            )

    score_for_map = df["aps_core_S"] if model_id == "gawc" and "aps_core_S" in df.columns else df["overall_S"]
    official_for_map = df["published_list_ordinal"] if model_id == "gawc" else df["official_overall_rank"]
    df["official_rank_in50"] = official_rank_in_sample(official_for_map)
    df["mapped_official_rank"] = quantile_map_score_to_ranks(score_for_map, official_for_map)

    city_cols = [
        "city_id",
        "city_name",
        "overall_S",
        "overall_adjusted",
        "pred_rank_S",
        "pred_rank_adjusted",
        "pred_rank_visibility",
        "official_overall_rank",
        "official_rank_in50",
        "mapped_official_rank",
        "visibility_normalized",
    ]
    extra = []
    if model_id == "gcim" and "gcim_rating" in df.columns:
        extra = ["gcim_rating", "gcim_ordinal"]
    if model_id == "oxford":
        extra = ["economics_rank", "human_capital_rank", "quality_of_life_rank", "environment_rank", "governance_rank"]
    if model_id == "kearney":
        extra = [
            c
            for c in ["gci_rank_2025", "gci_rank_2024", "gco_rank_2025", "gco_rank_2024"]
            if c in df.columns
        ]
    if model_id == "gawc":
        extra = ["gawc_class", "gawc_class_ordinal", "published_list_ordinal", "aps_core_S", "pred_rank_aps_core"]
    keep = [c for c in city_cols + extra + [f"S_{d['dimension_id']}" for d in dims] if c in df.columns]
    return df[keep], pd.DataFrame(metrics)


def refresh_official_comparisons(output_dir: Path, only: str) -> None:
    """Recompute official-rank tables from existing city_scores.csv (no remapping)."""
    official = load_official()
    model_ids = ["oxford", "kearney", "gcim"]
    if only.strip():
        model_ids = [x.strip() for x in only.split(",") if x.strip()]
    all_metrics = []
    vis = None
    for model_id in model_ids:
        out_m = output_dir / model_id
        scored_path = out_m / "city_scores.csv"
        dim_path = out_m / "dimension_definitions.json"
        if not scored_path.exists() or not dim_path.exists():
            raise SystemExit(f"refresh-official 缺少 {scored_path.name} 或 {dim_path.name}（{out_m}）")
        scored = pd.read_csv(scored_path)
        scored.columns = [c.strip() for c in scored.columns]
        dims = json.loads(dim_path.read_text(encoding="utf-8"))
        city_cmp, metrics = compare_model(model_id, scored, official[model_id], dims)
        city_cmp.to_csv(out_m / "city_vs_official.csv", index=False, encoding="utf-8-sig")
        metrics.to_csv(out_m / "comparison_metrics.csv", index=False, encoding="utf-8-sig")
        all_metrics.append(metrics)
        if vis is None and "visibility_normalized" in scored.columns:
            vis = scored[["city_name", "visibility_normalized"]].copy()
        overall_row = metrics[metrics["comparison"] == "overall_S vs official_rank"].iloc[0]
        print(f"  {model_id}: Spearman(overall_S vs official_rank)={overall_row['spearman']}  n={overall_row['n']}")

    cmp_dir = output_dir / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    metrics_all = pd.concat(all_metrics, ignore_index=True)
    metrics_all.to_csv(cmp_dir / "comparison_metrics_all.csv", index=False, encoding="utf-8-sig")
    wide_parts = []
    for model_id in model_ids:
        sub = pd.read_csv(output_dir / model_id / "city_vs_official.csv")
        keep = sub[["city_name", "overall_S", "pred_rank_S", "pred_rank_adjusted", "official_overall_rank"]].copy()
        keep.columns = [
            "city_name",
            f"{model_id}_overall_S",
            f"{model_id}_pred_rank_S",
            f"{model_id}_pred_rank_adj",
            f"{model_id}_official_rank",
        ]
        wide_parts.append(keep)
    wide = wide_parts[0]
    for part in wide_parts[1:]:
        wide = wide.merge(part, on="city_name", how="outer")
    if vis is not None:
        wide = wide.merge(vis, on="city_name", how="left")
    wide.to_csv(cmp_dir / "city_ranks_three_models.csv", index=False, encoding="utf-8-sig")

    summary_path = output_dir / "run_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["refresh_official_utc"] = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        summary.setdefault("official_sources", {})
        summary["official_sources"]["kearney"] = (
            "data/official_scores/02_kearney_gci_gco_2025_50cities.csv"
        )
        summary["kearney_official_rank"] = "GCI 2025 (158 cities); 2024 CSV retained separately"
        summary["headline_spearman"] = metrics_all.loc[
            metrics_all["comparison"].isin(
                [
                    "overall_S vs official_rank",
                    "overall_S vs gcim_rating_ordinal",
                ]
            ),
            ["model", "comparison", "n", "spearman", "spearman_p", "kendall", "top10_overlap"],
        ].to_dict(orient="records")
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"refresh-official 完成: {output_dir}")
    print(
        metrics_all[metrics_all["comparison"].str.contains("overall_S vs")][
            ["model", "comparison", "n", "spearman", "kendall", "top10_overlap"]
        ].to_string(index=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="世界城市模型代入第6+78步并与官方结果对照")
    parser.add_argument("--topics-merged", type=Path, default=LEGACY_DIR / "2LLM 迭代合并相似主题" / "output" / "topics_merged.csv")
    parser.add_argument(
        "--topic-keywords",
        type=Path,
        default=LEGACY_DIR / "345网页、主题和城市之间的关系" / "output" / "topic_keywords_expanded.csv",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=LEGACY_DIR / "2LLM 迭代合并相似主题" / "output" / "document_topic_assignments_merged.jsonl",
    )
    parser.add_argument(
        "--city-topic-scores",
        type=Path,
        default=LEGACY_DIR / "345网页、主题和城市之间的关系" / "output" / "city_topic_scores.csv",
    )
    parser.add_argument(
        "--visibility",
        type=Path,
        default=STEP78_DIR / "output" / "city_visibility.csv",
        help="复用第78步已算好的 Visibility_c，避免重扫 jsonl",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--tau", type=float, default=0.20, help="官方维度文本与主题相似度偏低，敏感性分析后取 0.20（0.30 会导致几乎全部回退 argmax）")
    parser.add_argument("--top-n-dims", type=int, default=None)
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="只跑指定模型，逗号分隔。例：gawc。默认 oxford,kearney,gcim（不含 GaWC，避免覆盖已有三模型对照表）",
    )
    parser.add_argument(
        "--refresh-official",
        action="store_true",
        help="只按已有 city_scores.csv 重算与官方名次对照，不重做主题映射",
    )
    excl = parser.add_mutually_exclusive_group()
    excl.add_argument(
        "--include-exclusion",
        dest="include_exclusion",
        action="store_true",
        help="在 D_d 嵌入文本中拼 Exclusion criteria（默认不拼）",
    )
    excl.add_argument(
        "--no-exclusion",
        dest="include_exclusion",
        action="store_false",
        help="不拼 Exclusion（默认）",
    )
    parser.set_defaults(include_exclusion=False)
    args = parser.parse_args()
    if args.refresh_official:
        refresh_official_comparisons(args.output_dir, args.only)
        return

    s6 = load_step6()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    include_exclusion = bool(args.include_exclusion)

    all_models = [
        ("oxford", HERE / "dimensions" / "oxford_oegci.json", "Oxford Economics Global Cities Index 2025"),
        ("kearney", HERE / "dimensions" / "kearney_gci.json", "Kearney Global Cities Index 2025"),
        ("gcim", HERE / "dimensions" / "gcim.json", "GCIM Mid 2025（权重为研究假设 30/30/25/15）"),
        (
            "gawc",
            HERE / "dimensions" / "gawc.json",
            "GaWC 2024 interlocking network（APS 五行业；等权 20% 为研究假设，官网无百分比权重）",
        ),
    ]
    if args.only.strip():
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        unknown = wanted - {m[0] for m in all_models}
        if unknown:
            raise SystemExit(f"未知模型 id: {sorted(unknown)}；可选 { [m[0] for m in all_models] }")
        models = [m for m in all_models if m[0] in wanted]
    else:
        models = [m for m in all_models if m[0] != "gawc"]

    print("加载主题解释并编码（只做一次）...")
    explanations, _texts, topic_emb, encoder = build_topic_side(s6, args)
    with (args.output_dir / "topic_explanations.jsonl").open("w", encoding="utf-8") as f:
        for exp in explanations:
            f.write(json.dumps(exp, ensure_ascii=False) + "\n")

    city_topics = pd.read_csv(args.city_topic_scores)
    city_topics.columns = [c.strip() for c in city_topics.columns]
    vis = pd.read_csv(args.visibility)
    vis.columns = [c.strip() for c in vis.columns]
    official = load_official()

    all_metrics = []
    all_cities = []

    for model_id, dim_path, label in models:
        print(f"\n=== {label} ===")
        dims = json.loads(dim_path.read_text(encoding="utf-8"))
        out_m = args.output_dir / model_id
        mapped = map_one_model(
            s6,
            model_id,
            dims,
            topic_emb,
            explanations,
            encoder,
            args.tau,
            args.top_n_dims,
            out_m,
            include_exclusion=include_exclusion,
        )
        s_df = compute_S(city_topics, mapped["m_df"], mapped["topic_ids"], mapped["dim_ids"])
        scored = attach_visibility_and_overall(s_df, vis, dims)
        scored.insert(0, "model", model_id)
        scored.to_csv(out_m / "city_scores.csv", index=False, encoding="utf-8-sig")

        long_rows = []
        for _, row in scored.iterrows():
            for d in dims:
                did = d["dimension_id"]
                long_rows.append(
                    {
                        "model": model_id,
                        "city_id": row["city_id"],
                        "city_name": row["city_name"],
                        "dimension_id": did,
                        "dimension_name": d["name"],
                        "dimension_weight": d["weight"],
                        "S_cd": row[f"S_{did}"],
                        "AdjustedScore_cd": row[f"AdjustedScore_{did}"],
                        "pred_rank_S_d": row[f"pred_rank_S_{did}"],
                    }
                )
        pd.DataFrame(long_rows).to_csv(out_m / "city_scores_long.csv", index=False, encoding="utf-8-sig")

        city_cmp, metrics = compare_model(model_id, scored, official[model_id], dims)
        city_cmp.to_csv(out_m / "city_vs_official.csv", index=False, encoding="utf-8-sig")
        metrics.to_csv(out_m / "comparison_metrics.csv", index=False, encoding="utf-8-sig")
        all_metrics.append(metrics)
        all_cities.append(city_cmp.assign(model=model_id))

        mapped["sens"].assign(model=model_id).to_csv(out_m / "tau_sensitivity.csv", index=False, encoding="utf-8-sig")
        print(f"  fallback topics (sim<τ 全零回退argmax): {mapped['n_fallback']}")
        headline_key = (
            "aps_core excl. advertising vs gawc_class_ordinal" if model_id == "gawc" else "overall_S vs official_rank"
        )
        overall_row = metrics[metrics["comparison"] == headline_key].iloc[0]
        print(f"  Spearman({headline_key}): {overall_row['spearman']}  n={overall_row['n']}")
        if model_id == "gawc":
            write_gawc_diagnostics(scored, city_cmp, mapped, out_m, dims)

    cmp_dir = args.output_dir / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    metrics_all = pd.concat(all_metrics, ignore_index=True)
    ran_ids = [m[0] for m in models]
    gawc_only = ran_ids == ["gawc"]

    if gawc_only:
        metrics_all.to_csv(cmp_dir / "gawc_comparison_metrics.csv", index=False, encoding="utf-8-sig")
        wide = pd.read_csv(args.output_dir / "gawc" / "city_vs_official.csv")
        keep = wide[
            [
                "city_name",
                "overall_S",
                "pred_rank_S",
                "pred_rank_adjusted",
                "official_overall_rank",
                "gawc_class",
                "gawc_class_ordinal",
                "published_list_ordinal",
                "aps_core_S",
                "pred_rank_aps_core",
            ]
        ].copy()
        vis_small = vis[["city_name", "visibility_normalized"]].copy()
        keep = keep.merge(vis_small, on="city_name", how="left")
        keep.to_csv(cmp_dir / "gawc_city_ranks.csv", index=False, encoding="utf-8-sig")
        for fname in ("class_mean_S.csv", "dimension_summary.csv"):
            src = args.output_dir / "gawc" / fname
            if src.exists():
                pd.read_csv(src).to_csv(cmp_dir / f"gawc_{fname}", index=False, encoding="utf-8-sig")
        summary_path = args.output_dir / "gawc" / "run_summary.json"
    else:
        metrics_all.to_csv(cmp_dir / "comparison_metrics_all.csv", index=False, encoding="utf-8-sig")
        wide_parts = []
        for model_id, _p, _l in models:
            sub = pd.read_csv(args.output_dir / model_id / "city_vs_official.csv")
            keep = sub[["city_name", "overall_S", "pred_rank_S", "pred_rank_adjusted", "official_overall_rank"]].copy()
            keep.columns = [
                "city_name",
                f"{model_id}_overall_S",
                f"{model_id}_pred_rank_S",
                f"{model_id}_pred_rank_adj",
                f"{model_id}_official_rank",
            ]
            wide_parts.append(keep)
        wide = wide_parts[0]
        for part in wide_parts[1:]:
            wide = wide.merge(part, on="city_name", how="outer")
        vis_small = vis[["city_name", "visibility_normalized"]].copy()
        wide = wide.merge(vis_small, on="city_name", how="left")
        wide.to_csv(cmp_dir / "city_ranks_three_models.csv", index=False, encoding="utf-8-sig")
        summary_path = args.output_dir / "run_summary.json"

    summary = {
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
        "tau": args.tau,
        "top_n_dims": args.top_n_dims,
        "include_exclusion": include_exclusion,
        "embedding_model": args.embedding_model,
        "models_run": ran_ids,
        "n_topics": len(explanations),
        "n_cities": len(city_topics),
        "formulas": {
            "M": "M_{k,d}=sim'_{k,d}/sum_d sim'_{k,d}, sim'=0 if sim<τ; 全零行回退 argmax",
            "S": "S_{c,d}=sum_k TopicScore_{c,k} M_{k,d}",
            "overall_S": "sum_d w_d S_{c,d}",
            "overall_adjusted": "overall_S * Visibility'_c",
        },
        "weights": {
            "oxford": "Economics 30% + Human Capital 25% + Quality of Life 25% + Environment 10% + Governance 10%（官方）",
            "kearney": "Business 30% + Human Capital 30% + Information 15% + Culture 15% + Political 10%（官方 GCI）",
            "gcim": "Economics 30% + Political 30% + Cultural+Tech 25% + Demographic 15%（研究假设）",
            "gawc": "Accountancy 20% + Advertising 20% + Finance 20% + Law 20% + Management consultancy 20%（研究假设等权；官网无百分比权重，五行业进入同一互锁网络）",
        },
        "official_sources": {
            "oxford": "data/official_scores/04_oxford_economics_gci_2025_50cities.csv",
            "kearney": "data/official_scores/02_kearney_gci_gco_2025_50cities.csv",
            "gcim": "data/official_scores/03_gcim_2025_50cities.csv",
            "gawc": "data/official_scores/01_gawc_2024_50cities.csv",
        },
        "headline_spearman": metrics_all.loc[
            metrics_all["comparison"].isin(
                [
                    "overall_S vs official_rank",
                    "overall_S vs gcim_rating_ordinal",
                    "overall_S vs gawc_class_ordinal",
                    "overall_S vs published_list_ordinal",
                    "aps_core excl. advertising vs gawc_class_ordinal",
                ]
            ),
            ["model", "comparison", "n", "spearman", "spearman_p", "kendall", "top10_overlap"],
        ].to_dict(orient="records"),
        "inputs": {
            "topics_merged": str(args.topics_merged),
            "city_topic_scores": str(args.city_topic_scores),
            "visibility": str(args.visibility),
        },
        "gawc_notes": (
            "GaWC 2024 不公布 GNC 数值分，只公布 Alpha++…Sufficiency 等级。"
            "overall_S 的等权合成是网页语义代理，不是互锁网络连通度 C_a。"
        ),
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n完成。输出目录: {args.output_dir}")
    print(metrics_all[metrics_all["comparison"].str.contains("overall_S vs")][
        ["model", "comparison", "n", "spearman", "kendall", "top10_overlap"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
