# -*- coding: utf-8 -*-
"""
Map Oxford / Kearney / GCIM dimension texts onto the topic space
and compare city scores with official ranks.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from paths import LEGACY_DIR, OFFICIAL_SCORES_DIR, PIPE_DIR as PIPE  # noqa: E402
from rank_mapping import official_rank_in_sample, quantile_map_score_to_ranks  # noqa: E402

STEP6_DIR = LEGACY_DIR / "topic_dimension_mapping"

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


def _split_units(raw: str) -> list[str]:
    parts: list[str] = []
    for p in (raw or "").split(","):
        u = p.strip()
        if u and u not in parts:
            parts.append(u)
    return parts


def load_named_topics(path: Path) -> tuple[pd.DataFrame, dict[int, str]]:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    recs = []
    kw_map: dict[int, str] = {}
    for _, row in df.iterrows():
        tid = int(row["topic_id"])
        units = _split_units(str(row.get("units") or ""))
        rec = {
            "topic_id": tid,
            "label": str(row.get("label") or f"topic_{tid}").strip(),
            "count": row.get("n_occurrences") or 0,
        }
        for i in range(1, 11):
            rec[f"kw_{i}"] = units[i - 1] if i - 1 < len(units) else ""
        recs.append(rec)
        kw_map[tid] = ", ".join(units[:12] or units[:10])
    return pd.DataFrame(recs), kw_map


def build_topic_side(s6, args) -> tuple[list[dict], list[str], Any]:
    topics_df, kw_map = load_named_topics(args.topics_named)
    evidence_map: dict = {}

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
    merged = s_df.merge(
        vis[["city_id", "visibility_raw", "visibility_normalized"]],
        on="city_id", how="left", validate="one_to_one",
    )
    visibility = merged[["visibility_raw", "visibility_normalized"]]
    invalid = ~np.isfinite(visibility).all(axis=1) | (visibility < 0).any(axis=1)
    if invalid.any():
        raise ValueError(f"Missing or invalid visibility for: {merged.loc[invalid, 'city_id'].tolist()}")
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


OFFICIAL_PREFIXES = {"oxford": "01_oxford", "kearney": "02_kearney", "gcim": "03_gcim"}


def official_paths(directory: Path, model_ids: Iterable[str]) -> dict[str, Path]:
    sources = {}
    for model in model_ids:
        prefix = OFFICIAL_PREFIXES[model]
        hits = sorted(directory.glob(f"{prefix}*.csv"))
        if len(hits) != 1:
            raise ValueError(f"Expected one {prefix}*.csv in {directory}; found {[p.name for p in hits]}")
        sources[model] = hits[0]
    return sources


def load_official(sources: dict[str, Path]) -> dict[str, pd.DataFrame]:
    official = {model: pd.read_csv(path) for model, path in sources.items()}
    for model, df in official.items():
        df.columns = [c.strip() for c in df.columns]
        rank_col = {"oxford": "overall_rank", "kearney": "gci_rank_2025", "gcim": "global_rank_in_top150"}[model]
        df["official_overall_rank"] = pd.to_numeric(df[rank_col], errors="coerce")
        if model == "oxford":
            for col in ["economics_rank", "human_capital_rank", "quality_of_life_rank", "environment_rank", "governance_rank"]:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        elif model == "gcim":
            df["gcim_ordinal"] = df["gcim_rating"].map(GCIM_ORDINAL)
    return official


def compare_model(model_id: str, scored: pd.DataFrame, official: pd.DataFrame, dims: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    off = official.copy()
    off = off.rename(columns={"city": "city_name"})
    df = scored.merge(off, on="city_name", how="left", suffixes=("", "_off"), validate="one_to_one")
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

    add("overall_S vs official_rank", df["pred_rank_S"], df["official_overall_rank"], "Both series are ranks; 1 = best")
    add("overall_adjusted vs official_rank", df["pred_rank_adjusted"], df["official_overall_rank"], "Rank after S x visibility")
    add("visibility_only vs official_rank", df["pred_rank_visibility"], df["official_overall_rank"], "Baseline: visibility only")

    if model_id == "gcim":
        add("overall_S vs gcim_rating_ordinal", df["pred_rank_S"], df["gcim_ordinal"], "1-S=1 ... 3-B=9; matched ratings")
        add("overall_adjusted vs gcim_rating_ordinal", df["pred_rank_adjusted"], df["gcim_ordinal"], "")
        add("visibility_only vs gcim_rating_ordinal", df["pred_rank_visibility"], df["gcim_ordinal"], "")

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
                "Within-sample rank order vs OEGCI global dimension ranks",
            )

    score_for_map = df["overall_S"]
    official_for_map = df["official_overall_rank"]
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
            for c in ["gci_rank_2025", "gci_rank_2024", "gco_rank_2025"]
            if c in df.columns
        ]
    keep = [c for c in city_cols + extra + [f"S_{d['dimension_id']}" for d in dims] if c in df.columns]
    return df[keep], pd.DataFrame(metrics)


def refresh_official_comparisons(output_dir: Path, only: str, official_dir: Path | None = None) -> None:
    """Recompute official-rank tables from existing city_scores.csv (no remapping)."""
    model_ids = selected_models(only)
    sources = official_paths(official_dir or OFFICIAL_SCORES_DIR, model_ids)
    official = load_official(sources)
    all_metrics = []
    vis = None
    for model_id in model_ids:
        out_m = output_dir / model_id
        scored_path = out_m / "city_scores.csv"
        dim_path = out_m / "dimension_definitions.json"
        if not scored_path.exists() or not dim_path.exists():
            raise SystemExit(f"refresh-official missing {scored_path.name} or {dim_path.name} ({out_m})")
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
        summary.setdefault("official_sources", {}).update({model: str(path) for model, path in sources.items()})
        summary["kearney_official_rank"] = "GCI 2025 (158 cities)"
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
    print(f"refresh-official done: {output_dir}")
    print(
        metrics_all[metrics_all["comparison"].str.contains("overall_S vs")][
            ["model", "comparison", "n", "spearman", "kendall", "top10_overlap"]
        ].to_string(index=False)
    )


def selected_models(only: str) -> list[str]:
    wanted = {name.strip() for name in only.split(",") if name.strip()} or OFFICIAL_PREFIXES.keys()
    unknown = wanted - OFFICIAL_PREFIXES.keys()
    if unknown:
        raise SystemExit(f"Unknown model id: {sorted(unknown)}; choose from {list(OFFICIAL_PREFIXES)}")
    return [model for model in OFFICIAL_PREFIXES if model in wanted]


def main() -> None:
    parser = argparse.ArgumentParser(description="Map topics onto Oxford / Kearney / GCIM dimensions and compare with official ranks")
    cluster = PIPE / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1"
    down = PIPE / "output" / "pipeline" / "runs" / "unit_ctx_enlocal_tr_down_v1"
    parser.add_argument(
        "--topics-named",
        type=Path,
        default=cluster / "topics_named_modobj.csv",
        help="Named topic table from clustering (label + units)",
    )
    parser.add_argument(
        "--city-topic-scores",
        type=Path,
        default=down / "03_city_topic_scores" / "city_topic_scores.csv",
    )
    parser.add_argument(
        "--visibility",
        type=Path,
        default=down / "05_city_dimension_scores" / "city_visibility.csv",
        help="city_visibility.csv from the Visibility step (online network effect Visibility'_c)",
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument(
        "--official-dir",
        type=Path,
        default=OFFICIAL_SCORES_DIR,
        help="Directory with 01_oxford / 02_kearney / 03_gcim official CSVs",
    )
    parser.add_argument("--tau", type=float, default=0.20, help="Cosine threshold; 0.20 after sensitivity (0.30 falls back to argmax almost everywhere)")
    parser.add_argument("--top-n-dims", type=int, default=None)
    parser.add_argument("--embedding-model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated model ids. Default: oxford,kearney,gcim",
    )
    parser.add_argument(
        "--refresh-official",
        action="store_true",
        help="Recompute official-rank tables from existing city_scores.csv",
    )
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
    if args.refresh_official:
        refresh_official_comparisons(args.output_dir, args.only, args.official_dir)
        return

    s6 = load_step6()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    include_exclusion = bool(args.include_exclusion)

    all_models = [
        ("oxford", HERE / "dimensions" / "oxford_oegci.json", "Oxford Economics Global Cities Index 2025"),
        ("kearney", HERE / "dimensions" / "kearney_gci.json", "Kearney Global Cities Index 2025"),
        ("gcim", HERE / "dimensions" / "gcim.json", "GCIM Mid 2025 (weights 30/30/25/15 are a research assumption)"),
    ]
    wanted = selected_models(args.only)
    models = [m for m in all_models if m[0] in wanted]
    sources = official_paths(args.official_dir, wanted)
    official = load_official(sources)

    print("Encoding topic explanations (once)...")
    explanations, _texts, topic_emb, encoder = build_topic_side(s6, args)
    with (args.output_dir / "topic_explanations.jsonl").open("w", encoding="utf-8") as f:
        for exp in explanations:
            f.write(json.dumps(exp, ensure_ascii=False) + "\n")

    city_topics = pd.read_csv(args.city_topic_scores)
    city_topics.columns = [c.strip() for c in city_topics.columns]
    vis = pd.read_csv(args.visibility)
    vis.columns = [c.strip() for c in vis.columns]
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
        print(f"  fallback topics (sim<tau all-zero -> argmax): {mapped['n_fallback']}")
        overall_row = metrics[metrics["comparison"] == "overall_S vs official_rank"].iloc[0]
        print(f"  Spearman(overall_S vs official_rank): {overall_row['spearman']}  n={overall_row['n']}")

    cmp_dir = args.output_dir / "comparison"
    cmp_dir.mkdir(parents=True, exist_ok=True)
    metrics_all = pd.concat(all_metrics, ignore_index=True)
    ran_ids = [m[0] for m in models]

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
            "M": "M_{k,d}=sim'_{k,d}/sum_d sim'_{k,d}, sim'=0 if sim<tau; all-zero rows fall back to argmax",
            "S": "S_{c,d}=sum_k TopicScore_{c,k} M_{k,d}",
            "overall_S": "sum_d w_d S_{c,d}",
            "overall_adjusted": "overall_S * Visibility'_c",
        },
        "weights": {
            "oxford": "Economics 30% + Human Capital 25% + Quality of Life 25% + Environment 10% + Governance 10%",
            "kearney": "Business 30% + Human Capital 30% + Information 15% + Culture 15% + Political 10%",
            "gcim": "Economics 30% + Political 30% + Cultural+Tech 25% + Demographic 15%",
        },
        "official_sources": {model: str(path) for model, path in sources.items()},
        "headline_spearman": metrics_all.loc[
            metrics_all["comparison"].isin(
                [
                    "overall_S vs official_rank",
                    "overall_S vs gcim_rating_ordinal",
                ]
            ),
            ["model", "comparison", "n", "spearman", "spearman_p", "kendall", "top10_overlap"],
        ].to_dict(orient="records"),
        "inputs": {
            "topics_named": str(args.topics_named),
            "city_topic_scores": str(args.city_topic_scores),
            "visibility": str(args.visibility),
        },
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Output: {args.output_dir}")
    print(metrics_all[metrics_all["comparison"].str.contains("overall_S vs")][
        ["model", "comparison", "n", "spearman", "kendall", "top10_overlap"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
