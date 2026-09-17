# -*- coding: utf-8 -*-
"""
各世界模型维度 vs 网络语义维：Pearson r、Spearman ρ、95% CI、p、BH-FDR q。

主表：该模型维度上的网页语义分 S_d 对照官方地位（牛津用官方分维名次取反；
其余模型无公开分维分，用总分/评级序取反）。
附表：原始 10 个网络语义维 S_k 对照各模型官方总分。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
N_BOOT = 5000
SEED = 20260817
ZCRIT = stats.norm.ppf(0.975)

OXFORD_DIMS = [
    (1, "Economics", "经济", "economics_rank"),
    (2, "Human Capital", "人力资本", "human_capital_rank"),
    (3, "Quality of Life", "生活质量", "quality_of_life_rank"),
    (4, "Environment", "环境", "environment_rank"),
    (5, "Governance", "治理", "governance_rank"),
]
KEARNEY_DIMS = [
    (1, "Business Activity", "商业活动"),
    (2, "Human Capital", "人力资本"),
    (3, "Information Exchange", "信息交流"),
    (4, "Cultural Experience", "文化体验"),
    (5, "Political Engagement", "政治事务"),
]
GCIM_DIMS = [
    (1, "Economics", "经济"),
    (2, "Political", "政治"),
    (3, "Cultural + Technological", "文化与科技"),
    (4, "Demographic", "人口"),
]
GAWC_DIMS = [
    (1, "Accountancy", "会计"),
    (2, "Advertising", "广告"),
    (3, "Finance", "金融"),
    (4, "Law", "法律"),
    (5, "Management consultancy", "管理咨询"),
]


def bh_qvalues(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    q = np.full(m, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return q
    pv = p[ok]
    n = len(pv)
    order = np.argsort(pv)
    q_sorted = pv[order] * n / np.arange(1, n + 1)
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_ok = np.empty(n)
    q_ok[order] = np.clip(q_sorted, 0, 1)
    q[ok] = q_ok
    return q


def pearson_ci(r: float, n: int) -> tuple[float, float]:
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1:
        return np.nan, np.nan
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    se = 1.0 / np.sqrt(n - 3)
    return float(np.tanh(z - ZCRIT * se)), float(np.tanh(z + ZCRIT * se))


def spearman_ci(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    n = len(x)
    rhos = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        rhos[i] = stats.spearmanr(x[idx], y[idx]).statistic
    lo, hi = np.nanpercentile(rhos, [2.5, 97.5])
    return float(lo), float(hi)


def corr_pair(x: pd.Series, y: pd.Series, rng: np.random.Generator) -> dict:
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    xv = pair["x"].to_numpy(float)
    yv = pair["y"].to_numpy(float)
    n = len(pair)
    out = {
        "n": n,
        "pearson_r": np.nan,
        "pearson_ci_low": np.nan,
        "pearson_ci_high": np.nan,
        "pearson_p": np.nan,
        "spearman_rho": np.nan,
        "spearman_ci_low": np.nan,
        "spearman_ci_high": np.nan,
        "spearman_p": np.nan,
    }
    if n < 5 or np.std(xv) == 0 or np.std(yv) == 0:
        return out
    pr = stats.pearsonr(xv, yv)
    sr = stats.spearmanr(xv, yv)
    r = float(pr.statistic)
    rho = float(sr.statistic)
    plo, phi = pearson_ci(r, n)
    slo, shi = spearman_ci(xv, yv, rng)
    out.update(
        {
            "pearson_r": r,
            "pearson_ci_low": plo,
            "pearson_ci_high": phi,
            "pearson_p": float(pr.pvalue),
            "spearman_rho": rho,
            "spearman_ci_low": slo,
            "spearman_ci_high": shi,
            "spearman_p": float(sr.pvalue),
        }
    )
    return out


def add_fdr(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["pearson_q"] = bh_qvalues(out["pearson_p"].to_numpy())
    out["spearman_q"] = bh_qvalues(out["spearman_p"].to_numpy())
    return out


def round_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in [
        "pearson_r",
        "pearson_ci_low",
        "pearson_ci_high",
        "spearman_rho",
        "spearman_ci_low",
        "spearman_ci_high",
    ]:
        out[col] = out[col].map(lambda v: None if pd.isna(v) else round(float(v), 4))
    for col in ["pearson_p", "spearman_p", "pearson_q", "spearman_q"]:
        out[col] = out[col].map(lambda v: None if pd.isna(v) else round(float(v), 4))
    return out


def load_net10(scores_path: Path, defs_path: Path) -> tuple[pd.DataFrame, list[tuple[int, str]]]:
    s = pd.read_csv(scores_path)
    defs = json.loads(defs_path.read_text(encoding="utf-8"))
    names = [(int(d["dimension_id"]), d["name"]) for d in defs]
    return s, names


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Model-dimension vs semantic-S correlations")
    p.add_argument("--models-dir", type=Path, default=HERE / "output")
    p.add_argument("--out", type=Path, default=HERE / "output" / "correlation")
    p.add_argument(
        "--net10",
        type=Path,
        default=ROOT / "78计算城市世界模型维度分值" / "output" / "city_semantic_scores_S.csv",
    )
    p.add_argument(
        "--net10-dims",
        type=Path,
        default=ROOT / "6主题到世界模型维度的映射" / "world_model_dimensions.json",
    )
    p.add_argument("--skip-net10", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    models_dir = args.models_dir
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    oxford = pd.read_csv(models_dir / "oxford" / "city_vs_official.csv")
    kearney = pd.read_csv(models_dir / "kearney" / "city_vs_official.csv")
    gcim = pd.read_csv(models_dir / "gcim" / "city_vs_official.csv")
    gawc_path = models_dir / "gawc" / "city_vs_official.csv"
    gawc = pd.read_csv(gawc_path) if gawc_path.exists() else None

    oxford["x_overall"] = 1001 - pd.to_numeric(oxford["official_overall_rank"], errors="coerce")
    kearney["x_overall"] = 159 - pd.to_numeric(kearney["official_overall_rank"], errors="coerce")
    gcim["x_overall"] = 10 - pd.to_numeric(gcim["gcim_ordinal"], errors="coerce")
    if gawc is not None:
        gawc["x_overall"] = 13 - pd.to_numeric(gawc["gawc_class_ordinal"], errors="coerce")

    matched = []

    for did, en, zh, col in OXFORD_DIMS:
        x = 1001 - pd.to_numeric(oxford[col], errors="coerce")
        y = oxford[f"S_{did}"]
        rec = {
            "model": "oxford",
            "model_label": "Oxford Economics GCI 2025",
            "dimension_id": did,
            "dimension_en": en,
            "dimension_zh": zh,
            "x_variable": f"inverted official {col} (1001-rank)",
            "x_type": "official_dimension",
            "y_variable": f"S_{did} network semantic share",
        }
        rec.update(corr_pair(x, y, rng))
        matched.append(rec)

    for did, en, zh in KEARNEY_DIMS:
        rec = {
            "model": "kearney",
            "model_label": "Kearney GCI 2025",
            "dimension_id": did,
            "dimension_en": en,
            "dimension_zh": zh,
            "x_variable": "inverted GCI 2025 rank (159-rank); no official dim score",
            "x_type": "official_overall_proxy",
            "y_variable": f"S_{did} network semantic share",
        }
        rec.update(corr_pair(kearney["x_overall"], kearney[f"S_{did}"], rng))
        matched.append(rec)

    for did, en, zh in GCIM_DIMS:
        rec = {
            "model": "gcim",
            "model_label": "GCIM Mid 2025",
            "dimension_id": did,
            "dimension_en": en,
            "dimension_zh": zh,
            "x_variable": "inverted rating ordinal (10-ordinal); no official dim score",
            "x_type": "official_overall_proxy",
            "y_variable": f"S_{did} network semantic share",
        }
        rec.update(corr_pair(gcim["x_overall"], gcim[f"S_{did}"], rng))
        matched.append(rec)

    if gawc is not None:
        for did, en, zh in GAWC_DIMS:
            rec = {
                "model": "gawc",
                "model_label": "GaWC 2024",
                "dimension_id": did,
                "dimension_en": en,
                "dimension_zh": zh,
                "x_variable": "inverted class ordinal (13-ordinal); no GNC dim score",
                "x_type": "official_overall_proxy",
                "y_variable": f"S_{did} network semantic share",
            }
            rec.update(corr_pair(gawc["x_overall"], gawc[f"S_{did}"], rng))
            matched.append(rec)

    matched_df = add_fdr(pd.DataFrame(matched))
    matched_df.to_csv(out_dir / "model_dimension_vs_semantic_S.csv", index=False, encoding="utf-8-sig")
    round_table(matched_df).to_csv(out_dir / "model_dimension_vs_semantic_S_rounded.csv", index=False, encoding="utf-8-sig")

    if not args.skip_net10:
        net10, net_names = load_net10(args.net10, args.net10_dims)
        net_rows = []
        official = {
            "oxford": ("Oxford Economics GCI 2025", oxford[["city_name", "x_overall"]]),
            "kearney": ("Kearney GCI 2025", kearney[["city_name", "x_overall"]]),
            "gcim": ("GCIM Mid 2025", gcim[["city_name", "x_overall"]]),
        }
        if gawc is not None:
            official["gawc"] = ("GaWC 2024", gawc[["city_name", "x_overall"]])
        for mid, (label, off) in official.items():
            merged = net10.merge(off, on="city_name", how="inner")
            for kid, kname in net_names:
                rec = {
                    "model": mid,
                    "model_label": label,
                    "network_dimension_id": kid,
                    "network_dimension_en": kname,
                    "x_variable": "inverted official overall / class",
                    "y_variable": f"original network S_{kid}",
                }
                rec.update(corr_pair(merged["x_overall"], merged[f"S_{kid}"], rng))
                net_rows.append(rec)
        net_df = add_fdr(pd.DataFrame(net_rows))
        net_df.to_csv(out_dir / "network10_vs_model_overall.csv", index=False, encoding="utf-8-sig")
        round_table(net_df).to_csv(out_dir / "network10_vs_model_overall_rounded.csv", index=False, encoding="utf-8-sig")

        ox_cross = []
        oxm = oxford.merge(
            net10.rename(columns={f"S_{i}": f"net_S_{i}" for i in range(1, 11)}),
            on="city_name",
            how="inner",
        )
        for did, en, zh, col in OXFORD_DIMS:
            x = 1001 - pd.to_numeric(oxm[col], errors="coerce")
            for kid, kname in net_names:
                rec = {
                    "oxford_dimension_id": did,
                    "oxford_dimension_en": en,
                    "oxford_dimension_zh": zh,
                    "network_dimension_id": kid,
                    "network_dimension_en": kname,
                    "x_variable": f"inverted official {col}",
                    "y_variable": f"original network S_{kid}",
                }
                rec.update(corr_pair(x, oxm[f"net_S_{kid}"], rng))
                ox_cross.append(rec)
        ox_cross_df = add_fdr(pd.DataFrame(ox_cross))
        ox_cross_df.to_csv(out_dir / "oxford_official_dims_vs_network10.csv", index=False, encoding="utf-8-sig")
        round_table(ox_cross_df).to_csv(out_dir / "oxford_official_dims_vs_network10_rounded.csv", index=False, encoding="utf-8-sig")

    show = round_table(matched_df)
    cols = [
        "model",
        "dimension_zh",
        "x_type",
        "n",
        "pearson_r",
        "pearson_ci_low",
        "pearson_ci_high",
        "pearson_p",
        "pearson_q",
        "spearman_rho",
        "spearman_ci_low",
        "spearman_ci_high",
        "spearman_p",
        "spearman_q",
    ]
    print(show[cols].to_string(index=False))
    print(f"\n写出 {out_dir}")


if __name__ == "__main__":
    main()
