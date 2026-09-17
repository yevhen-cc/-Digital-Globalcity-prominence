# -*- coding: utf-8 -*-
"""
Y = 数字语义得分 overall_S
X = 世界模型地位代理（官方名次取反，越大=世界城市地位越强）
残差 e = Y - Ŷ：正=网页语义高于该模型预期，负=低于预期。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent


def ols_with_residuals(y: pd.Series, x: pd.Series) -> tuple[pd.DataFrame, dict]:
    mask = y.notna() & x.notna()
    idx = y.index[mask]
    yv = y[mask].to_numpy(dtype=float)
    xv = x[mask].to_numpy(dtype=float)
    n = len(yv)
    X = np.column_stack([np.ones(n), xv])
    beta, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
    intercept, slope = float(beta[0]), float(beta[1])
    yhat = X @ beta
    resid = yv - yhat
    sst = float(np.sum((yv - yv.mean()) ** 2))
    sse = float(np.sum(resid**2))
    r2 = 1.0 - sse / sst if sst > 0 else np.nan
    df_resid = n - 2
    sigma2 = sse / df_resid if df_resid > 0 else np.nan
    xtx_inv = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(xtx_inv) * sigma2)
    t_int, t_slope = float(beta[0] / se[0]), float(beta[1] / se[1])
    p_int = float(2 * stats.t.sf(abs(t_int), df_resid))
    p_slope = float(2 * stats.t.sf(abs(t_slope), df_resid))
    resid_std = resid / np.std(resid, ddof=1) if np.std(resid, ddof=1) > 0 else resid
    city_df = pd.DataFrame(
        {
            "Y_semantic": yv,
            "X_world_score": xv,
            "Y_hat": yhat,
            "residual": resid,
            "residual_z": resid_std,
            "residual_sign": np.where(resid > 0, "positive_semantic_above_expected", "negative_semantic_below_expected"),
        },
        index=idx,
    )
    summary = {
        "n": n,
        "intercept": round(intercept, 8),
        "slope": round(slope, 8),
        "slope_se": round(float(se[1]), 8),
        "slope_t": round(t_slope, 4),
        "slope_p": round(p_slope, 4),
        "intercept_p": round(p_int, 4),
        "r2": round(r2, 4),
        "residual_sd": round(float(np.std(resid, ddof=1)), 8),
    }
    return city_df, summary


def attach_city_names(base: pd.DataFrame, city_df: pd.DataFrame) -> pd.DataFrame:
    out = base.loc[city_df.index, ["city_id", "city_name"]].copy()
    return pd.concat([out, city_df], axis=1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OLS residuals: semantic Y vs inverted official rank")
    p.add_argument("--models-dir", type=Path, default=HERE / "output")
    p.add_argument("--out", type=Path, default=HERE / "output" / "regression")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    models_dir = args.models_dir
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        {
            "id": "oxford",
            "label": "Oxford Economics GCI 2025",
            "path": models_dir / "oxford" / "city_vs_official.csv",
            "y": "overall_S",
            "rank": "official_overall_rank",
            "n_universe": 1000,
            "x_note": "X=1001-牛津官方名次（1000城；名次越小地位越强，取反后作得分）",
        },
        {
            "id": "kearney",
            "label": "Kearney GCI 2025",
            "path": models_dir / "kearney" / "city_vs_official.csv",
            "y": "overall_S",
            "rank": "official_overall_rank",
            "n_universe": 158,
            "x_note": "X=159-GCI2025名次（158城；公开材料无0–100总分）",
        },
        {
            "id": "gcim",
            "label": "GCIM Mid 2025",
            "path": models_dir / "gcim" / "city_vs_official.csv",
            "y": "overall_S",
            "rank": "gcim_ordinal",
            "n_universe": 9,
            "x_note": "X=10-评级序（1-S=1…3-B=9；原始数值分不公开，前150序号对3-B多缺失）",
        },
    ]

    summaries = []
    long_rows = []

    for spec in specs:
        df = pd.read_csv(spec["path"])
        y = pd.to_numeric(df[spec["y"]], errors="coerce")
        rank = pd.to_numeric(df[spec["rank"]], errors="coerce")
        x = spec["n_universe"] + 1 - rank
        city_df, summary = ols_with_residuals(y, x)
        out = attach_city_names(df, city_df)
        out.insert(2, "official_rank_or_ordinal", rank.loc[out.index].to_numpy())
        extra_cols = []
        if spec["id"] == "gcim" and "gcim_rating" in df.columns:
            out.insert(3, "gcim_rating", df.loc[out.index, "gcim_rating"].to_numpy())
        out = out.sort_values("residual", ascending=False)
        out.to_csv(out_dir / f"{spec['id']}_residuals.csv", index=False, encoding="utf-8-sig")
        summary.update({"model": spec["id"], "model_label": spec["label"], "x_note": spec["x_note"], "y_col": spec["y"]})
        summaries.append(summary)
        tmp = out.copy()
        tmp.insert(0, "model", spec["id"])
        long_rows.append(tmp)
        print(
            f"{spec['id']}: n={summary['n']}  R2={summary['r2']}  "
            f"slope={summary['slope']} p={summary['slope_p']}  "
            f"top +resid {out.iloc[0]['city_name']}  "
            f"top -resid {out.iloc[-1]['city_name']}"
        )

    gawc_path = models_dir / "gawc" / "city_vs_official.csv"
    if gawc_path.exists():
        df = pd.read_csv(gawc_path)
        y = pd.to_numeric(df["aps_core_S"], errors="coerce")
        rank = pd.to_numeric(df["gawc_class_ordinal"], errors="coerce")
        x = 13 - rank
        city_df, summary = ols_with_residuals(y, x)
        out = attach_city_names(df, city_df)
        out.insert(2, "official_rank_or_ordinal", rank.loc[out.index].to_numpy())
        out.insert(3, "gawc_class", df.loc[out.index, "gawc_class"].to_numpy())
        out = out.sort_values("residual", ascending=False)
        out.to_csv(out_dir / "gawc_residuals.csv", index=False, encoding="utf-8-sig")
        summary.update(
            {
                "model": "gawc",
                "model_label": "GaWC 2024（补充：Y用APS核心分，因等权overall_S恒为0.2）",
                "x_note": "X=13-等级序（Alpha++=1→X=12）；官网无GNC数值分",
                "y_col": "aps_core_S",
            }
        )
        summaries.append(summary)
        tmp = out.copy()
        tmp.insert(0, "model", "gawc")
        long_rows.append(tmp)
        print(
            f"gawc: n={summary['n']}  R2={summary['r2']}  slope={summary['slope']} p={summary['slope_p']}"
        )

    pd.DataFrame(summaries).to_csv(out_dir / "ols_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(long_rows, ignore_index=True).to_csv(out_dir / "residuals_all_long.csv", index=False, encoding="utf-8-sig")
    print(f"写出 {out_dir}")


if __name__ == "__main__":
    main()
