# -*- coding: utf-8 -*-
"""2x2: conventional GCI rank vs NY-anchored digital Visibility.

High conventional = official rank at or better than the 50-city median.
High digital = Visibility' at or above the median.
Does not overwrite Fig.1–3.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Patch
from scipy import stats

PIPE = Path(__file__).resolve().parents[1]
VIZ = PIPE / "output" / "pipeline" / "runs" / "unit_ctx_enlocal_tr_down_relabel_v1" / "viz_main_noexcl_ny_v2"
OFFICIAL = VIZ / "three_models" / "kearney" / "city_vs_official.csv"
VIS = VIZ / "visibility_anchored_ny" / "city_visibility.csv"
OUT_FIG = VIZ / "figures"
OUT_TAB = VIZ / "tables"

TNR = "Times New Roman"
FONT_DIR = Path(r"C:\Windows\Fonts")

Q_COLOR = {
    "HH": "#0072B2",
    "HL": "#E69F00",
    "LH": "#009E73",
    "LL": "#999999",
}
Q_LABEL = {
    "HH": "High conventional + high digital",
    "HL": "High conventional + low digital",
    "LH": "Low conventional + high digital",
    "LL": "Low conventional + low digital",
}
# Always label off-diagonals; on-diagonals keep exemplars to avoid collisions.
LABEL = {
    "New York": (8, 8),
    "London": (-52, 10),
    "Paris": (8, 8),
    "Tokyo": (8, -12),
    "Madrid": (8, -22),
    "Barcelona": (-64, 8),
    "Dubai": (10, 10),
    "Singapore": (8, -14),
    "Chicago": (-58, -2),
    "Hong Kong": (8, 8),
    "Seoul": (8, 8),
    "Brussels": (-10, 12),
    "Vienna": (8, -12),
    "Rome": (-36, -12),
    "Atlanta": (8, 10),
    "Seattle": (8, 10),
    "Lima": (8, -12),
    "Charlotte": (-18, 10),
    "Phoenix": (8, -14),
    "Lagos": (10, 10),
    "Cairo": (8, 10),
    "Geneva": (8, 10),
    "Tel Aviv": (-52, -12),
    "Budapest": (8, 10),
    "Abu Dhabi": (8, 10),
}


def fp(size: float, bold: bool = False) -> FontProperties:
    name = "timesbd.ttf" if bold else "times.ttf"
    return FontProperties(fname=str(FONT_DIR / name), size=size)


def _style() -> None:
    for fname in ("times.ttf", "timesbd.ttf", "timesi.ttf"):
        path = FONT_DIR / fname
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [TNR, "Times"],
            "mathtext.fontset": "stix",
            "font.size": 16,
            "axes.linewidth": 1.8,
            "xtick.major.width": 1.8,
            "ytick.major.width": 1.8,
            "xtick.major.size": 6.5,
            "ytick.major.size": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.unicode_minus": True,
        }
    )


def assign_quadrants(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    med_r = float(out["official_overall_rank"].median())
    med_v = float(out["visibility_normalized"].median())
    out["high_conventional"] = out["official_overall_rank"] <= med_r
    out["high_digital"] = out["visibility_normalized"] >= med_v
    out["quadrant"] = np.select(
        [
            out["high_conventional"] & out["high_digital"],
            out["high_conventional"] & ~out["high_digital"],
            ~out["high_conventional"] & out["high_digital"],
        ],
        ["HH", "HL", "LH"],
        default="LL",
    )
    out["median_rank"] = med_r
    out["median_visibility"] = med_v
    return out


def main() -> None:
    _style()
    off = pd.read_csv(OFFICIAL)[["city_id", "city_name", "official_overall_rank"]]
    vis = pd.read_csv(VIS)[["city_id", "visibility_normalized", "visibility_raw"]]
    df = assign_quadrants(off.merge(vis, on="city_id"))
    if len(df) != 50:
        raise SystemExit(f"expected 50 cities, got {len(df)}")

    rho, p = stats.spearmanr(df["official_overall_rank"], df["visibility_normalized"])
    med_r = float(df["median_rank"].iloc[0])
    med_v = float(df["median_visibility"].iloc[0])

    tab = df[
        [
            "city_id",
            "city_name",
            "official_overall_rank",
            "visibility_raw",
            "visibility_normalized",
            "high_conventional",
            "high_digital",
            "quadrant",
        ]
    ].copy()
    tab["quadrant_label"] = tab["quadrant"].map(Q_LABEL)
    tab = tab.sort_values(["quadrant", "official_overall_rank", "city_name"])
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_TAB / "quadrant_conventional_vs_digital.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(11.0, 8.4))
    x = df["official_overall_rank"].to_numpy(float)
    y = df["visibility_normalized"].to_numpy(float)
    cols = df["quadrant"].map(Q_COLOR).tolist()
    ax.scatter(x, y, s=100, c=cols, edgecolors="white", linewidths=0.95, zorder=4)

    stroke = [patheffects.withStroke(linewidth=3.0, foreground="white")]
    for rec in df.itertuples(index=False):
        off = LABEL.get(str(rec.city_name))
        if off is None:
            continue
        ax.annotate(
            str(rec.city_name),
            (rec.official_overall_rank, rec.visibility_normalized),
            textcoords="offset points",
            xytext=off,
            fontproperties=fp(11, True),
            color="#111111",
            path_effects=stroke,
            zorder=5,
            clip_on=False,
            annotation_clip=False,
        )

    ax.axvline(med_r, color="#555555", lw=1.15, ls=(0, (4, 3)), zorder=2)
    ax.axhline(med_v, color="#555555", lw=1.15, ls=(0, (4, 3)), zorder=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    ax.set_xlim(xmin - 6.0, xmax + 7.0)
    ax.set_ylim(ymin - 0.055, ymax + 0.10)
    ax.invert_xaxis()

    ax.set_xlabel("Kearney GCI 2025 rank (1 = highest)", fontproperties=fp(18, True), labelpad=8)
    ax.set_ylabel("Digital prominence (NY-anchored Visibility')", fontproperties=fp(18, True), labelpad=8)
    ax.set_title("Conventional rank × digital prominence", fontproperties=fp(20, True), pad=10)
    ax.tick_params(axis="both", labelsize=14, width=1.8, length=6.5)
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_fontproperties(fp(14))

    sign = "−" if rho < 0 else ""
    ax.text(
        0.28,
        0.62,
        f"n = 50\nSpearman ρ = {sign}{abs(rho):.2f}\np < 0.001" if p < 0.001 else f"n = 50\nSpearman ρ = {sign}{abs(rho):.2f}\np = {p:.3f}",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontproperties=fp(13),
        linespacing=1.35,
        bbox={"facecolor": "white", "edgecolor": "#dddddd", "lw": 0.6, "boxstyle": "round,pad=0.30"},
        zorder=6,
    )

    handles = [
        Patch(facecolor=Q_COLOR[q], edgecolor="white", label=f"{q}  n={(df.quadrant == q).sum()}")
        for q in ("HH", "HL", "LH", "LL")
    ]
    leg = ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.78),
        frameon=True,
        prop=fp(11),
        handlelength=0.9,
        borderpad=0.45,
    )
    leg.get_frame().set_linewidth(0.6)
    leg.get_frame().set_edgecolor("#dddddd")

    OUT_FIG.mkdir(parents=True, exist_ok=True)
    stem = OUT_FIG / "fig_quadrant_conventional_vs_digital"
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".pdf"), dpi=300)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.png')}")
    print(f"wrote {OUT_TAB / 'quadrant_conventional_vs_digital.csv'}")
    print("counts", df["quadrant"].value_counts().to_dict())
    print("median_rank", med_r, "median_vis", round(med_v, 4), "rho", round(rho, 3), "p", p)


if __name__ == "__main__":
    main()
