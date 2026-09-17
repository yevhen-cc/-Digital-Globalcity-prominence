# -*- coding: utf-8 -*-
"""Fig. 1 panels as separate figures.

A: overall semantic score vs official rank (three models).
B: dimension-level Spearman forest (95% CI).

Styling follows K-Dense scientific-visualization principles
(Okabe–Ito, Times New Roman, Type-42 PDF, large bold axis labels).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from scipy import stats

PIPE = Path(__file__).resolve().parents[1]
RUN = PIPE / "output" / "pipeline" / "runs" / "unit_ctx_enlocal_tr_down_relabel_v1"
# Default: main viz root (no exclusion + NY visibility pipeline). Override via CLI.
VIZ_MAIN = RUN / "viz_main_noexcl_ny_v2"
MODELS_DIR = VIZ_MAIN / "three_models"
CORR = VIZ_MAIN / "correlation" / "model_dimension_vs_semantic_S.csv"
OUT = VIZ_MAIN / "figures"
SCATTERS: list[dict] = []

TNR = "Times New Roman"
FONT_DIR = Path(r"C:\Windows\Fonts")
A4_W = 210 / 25.4
A4_H = 297 / 25.4
COLOR = "#0072B2"
LINE = "#000000"
LABEL_CITIES = {
    "Lagos": (10, 12),
    "Dubai": (0, 16),
    "London": (-72, 14),
}


def fp(size: float, bold: bool = False) -> FontProperties:
    name = "timesbd.ttf" if bold else "times.ttf"
    return FontProperties(fname=str(FONT_DIR / name), size=size)

MODEL_ORDER = ["oxford", "kearney", "gcim"]
MODEL_FOREST_TITLE = {
    "oxford": "Oxford Economics GCI",
    "kearney": "Kearney GCI 2025",
    "gcim": "GCIM",
}


def _build_scatters(models_dir: Path) -> list[dict]:
    return [
        {
            "id": "oxford",
            "title": "Oxford Economics GCI",
            "csv": models_dir / "oxford" / "city_vs_official.csv",
            "x": "official_overall_rank",
            "xlabel": "Official rank (1 = highest)",
        },
        {
            "id": "kearney",
            "title": "Kearney GCI 2025",
            "csv": models_dir / "kearney" / "city_vs_official.csv",
            "x": "official_overall_rank",
            "xlabel": "Official rank (1 = highest)",
        },
        {
            "id": "gcim",
            "title": "GCIM",
            "csv": models_dir / "gcim" / "city_vs_official.csv",
            "x": "official_overall_rank",
            "xlabel": "Official rank (1 = highest)",
        },
    ]


def _style() -> None:
    fonts = Path(r"C:\Windows\Fonts")
    for fname in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        path = fonts / fname
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [TNR, "Times"],
            "mathtext.fontset": "stix",
            "mathtext.rm": TNR,
            "mathtext.it": TNR + ":italic",
            "mathtext.bf": TNR + ":bold",
            "font.size": 16,
            "axes.labelsize": 20,
            "axes.labelweight": "bold",
            "axes.titlesize": 20,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 16,
            "axes.linewidth": 1.8,
            "xtick.major.width": 1.8,
            "ytick.major.width": 1.8,
            "xtick.major.size": 6.5,
            "ytick.major.size": 6.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.unicode_minus": True,
        }
    )


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def fmt_rho(r: float) -> str:
    sign = "−" if r < 0 else ""
    return f"{sign}{abs(r):.2f}"


def _axis_labels(ax, xlabel: str, ylabel: str | None) -> None:
    ax.set_xlabel(xlabel, fontproperties=fp(20, True), labelpad=10)
    if ylabel:
        ax.set_ylabel(ylabel, fontproperties=fp(20, True), labelpad=8)
    ax.tick_params(axis="both", labelsize=16, width=1.8, length=6.5)
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_fontproperties(fp(16))


def save_fig(fig, stem: Path) -> None:
    fig.canvas.draw()
    for ax in fig.axes:
        ax.title.set_fontproperties(fp(20, True))
        if ax.xaxis.label.get_text():
            ax.xaxis.label.set_fontproperties(fp(20, True))
        if ax.yaxis.label.get_text():
            ax.yaxis.label.set_fontproperties(fp(20, True))
        for t in ax.get_xticklabels():
            t.set_fontproperties(fp(16))
            t.set_horizontalalignment("center")
        for t in ax.get_yticklabels():
            t.set_fontproperties(fp(15) if "\n" in (t.get_text() or "") else fp(16))
            t.set_horizontalalignment("right")
            t.set_verticalalignment("center")
            t.set_clip_on(False)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), dpi=300)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.png')}")


def draw_scatter(ax, spec: dict, ylabel: str | None) -> None:
    df = pd.read_csv(spec["csv"])
    xcol, ycol = spec["x"], "overall_S"
    sub = df.dropna(subset=[xcol, ycol]).copy()
    x = sub[xcol].to_numpy(dtype=float)
    y = sub[ycol].to_numpy(dtype=float)
    names = sub["city_name"].astype(str).tolist()
    n = len(sub)

    rho, p = stats.spearmanr(sub["pred_rank_S"], x)
    slope, intercept, *_ = stats.linregress(x, y)
    xx = np.linspace(x.min(), x.max(), 80)

    ax.scatter(x, y, s=120, c=COLOR, edgecolors="white", linewidths=1.0, zorder=3)
    ax.plot(xx, intercept + slope * xx, color=LINE, lw=2.4, zorder=2)
    ax.set_title(spec["title"], fontproperties=fp(21, True), pad=10)
    _axis_labels(ax, spec["xlabel"], ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ypad = 0.16 * (y.max() - y.min() or 0.01)
    ax.set_ylim(y.min() - ypad, y.max() + ypad)
    xmin, xmax = float(x.min()), float(x.max())
    xpad = 0.07 * (xmax - xmin or 1.0)
    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.invert_xaxis()

    stroke = [patheffects.withStroke(linewidth=3.4, foreground="white")]
    name_to_xy = {nm: (xi, yi) for nm, xi, yi in zip(names, x, y)}
    for lab, off in LABEL_CITIES.items():
        if lab not in name_to_xy:
            continue
        xi, yi = name_to_xy[lab]
        ax.annotate(
            lab,
            (xi, yi),
            textcoords="offset points",
            xytext=off,
            fontsize=15,
            color="#111111",
            fontproperties=fp(15, True),
            path_effects=stroke,
            zorder=4,
            clip_on=False,
            annotation_clip=False,
        )

    box = f"n = {n}\nSpearman ρ = {fmt_rho(float(rho))}\np = {fmt_p(float(p))}"
    ax.text(
        0.04,
        0.05,
        box,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=15,
        fontproperties=fp(15),
        linespacing=1.45,
        bbox={"facecolor": "white", "edgecolor": "#dddddd", "lw": 0.6, "boxstyle": "round,pad=0.30"},
        zorder=5,
    )


def _dim_label(name: str) -> str:
    if name == "Cultural + Technological":
        return "Cultural +\nTechnological"
    return name


def draw_forest_panel(ax, axr, sub: pd.DataFrame, model_id: str) -> None:
    sub = sub.sort_values("dimension_id", ascending=True).reset_index(drop=True)
    n = len(sub)
    ys = np.arange(n - 1, -1, -1, dtype=float)
    y_top = n + 0.42
    y_bot = -0.70

    ax.axvline(0, color="#888888", lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.set_xlim(-0.82, 0.72)
    ax.set_ylim(y_bot, y_top)
    ax.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])

    for y, rec in zip(ys, sub.itertuples(index=False)):
        est = float(rec.spearman_rho)
        lo = float(rec.spearman_ci_low)
        hi = float(rec.spearman_ci_high)
        excludes0 = (lo > 0) or (hi < 0)
        ax.plot([lo, hi], [y, y], color=COLOR, lw=3.2, solid_capstyle="butt", zorder=2)
        ax.plot([lo, lo], [y - 0.12, y + 0.12], color=COLOR, lw=3.2, zorder=2)
        ax.plot([hi, hi], [y - 0.12, y + 0.12], color=COLOR, lw=3.2, zorder=2)
        ax.scatter(
            [est],
            [y],
            s=150 if excludes0 else 125,
            marker="o",
            facecolors=COLOR if excludes0 else "white",
            edgecolors=COLOR,
            linewidths=2.0,
            zorder=3,
        )

    dim_labels = [_dim_label(str(s)) for s in sub["dimension_en"]]
    ax.set_yticks(ys)
    ax.set_yticklabels(dim_labels, fontproperties=fp(15), linespacing=1.12)
    ax.set_title("")
    ax.text(
        0.0,
        1.045,
        MODEL_FOREST_TITLE[model_id],
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontproperties=fp(18, True),
        clip_on=False,
    )
    ax.set_xlabel("Spearman ρ", fontproperties=fp(18, True), labelpad=8)
    ax.tick_params(axis="x", labelsize=15, width=1.6, length=6.0, pad=6)
    ax.tick_params(axis="y", labelsize=15, width=1.6, length=0, pad=8)
    for t in ax.get_xticklabels():
        t.set_fontproperties(fp(15))
        t.set_horizontalalignment("center")
    for t in ax.get_yticklabels():
        t.set_fontproperties(fp(15))
        t.set_horizontalalignment("right")
        t.set_verticalalignment("center")
        t.set_clip_on(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    axr.set_xlim(0, 1)
    axr.set_ylim(y_bot, y_top)
    axr.axis("off")
    header_y = n + 0.12
    axr.text(0.28, header_y, "ρ", ha="center", va="center", fontproperties=fp(16, True), clip_on=False)
    axr.text(0.78, header_y, "p", ha="center", va="center", fontproperties=fp(16, True), clip_on=False)
    for y, rec in zip(ys, sub.itertuples(index=False)):
        est = float(rec.spearman_rho)
        p = float(rec.spearman_p)
        lo = float(rec.spearman_ci_low)
        hi = float(rec.spearman_ci_high)
        excludes0 = (lo > 0) or (hi < 0)
        color = "#111111" if excludes0 else "#444444"
        fp_val = fp(15, True) if excludes0 else fp(15)
        axr.text(0.28, y, fmt_rho(est), ha="center", va="center", color=color, fontproperties=fp_val)
        axr.text(0.78, y, fmt_p(p), ha="center", va="center", color=color, fontproperties=fp_val)


def fig_a_scatters() -> None:
    fig = plt.figure(figsize=(A4_W, A4_H))
    gs = GridSpec(3, 1, figure=fig, hspace=0.40, left=0.18, right=0.93, top=0.965, bottom=0.10)
    for i, spec in enumerate(SCATTERS):
        ax = fig.add_subplot(gs[i])
        draw_scatter(ax, spec, ylabel="Overall semantic score")
    save_fig(fig, OUT / "fig1a_overall_score_vs_official_rank")


def fig_b_forest() -> None:
    forest = pd.read_csv(CORR)
    forest = forest[forest["model"].isin(MODEL_ORDER)].copy()
    fig = plt.figure(figsize=(A4_W, A4_H))
    outer = GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[5.0, 5.0, 4.4],
        hspace=0.50,
        left=0.38,
        right=0.935,
        top=0.942,
        bottom=0.150,
    )
    for i, mid in enumerate(MODEL_ORDER):
        inner = outer[i].subgridspec(1, 2, width_ratios=[4.6, 1.85], wspace=0.14)
        ax = fig.add_subplot(inner[0])
        axr = fig.add_subplot(inner[1])
        draw_forest_panel(ax, axr, forest[forest["model"] == mid], mid)

    legend = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=COLOR,
            markerfacecolor=COLOR,
            lw=0,
            markersize=12,
            label="95% CI excludes 0",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color=COLOR,
            markerfacecolor="white",
            markeredgecolor=COLOR,
            lw=0,
            markersize=12,
            label="95% CI includes 0",
        ),
    ]
    fig.legend(
        handles=legend,
        loc="lower center",
        frameon=False,
        ncol=2,
        bbox_to_anchor=(0.62, 0.016),
        columnspacing=1.8,
        handletextpad=0.45,
        prop=fp(16),
    )
    save_fig(fig, OUT / "fig1b_dimension_spearman_forest")


def main() -> None:
    global MODELS_DIR, CORR, OUT, SCATTERS
    ap = argparse.ArgumentParser(description="Fig.1 semantic vs official")
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--corr", type=Path, default=CORR)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    MODELS_DIR = args.models_dir
    CORR = args.corr
    OUT = args.out_dir
    SCATTERS = _build_scatters(MODELS_DIR)

    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_a_scatters()
    fig_b_forest()


if __name__ == "__main__":
    main()
