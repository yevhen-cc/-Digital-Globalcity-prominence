# -*- coding: utf-8 -*-
"""Visualize HDBSCAN grid selection for unit_ctx_enlocal_tr_v1.

36 configs: min_cluster_size=15..100 step 5 × {eom, leaf}.
Highlights winner mcs20_eom (K=68). Read-only over the bertopic run artifacts.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

PIPE = Path(__file__).resolve().parents[1]
RUN = PIPE / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1"
TABLE = RUN / "model_selection_table.csv"
BEST = RUN / "best_params.json"
OUT = RUN / "figures" / "selection_sweep"

TNR = "Times New Roman"
FONT_DIR = Path(r"C:\Windows\Fonts")
# Okabe–Ito
EOM_C = "#0072B2"
LEAF_C = "#E69F00"
BEST_C = "#D55E00"
SECOND_C = "#009E73"

WINNER = "mcs20_eom"
RUNNER_UP = "mcs25_eom"


def fp(size: float, bold: bool = False) -> FontProperties:
    name = "timesbd.ttf" if bold else "times.ttf"
    path = FONT_DIR / name
    if path.exists():
        return FontProperties(fname=str(path), size=size)
    return FontProperties(family=TNR, size=size, weight="bold" if bold else "normal")


def _style() -> None:
    for fname in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        path = FONT_DIR / fname
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [TNR, "Times"],
            "mathtext.fontset": "stix",
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.labelweight": "bold",
            "axes.titlesize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "axes.linewidth": 1.4,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.unicode_minus": True,
        }
    )


def _apply_fonts(ax, title_size: float = 13) -> None:
    if ax.get_title():
        ax.title.set_fontproperties(fp(title_size, True))
    if ax.xaxis.label.get_text():
        ax.xaxis.label.set_fontproperties(fp(13, True))
    if ax.yaxis.label.get_text():
        ax.yaxis.label.set_fontproperties(fp(13, True))
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontproperties(fp(11))


def _series(df: pd.DataFrame, method: str) -> pd.DataFrame:
    sub = df[df["cluster_selection_method"] == method].sort_values("min_cluster_size")
    return sub


def _plot_metric(
    ax,
    eom: pd.DataFrame,
    leaf: pd.DataFrame,
    ycol: str,
    ylabel: str,
    title: str,
    *,
    y_as_pct: bool = False,
) -> None:
    ye = eom[ycol].astype(float) * (100.0 if y_as_pct else 1.0)
    yl = leaf[ycol].astype(float) * (100.0 if y_as_pct else 1.0)
    ax.plot(eom["min_cluster_size"], ye, "-o", color=EOM_C, ms=4.5, lw=1.6, label="eom", zorder=3)
    ax.plot(leaf["min_cluster_size"], yl, "-s", color=LEAF_C, ms=4.5, lw=1.6, label="leaf", zorder=3)
    # highlight winner on this panel if column present in eom row mcs=20
    win = eom[eom["run_name"] == WINNER]
    if len(win):
        yw = float(win.iloc[0][ycol]) * (100.0 if y_as_pct else 1.0)
        ax.scatter(
            [int(win.iloc[0]["min_cluster_size"])],
            [yw],
            s=90,
            marker="*",
            color=BEST_C,
            zorder=5,
            edgecolors="black",
            linewidths=0.6,
        )
    ax.set_title(title, pad=6)
    ax.set_xlabel("min_cluster_size")
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(15, 101, 10))
    ax.grid(True, axis="both", alpha=0.25, lw=0.7)
    ax.set_axisbelow(True)


def main() -> None:
    _style()
    if not TABLE.exists():
        raise FileNotFoundError(f"missing selection table: {TABLE}")

    df = pd.read_csv(TABLE)
    assert len(df) == 36, f"expected 36 rows, got {len(df)}"
    eom = _series(df, "eom")
    leaf = _series(df, "leaf")
    ranked = df.sort_values("selection_score", ascending=False).reset_index(drop=True)
    best = ranked.iloc[0]
    second = ranked.iloc[1]
    assert best["run_name"] == WINNER, best["run_name"]

    fig = plt.figure(figsize=(11.5, 9.2), constrained_layout=False)
    gs = GridSpec(
        3,
        2,
        figure=fig,
        height_ratios=[1.35, 1.0, 1.0],
        hspace=0.42,
        wspace=0.28,
        left=0.09,
        right=0.97,
        top=0.90,
        bottom=0.05,
    )

    # --- main panel: selection_score ---
    ax0 = fig.add_subplot(gs[0, :])
    ax0.plot(
        eom["min_cluster_size"],
        eom["selection_score"],
        "-o",
        color=EOM_C,
        ms=5.5,
        lw=2.0,
        label="eom",
        zorder=3,
    )
    ax0.plot(
        leaf["min_cluster_size"],
        leaf["selection_score"],
        "-s",
        color=LEAF_C,
        ms=5.5,
        lw=2.0,
        label="leaf",
        zorder=3,
    )
    ax0.scatter(
        [int(best["min_cluster_size"])],
        [float(best["selection_score"])],
        s=180,
        marker="*",
        color=BEST_C,
        zorder=6,
        edgecolors="black",
        linewidths=0.7,
        label=f"winner {WINNER} (K={int(best['n_topics'])})",
    )
    ax0.scatter(
        [int(second["min_cluster_size"])],
        [float(second["selection_score"])],
        s=70,
        marker="D",
        color=SECOND_C,
        zorder=5,
        edgecolors="black",
        linewidths=0.5,
        label=f"2nd {second['run_name']} (K={int(second['n_topics'])})",
    )
    # Keep winner label inside the main axes (not above the spine / into the title).
    ax0.annotate(
        f"{WINNER}\nscore={float(best['selection_score']):.4f}, K={int(best['n_topics'])}",
        xy=(int(best["min_cluster_size"]), float(best["selection_score"])),
        xycoords="data",
        xytext=(0.22, 0.78),
        textcoords="axes fraction",
        fontproperties=fp(11),
        color=BEST_C,
        arrowprops=dict(arrowstyle="->", color=BEST_C, lw=1.2),
        ha="left",
        va="top",
        annotation_clip=True,
        clip_on=True,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
    )
    ax0.set_title(
        "HDBSCAN selection score (36 configs; no target K)",
        pad=8,
    )
    ax0.set_xlabel("min_cluster_size")
    ax0.set_ylabel("selection_score")
    ax0.set_xticks(range(15, 101, 5))
    ax0.set_xlim(12, 103)
    ax0.grid(True, axis="both", alpha=0.25, lw=0.7)
    ax0.set_axisbelow(True)
    leg = ax0.legend(loc="lower right", frameon=True, fancybox=False, edgecolor="#333333")
    for t in leg.get_texts():
        t.set_fontproperties(fp(10))

    # --- sub panels ---
    ax_k = fig.add_subplot(gs[1, 0])
    ax_out = fig.add_subplot(gs[1, 1])
    ax_sil = fig.add_subplot(gs[2, 0])
    ax_dbcv = fig.add_subplot(gs[2, 1])

    _plot_metric(ax_k, eom, leaf, "n_topics", "K (n_topics)", "Topic count K")
    _plot_metric(
        ax_out,
        eom,
        leaf,
        "outlier_ratio",
        "outlier ratio (%)",
        "Outlier ratio",
        y_as_pct=True,
    )
    _plot_metric(
        ax_sil,
        eom,
        leaf,
        "silhouette_sbert_cosine",
        "silhouette (SBERT)",
        "Silhouette (SBERT cosine)",
    )
    _plot_metric(ax_dbcv, eom, leaf, "dbcv_umap", "DBCV (UMAP)", "DBCV (UMAP)")

    for ax in (ax_k, ax_out, ax_sil, ax_dbcv):
        ax.legend(
            handles=[
                Line2D([0], [0], color=EOM_C, marker="o", lw=1.5, label="eom"),
                Line2D([0], [0], color=LEAF_C, marker="s", lw=1.5, label="leaf"),
            ],
            loc="best",
            frameon=True,
            fancybox=False,
            edgecolor="#333333",
            fontsize=9,
        )

    for ax in (ax0, ax_k, ax_out, ax_sil, ax_dbcv):
        _apply_fonts(ax)

    fig.suptitle(
        "HDBSCAN grid sweep → winner mcs20_eom (K=68)  |  "
        "score = 2·sil + 1.5·(1−outlier) + DBCV − 0.5·min(cv,3) − mega − extreme_K",
        fontproperties=fp(12, True),
        y=0.965,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "fig_hdbscan_selection_sweep"
    fig.savefig(stem.with_suffix(".pdf"), dpi=300)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.png')}")
    print(f"wrote {stem.with_suffix('.pdf')}")
    print(
        f"winner: {best['run_name']} score={best['selection_score']:.4f} K={int(best['n_topics'])}"
    )
    print(
        f"2nd:    {second['run_name']} score={second['selection_score']:.4f} "
        f"K={int(second['n_topics'])}"
    )


if __name__ == "__main__":
    main()
