# -*- coding: utf-8 -*-
"""Forest plots: Spearman ρ and Pearson r with 95% CI; estimate and p on the right."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DEFAULT_SRC = HERE / "output" / "correlation" / "model_dimension_vs_semantic_S.csv"
DEFAULT_FIG = HERE / "output" / "correlation" / "figures"

MODEL_ORDER = ["oxford", "kearney", "gcim"]
MODEL_TITLE = {
    "oxford": "Oxford Economics Global Cities Index",
    "kearney": "Kearney Global Cities Index 2025",
    "gcim": "Global City Importance Model",
}
COLOR = "#2166ac"

SPECS = {
    "spearman": {
        "est": "spearman_rho",
        "lo": "spearman_ci_low",
        "hi": "spearman_ci_high",
        "p": "spearman_p",
        "scale_label": r"Spearman $\rho$",
        "est_header": r"$\rho$",
        "stem": "fig_spearman_forest",
        "panel": "a",
        "xlim": (-0.80, 0.70),
    },
    "pearson": {
        "est": "pearson_r",
        "lo": "pearson_ci_low",
        "hi": "pearson_ci_high",
        "p": "pearson_p",
        "scale_label": r"Pearson $r$",
        "est_header": r"$r$",
        "stem": "fig_pearson_forest",
        "panel": "b",
        "xlim": (-0.80, 0.70),
    },
}


def _setup_style() -> None:
    arial = Path(r"C:\Windows\Fonts\arial.ttf")
    if arial.exists():
        font_manager.fontManager.addfont(str(arial))
        plt.rcParams["font.family"] = "Arial"
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 11,
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.major.size": 4.0,
            "ytick.major.size": 0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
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


def draw_panel(ax, axr, sub: pd.DataFrame, spec: dict, model_id: str) -> None:
    sub = sub.sort_values("dimension_id", ascending=True).reset_index(drop=True)
    n = len(sub)
    ys = np.arange(n - 1, -1, -1, dtype=float)
    ymax = n - 0.22

    ax.axvline(0, color="#888888", lw=1.0, ls="--", zorder=0)
    ax.set_xlim(*spec["xlim"])
    ax.set_ylim(-0.70, ymax)
    ax.set_xticks([-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6])

    for y, rec in zip(ys, sub.itertuples(index=False)):
        est = float(getattr(rec, spec["est"]))
        lo = float(getattr(rec, spec["lo"]))
        hi = float(getattr(rec, spec["hi"]))
        excludes0 = (lo > 0) or (hi < 0)
        ax.plot([lo, hi], [y, y], color=COLOR, lw=1.8, solid_capstyle="butt", zorder=2)
        ax.plot([lo, lo], [y - 0.14, y + 0.14], color=COLOR, lw=1.8, zorder=2)
        ax.plot([hi, hi], [y - 0.14, y + 0.14], color=COLOR, lw=1.8, zorder=2)
        ax.scatter(
            [est],
            [y],
            s=52 if excludes0 else 44,
            marker="o",
            facecolors=COLOR if excludes0 else "white",
            edgecolors=COLOR,
            linewidths=1.4,
            zorder=3,
        )

    ax.set_yticks(ys, list(sub["dimension_en"]))
    ax.tick_params(axis="y", pad=8)
    ax.set_xlabel(MODEL_TITLE[model_id], fontsize=13, fontweight="bold", labelpad=8)
    ax.set_ylabel("Dimension")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.xaxis.grid(True, color="#e6e6e6", lw=0.7)
    ax.set_axisbelow(True)

    axr.set_xlim(0, 1)
    axr.set_ylim(-0.70, ymax)
    axr.axis("off")
    axr.text(0.28, ymax - 0.02, spec["est_header"], ha="center", va="bottom", fontsize=12, fontweight="bold")
    axr.text(0.78, ymax - 0.02, r"$p$", ha="center", va="bottom", fontsize=12, fontweight="bold")
    for y, rec in zip(ys, sub.itertuples(index=False)):
        est = float(getattr(rec, spec["est"]))
        p = float(getattr(rec, spec["p"]))
        lo = float(getattr(rec, spec["lo"]))
        hi = float(getattr(rec, spec["hi"]))
        excludes0 = (lo > 0) or (hi < 0)
        weight = "bold" if excludes0 else "normal"
        color = "#111111" if excludes0 else "#444444"
        axr.text(0.28, y, fmt_rho(est), ha="center", va="center", fontsize=12, color=color, fontweight=weight)
        axr.text(0.78, y, fmt_p(p), ha="center", va="center", fontsize=12, color=color, fontweight=weight)


def draw_one(raw: pd.DataFrame, spec: dict, fig_dir: Path, stem_suffix: str, tag: str) -> None:
    fig = plt.figure(figsize=(11.0, 12.4))
    outer = GridSpec(3, 1, figure=fig, height_ratios=[5, 5, 4], hspace=0.42, left=0.24, right=0.88, top=0.93, bottom=0.08)
    axes_forest = []
    for i, mid in enumerate(MODEL_ORDER):
        inner = outer[i].subgridspec(1, 2, width_ratios=[5.4, 1.05], wspace=0.04)
        ax = fig.add_subplot(inner[0])
        axr = fig.add_subplot(inner[1])
        sub = raw[raw["model"] == mid]
        draw_panel(ax, axr, sub, spec, mid)
        axes_forest.append(ax)

    fig.suptitle(spec["scale_label"] + r"  (95% CI)", fontsize=15, fontweight="bold", y=0.975)
    axes_forest[0].text(-0.32, 1.08, spec["panel"], transform=axes_forest[0].transAxes, fontsize=16, fontweight="bold", va="bottom")

    legend = [
        Line2D([0], [0], marker="o", color=COLOR, markerfacecolor=COLOR, lw=0, markersize=8.5, label="95% CI excludes 0"),
        Line2D([0], [0], marker="o", color=COLOR, markerfacecolor="white", markeredgecolor=COLOR, lw=0, markersize=8.5, label="95% CI includes 0"),
    ]
    fig.legend(handles=legend, loc="lower center", frameon=False, ncol=2, bbox_to_anchor=(0.52, -0.005), columnspacing=1.8, handletextpad=0.45)
    if tag:
        fig.text(0.01, 0.002, tag, fontsize=7, color="#666666", ha="left", va="bottom")

    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = spec["stem"] + stem_suffix
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(fig_dir / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"wrote {fig_dir / (stem + '.pdf')}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=DEFAULT_SRC)
    p.add_argument("--fig", type=Path, default=DEFAULT_FIG)
    p.add_argument("--stem-suffix", type=str, default="")
    p.add_argument("--tag", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _setup_style()
    raw = pd.read_csv(args.src)
    raw = raw[raw["model"].isin(MODEL_ORDER)].copy()
    for spec in SPECS.values():
        draw_one(raw, spec, args.fig, args.stem_suffix, args.tag)


if __name__ == "__main__":
    main()
