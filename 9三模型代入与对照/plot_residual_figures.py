# -*- coding: utf-8 -*-
"""Publication figures for residual_z: heatmap, pairwise scatters, sign-pattern counts."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from scipy import stats

HERE = Path(__file__).resolve().parent
DEFAULT_REG = HERE / "output" / "regression"
DEFAULT_FIG = DEFAULT_REG / "figures"
MODELS = ["Oxford", "Kearney", "GCIM"]
FILES = {
    "Oxford": "oxford_residuals.csv",
    "Kearney": "kearney_residuals.csv",
    "GCIM": "gcim_residuals.csv",
}
Z_STAR = 1.96
# ColorBrewer RdBu (colorblind-safer diverging): red = semantic above expected
CMAP = colors.LinearSegmentedColormap.from_list(
    "residual_div",
    ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"],
    N=256,
)
POS_COLOR = "#b2182b"
NEG_COLOR = "#2166ac"


def _setup_style() -> None:
    arial = Path(r"C:\Windows\Fonts\arial.ttf")
    if arial.exists():
        font_manager.fontManager.addfont(str(arial))
        plt.rcParams["font.family"] = "Arial"
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "axes.unicode_minus": True,
        }
    )


def load_z_matrix(reg: Path) -> pd.DataFrame:
    frames = []
    for label, fname in FILES.items():
        df = pd.read_csv(reg / fname)[["city_name", "residual_z"]].rename(columns={"residual_z": label})
        frames.append(df)
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on="city_name", how="outer")
    out = out.set_index("city_name")[MODELS]
    out["mean_z"] = out[MODELS].mean(axis=1)
    out["pattern"] = out[MODELS].apply(lambda r: "".join("+" if v > 0 else "−" for v in r), axis=1)
    return out.sort_values("mean_z", ascending=False)


def z_mark(z: float) -> str:
    star = "*" if abs(z) >= Z_STAR else ""
    if z >= Z_STAR:
        core = "+++"
    elif z >= 1.0:
        core = "++"
    elif z > 0:
        core = "+"
    elif z <= -Z_STAR:
        core = "−−−"
    elif z <= -1.0:
        core = "−−"
    elif z < 0:
        core = "−"
    else:
        core = "0"
    return core + star


def save(fig: plt.Figure, stem: str, fig_dir: Path, stem_suffix: str = "", tag: str = "") -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    if tag:
        fig.text(0.01, 0.002, tag, fontsize=5.5, color="#666666", ha="left", va="bottom")
    out = stem + stem_suffix
    fig.savefig(fig_dir / f"{out}.pdf")
    fig.savefig(fig_dir / f"{out}.png", dpi=600)
    plt.close(fig)


def draw_heatmap(ax: plt.Axes, mat: pd.DataFrame, footnote: bool = True) -> None:
    z = mat[MODELS].to_numpy(dtype=float)
    vmax = max(2.6, float(np.nanmax(np.abs(z))))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.imshow(z, aspect="auto", cmap=CMAP, norm=norm, interpolation="nearest")
    ax.set_xticks(range(3), MODELS)
    ax.set_yticks(range(len(mat)), list(mat.index))
    ax.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, length=0)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(mat), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.4)
    ax.tick_params(which="minor", length=0)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            v = z[i, j]
            mark = z_mark(v)
            txt_color = "white" if abs(v) >= 1.35 else "#1a1a1a"
            weight = "bold" if abs(v) >= Z_STAR else "normal"
            ax.text(j, i, mark, ha="center", va="center", fontsize=5.5, color=txt_color, fontweight=weight)
    for i, pat in enumerate(mat["pattern"]):
        ax.text(2.62, i, pat, ha="left", va="center", fontsize=5.5, color="#333333", clip_on=False)
    ax.set_xlim(-0.5, 2.5)
    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.12)
    cbar.set_label(r"residual $z$", rotation=90)
    cbar.ax.tick_params(labelsize=6.5, width=0.6, length=2.5)
    ax.set_ylabel("City")
    ax.spines[:].set_visible(False)
    if footnote:
        ax.text(
            0.0,
            -0.018,
            "+  0 < |z| < 1;   ++  1 ≤ |z| < 1.96;   +++  |z| ≥ 1.96 marked *.\n"
            "Red: semantic score above expected; blue: below.  Right-hand codes: Oxford, Kearney, GCIM.",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=5.5,
            color="#333333",
        )


def draw_scatter(ax: plt.Axes, mat: pd.DataFrame, xcol: str, ycol: str) -> None:
    x = mat[xcol].to_numpy()
    y = mat[ycol].to_numpy()
    ax.axhline(0, color="#666666", lw=0.7, ls="--", zorder=0)
    ax.axvline(0, color="#666666", lw=0.7, ls="--", zorder=0)
    ax.scatter(x, y, s=18, c="#4d4d4d", edgecolors="white", linewidths=0.3, zorder=2)
    sig = (np.abs(x) >= Z_STAR) | (np.abs(y) >= Z_STAR)
    if sig.any():
        ax.scatter(x[sig], y[sig], s=22, c="#b2182b", edgecolors="white", linewidths=0.3, zorder=3)
    lim = max(2.8, float(np.max(np.abs(np.concatenate([x, y])))) * 1.08)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{xcol} residual $z$")
    ax.set_ylabel(f"{ycol} residual $z$")
    rho, p = stats.spearmanr(x, y)
    ax.text(
        0.04,
        0.96,
        rf"$\rho$ = {rho:.2f}" + "\n" + (rf"$p$ = {p:.3f}" if p >= 0.001 else r"$p$ < 0.001"),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=6.5,
        linespacing=1.25,
    )


def pattern_order() -> list[str]:
    signs = ["+", "−"]
    return [a + b + c for a in signs for b in signs for c in signs]


def draw_bars(ax: plt.Axes, mat: pd.DataFrame) -> pd.DataFrame:
    order = pattern_order()
    counts = mat["pattern"].value_counts().reindex(order).fillna(0).astype(int)
    n_plus = [p.count("+") for p in order]
    bar_colors = [{0: "#2166ac", 1: "#67a9cf", 2: "#ef8a62", 3: "#b2182b"}[k] for k in n_plus]
    ax.bar(range(8), counts.to_numpy(), color=bar_colors, width=0.72, edgecolor="white", linewidth=0.4)
    ax.set_xticks(range(8), order)
    ax.set_ylabel("Number of cities")
    ax.set_xlabel("Residual sign pattern (Oxford, Kearney, GCIM)")
    ax.set_ylim(0, max(int(counts.max()) + 2, 5))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i, n in enumerate(counts.to_numpy()):
        ax.text(i, n + 0.25, str(int(n)), ha="center", va="bottom", fontsize=7)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#dddddd", lw=0.5)
    return counts.rename("n").rename_axis("pattern").reset_index()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--reg", type=Path, default=DEFAULT_REG)
    p.add_argument("--fig", type=Path, default=DEFAULT_FIG)
    p.add_argument("--stem-suffix", type=str, default="")
    p.add_argument("--tag", type=str, default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _setup_style()
    mat = load_z_matrix(args.reg)
    mat.to_csv(args.reg / "residual_z_matrix.csv", encoding="utf-8-sig")
    kw = {"fig_dir": args.fig, "stem_suffix": args.stem_suffix, "tag": args.tag}

    # (a)
    fig_a, ax_a = plt.subplots(figsize=(3.7, 10.6))
    draw_heatmap(ax_a, mat)
    ax_a.text(-0.22, 1.02, "a", transform=ax_a.transAxes, fontsize=11, fontweight="bold", va="bottom")
    fig_a.subplots_adjust(left=0.30, right=0.78, top=0.96, bottom=0.06)
    save(fig_a, "fig_a_heatmap_residual_z", **kw)

    # (b)
    fig_b, axes_b = plt.subplots(1, 3, figsize=(7.2, 2.45))
    pairs = [("Oxford", "Kearney"), ("Oxford", "GCIM"), ("Kearney", "GCIM")]
    for ax, (xc, yc) in zip(axes_b, pairs):
        draw_scatter(ax, mat, xc, yc)
    fig_b.text(0.01, 0.98, "b", fontsize=11, fontweight="bold", va="top")
    fig_b.tight_layout(w_pad=1.2)
    save(fig_b, "fig_b_residual_z_scatter", **kw)

    # (c)
    fig_c, ax_c = plt.subplots(figsize=(4.4, 2.6))
    counts = draw_bars(ax_c, mat)
    ax_c.text(-0.12, 1.08, "c", transform=ax_c.transAxes, fontsize=11, fontweight="bold")
    fig_c.tight_layout()
    save(fig_c, "fig_c_sign_pattern_counts", **kw)
    counts.to_csv(args.reg / "sign_pattern_counts.csv", index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(7.4, 11.6))
    gs = GridSpec(
        4,
        3,
        figure=fig,
        height_ratios=[3.6, 1.05, 1.05, 1.05],
        hspace=0.38,
        wspace=0.42,
        left=0.22,
        right=0.88,
        top=0.98,
        bottom=0.05,
    )
    ax_h = fig.add_subplot(gs[0, :])
    draw_heatmap(ax_h, mat, footnote=False)
    ax_h.text(-0.18, 1.02, "a", transform=ax_h.transAxes, fontsize=11, fontweight="bold")
    ax_b1 = fig.add_subplot(gs[1, 0])
    ax_b2 = fig.add_subplot(gs[1, 1])
    ax_b3 = fig.add_subplot(gs[1, 2])
    for ax, (xc, yc) in zip((ax_b1, ax_b2, ax_b3), pairs):
        draw_scatter(ax, mat, xc, yc)
    ax_b1.text(-0.28, 1.12, "b", transform=ax_b1.transAxes, fontsize=11, fontweight="bold")
    ax_c2 = fig.add_subplot(gs[2:, :])
    draw_bars(ax_c2, mat)
    ax_c2.text(-0.10, 1.08, "c", transform=ax_c2.transAxes, fontsize=11, fontweight="bold")
    save(fig, "fig_abc_residual_z", **kw)

    print(f"cities={len(mat)}  |z|>=1.96 cells={(np.abs(mat[MODELS].to_numpy()) >= Z_STAR).sum()}")
    print(counts.to_string(index=False))
    print(f"figures -> {args.fig}")


if __name__ == "__main__":
    main()
