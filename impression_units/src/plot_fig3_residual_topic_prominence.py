# -*- coding: utf-8 -*-
"""Fig. 3: residual polarity reflects different forms of urban prominence.

Panels
------
A. Topic enrichment for positive vs negative residual cities (all 68 topics).
B. Top 12 most distinguishing topics (|Cohen's d|).
C. Semantic entropy H vs mean absolute standardized residual D_c
   (city-profile heatmap is still written as fig3c_city_semantic_profiles).

City split (documented rule)
----------------------------
- residual_z = standardized residual from Y = overall_S ~ X (inverted official rank).
- Grouping uses mean_z across Oxford / Kearney / GCIM from residual_z_matrix.csv.
- Positive cities: mean_z > 0  (web-semantic above model-expected).
- Negative cities: mean_z < 0  (web-semantic below model-expected).
- Cities with mean_z == 0 would be excluded (none in this 50-city set).

Enrichment
----------
For each topic k, compare city TopicScores between positive and negative groups:
  delta = mean(pos) - mean(neg)
  Cohen's d (pooled SD)
  two-sided Mann–Whitney U p-value
Panel A ranks by delta; Panel B selects top N by |d|.

Panel C
-------
Scatter of Shannon entropy H_c vs D_c = mean |z_{c,m}| over available
Oxford / Kearney / GCIM (not |mean_z|, which cancels mixed-sign cities).
Reports Spearman ρ, bootstrap 95% CI, P, n=50.
The representative-city heatmap is still written separately.

Styling matches Fig. 1/2: Times New Roman, bold axes, ColorBrewer RdBu,
Type-42 PDF, A4-friendly widths.
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, font_manager, patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import GridSpec
from scipy import stats

PIPE = Path(__file__).resolve().parents[1]
RUN = PIPE / "output" / "pipeline" / "runs" / "unit_ctx_enlocal_tr_down_relabel_v1"
VIZ_MAIN = RUN / "viz_main_noexcl_ny_v2"
REG = VIZ_MAIN / "regression"
SCORE = RUN / "03_city_topic_scores" / "city_topic_score_matrix.csv"
NAMED = PIPE / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1" / "topics_named_modobj.csv"
OUT = VIZ_MAIN / "figures"
TAB = VIZ_MAIN / "tables"

TNR = "Times New Roman"
FONT_DIR = Path(r"C:\Windows\Fonts")
A4_W = 210 / 25.4
A4_H = 297 / 25.4

POS_C = "#b2182b"  # ColorBrewer RdBu red = positive residual / above expected
NEG_C = "#2166ac"  # blue = negative residual / below expected
ZERO_C = "#888888"
CMAP = colors.LinearSegmentedColormap.from_list(
    "topic_seq",
    ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#084594"],
    N=256,
)

TOP_N = 12
# Representative cities for Panel C heatmap (order = display order)
PROFILE_CITIES = ["Dubai", "Lagos", "Stockholm", "Paris", "Cairo", "Rome"]
WRAP = 28
Z_BENCH = ("Oxford", "Kearney", "GCIM")
N_BOOT = 5000
BOOT_SEED = 20260817
DIVERGENCE_LABELS = {
    "Munich": (8, 10),
    "New York": (8, -14),
    "Geneva": (10, -16),
    "Cairo": (16, 8),
    "Rome": (-70, 12),
    "Istanbul": (8, -14),
    "Lagos": (8, 12),
    "Dubai": (-58, 10),
    "Stockholm": (-88, -14),
}


def fp(size: float, bold: bool = False) -> FontProperties:
    name = "timesbd.ttf" if bold else "times.ttf"
    return FontProperties(fname=str(FONT_DIR / name), size=size)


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
            "mathtext.rm": TNR,
            "mathtext.it": TNR + ":italic",
            "mathtext.bf": TNR + ":bold",
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.labelweight": "bold",
            "axes.titlesize": 16,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "axes.linewidth": 1.6,
            "xtick.major.width": 1.6,
            "ytick.major.width": 1.6,
            "xtick.major.size": 5.5,
            "ytick.major.size": 5.5,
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


def wrap_label(s: str, width: int = WRAP) -> str:
    return "\n".join(textwrap.wrap(str(s), width=width, break_long_words=False) or [str(s)])


def shannon(X: np.ndarray) -> np.ndarray:
    p = np.clip(X, 0, None)
    row = p.sum(axis=1, keepdims=True)
    p = np.divide(p, row, out=np.zeros_like(p), where=row > 0)
    logp = np.zeros_like(p)
    np.log(p, out=logp, where=p > 0)
    return -np.sum(p * logp, axis=1)


def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "—"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def fmt_rho(r: float) -> str:
    sign = "−" if r < 0 else ""
    return f"{sign}{abs(r):.2f}"


_LABEL_DIRS = np.array(
    [
        [1.0, 0.35],
        [-1.0, 0.35],
        [1.0, -0.45],
        [-1.0, -0.45],
        [0.25, 1.0],
        [0.25, -1.0],
        [1.15, 0.95],
        [-1.15, 0.95],
        [1.15, -1.0],
        [-1.15, -1.0],
        [1.45, 0.0],
        [-1.45, 0.0],
        [0.7, 0.9],
        [-0.7, 0.9],
        [0.7, -0.95],
        [-0.7, -0.95],
    ],
    dtype=float,
)


def annotate_all_cities(
    ax,
    names: list[str],
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    fontproperties,
    stroke_lw: float = 2.6,
    mag: float = 10.0,
) -> None:
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    n = len(names)
    off = np.zeros((n, 2), dtype=float)
    for i in range(n):
        off[i] = _LABEL_DIRS[i % len(_LABEL_DIRS)] * mag
    texts = []
    for i, name in enumerate(names):
        texts.append(
            ax.annotate(
                name,
                (float(xs[i]), float(ys[i])),
                textcoords="offset points",
                xytext=(float(off[i, 0]), float(off[i, 1])),
                fontproperties=fontproperties,
                color="#111111",
                ha="center",
                va="center",
                zorder=4,
                clip_on=False,
                annotation_clip=False,
                path_effects=[patheffects.withStroke(linewidth=stroke_lw, foreground="white")],
            )
        )
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    max_abs = 28.0
    for _ in range(45):
        bbs = [t.get_window_extent(renderer=renderer) for t in texts]
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                if not bbs[i].overlaps(bbs[j]):
                    continue
                cix = bbs[i].x0 + bbs[i].width / 2.0
                ciy = bbs[i].y0 + bbs[i].height / 2.0
                cjx = bbs[j].x0 + bbs[j].width / 2.0
                cjy = bbs[j].y0 + bbs[j].height / 2.0
                vx, vy = cix - cjx, ciy - cjy
                if vx == 0 and vy == 0:
                    vx, vy = 1.0, 0.35
                norm = (vx * vx + vy * vy) ** 0.5
                step = 2.8
                vx, vy = vx / norm * step, vy / norm * step
                off[i, 0] += vx
                off[i, 1] += vy
                off[j, 0] -= vx
                off[j, 1] -= vy
                moved = True
        if not moved:
            break
        off = np.clip(off, -max_abs, max_abs)
        for i, t in enumerate(texts):
            t.set_position((float(off[i, 0]), float(off[i, 1])))
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()


def spearman_rho_ci(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    rho, p = stats.spearmanr(x, y)
    n = len(x)
    rng = np.random.default_rng(BOOT_SEED)
    rhos = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        rhos[i] = float(stats.spearmanr(x[idx], y[idx])[0])
    lo, hi = np.nanpercentile(rhos, [2.5, 97.5])
    return float(rho), float(p), float(lo), float(hi)


def city_divergence(z: pd.DataFrame) -> pd.DataFrame:
    abs_z = z.loc[:, list(Z_BENCH)].apply(pd.to_numeric, errors="coerce").abs()
    out = z[["city_name"]].copy()
    out["D_c"] = abs_z.mean(axis=1, skipna=True)
    out["n_benchmarks"] = abs_z.notna().sum(axis=1).astype(int)
    out["mean_z"] = pd.to_numeric(z["mean_z"], errors="coerce")
    out["abs_mean_z"] = out["mean_z"].abs()
    for col in Z_BENCH:
        out[col] = pd.to_numeric(z[col], errors="coerce")
    return out


def short_label(s: str, maxlen: int = 34) -> str:
    s = str(s)
    return s if len(s) <= maxlen else s[: maxlen - 1] + "…"


# Compact heatmap tick labels (single-line for 90° ticks; avoid neighbor collisions)
HEAT_TICK: dict[str, str] = {
    "Gothic Architecture and Heritage": "Gothic Architecture",
    "Medieval Castle": "Medieval Castle",
    "Environmental Sustainability": "Env. Sustainability",
    "Affordable Housing": "Affordable Housing",
    "Modern Skyscrapers": "Modern Skyscrapers",
    "Municipal Services": "Municipal Services",
    "Industrial Center": "Industrial Center",
    "Climate and Weather": "Climate & Weather",
    "Financial Centers": "Financial Centers",
    "Quiet Streets": "Quiet Streets",
    "Trendy Cafes": "Trendy Cafes",
    "Baroque Architecture": "Baroque Architecture",
}


def heat_tick_label(s: str) -> str:
    s = str(s)
    return HEAT_TICK.get(s, s)


def save_fig(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), dpi=300)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.png')}")


def load_enrichment() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    z = pd.read_csv(REG / "residual_z_matrix.csv")
    mat = pd.read_csv(SCORE)
    named = pd.read_csv(NAMED)
    labels = named.set_index("topic_id")["label"].astype(str).to_dict()

    topic_cols = [c for c in mat.columns if c.startswith("topic_")]
    df = mat.merge(z[["city_name", "mean_z", "pattern", "Oxford", "Kearney", "GCIM"]], on="city_name")
    pos = df[df["mean_z"] > 0].copy()
    neg = df[df["mean_z"] < 0].copy()
    if pos.empty or neg.empty:
        raise SystemExit("empty positive or negative residual group")

    rows = []
    for col in topic_cols:
        tid = int(col.split("_")[1])
        a = pos[col].to_numpy(dtype=float)
        b = neg[col].to_numpy(dtype=float)
        delta = float(a.mean() - b.mean())
        var_p = a.var(ddof=1)
        var_n = b.var(ddof=1)
        pooled = np.sqrt(((len(a) - 1) * var_p + (len(b) - 1) * var_n) / (len(a) + len(b) - 2))
        d = float(delta / pooled) if pooled > 0 else 0.0
        _u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append(
            {
                "topic_id": tid,
                "label": labels.get(tid, f"topic_{tid}"),
                "col": col,
                "mean_pos": float(a.mean()),
                "mean_neg": float(b.mean()),
                "delta": delta,
                "cohen_d": d,
                "abs_d": abs(d),
                "mw_p": float(p),
            }
        )
    enr = pd.DataFrame(rows).sort_values("delta", ascending=False).reset_index(drop=True)
    meta = {
        "n_pos": int(len(pos)),
        "n_neg": int(len(neg)),
        "pos_cities": sorted(pos["city_name"].tolist()),
        "neg_cities": sorted(neg["city_name"].tolist()),
        "city_z": z.set_index("city_name"),
        "matrix": df,
    }
    return enr, df, meta


def fig_a_enrichment(enr: pd.DataFrame, meta: dict) -> None:
    """All 68 topics as diverging horizontal bars (delta mean TopicScore)."""
    plot = enr.sort_values("delta", ascending=True).reset_index(drop=True)
    n = len(plot)
    ys = np.arange(n, dtype=float)
    vals = plot["delta"].to_numpy(dtype=float)
    bar_colors = [POS_C if v >= 0 else NEG_C for v in vals]

    fig = plt.figure(figsize=(A4_W, A4_H * 0.95))
    ax = fig.add_axes([0.44, 0.075, 0.50, 0.87])
    ax.axvline(0, color=ZERO_C, lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.barh(ys, vals, height=0.78, color=bar_colors, edgecolor="none", zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([short_label(x, 38) for x in plot["label"]], fontproperties=fp(8))
    ax.set_xlabel(
        "Mean TopicScore difference  (positive − negative residual cities)",
        fontproperties=fp(11, True),
        labelpad=8,
    )
    ax.set_title(
        f"A. Topic enrichment by residual polarity  (n+={meta['n_pos']}, n−={meta['n_neg']})",
        fontproperties=fp(13, True),
        loc="left",
        pad=8,
    )
    ax.tick_params(axis="x", labelsize=10, width=1.4, length=5)
    ax.tick_params(axis="y", length=0, pad=2)
    for t in ax.get_xticklabels():
        t.set_fontproperties(fp(10))
    for t in ax.get_yticklabels():
        t.set_fontproperties(fp(8))
        t.set_clip_on(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    xmax = max(0.025, float(np.nanmax(np.abs(vals))) * 1.12)
    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(-0.8, n - 0.2)
    fig.text(
        0.44,
        0.018,
        "Red: higher in positive-residual cities · Blue: higher in negative-residual cities",
        fontproperties=fp(9),
        color="#333333",
    )
    save_fig(fig, OUT / "fig3a_topic_enrichment_pos_vs_neg")


def fig_b_top_topics(enr: pd.DataFrame) -> pd.DataFrame:
    """Top-N distinguishing topics by |Cohen's d| as labeled lollipop."""
    top = enr.sort_values("abs_d", ascending=False).head(TOP_N).copy()
    top = top.sort_values("cohen_d", ascending=True).reset_index(drop=True)
    n = len(top)
    ys = np.arange(n, dtype=float)
    vals = top["cohen_d"].to_numpy(dtype=float)

    fig = plt.figure(figsize=(A4_W, A4_H * 0.55))
    ax = fig.add_axes([0.40, 0.12, 0.42, 0.78])
    ax.axvline(0, color=ZERO_C, lw=1.2, ls=(0, (4, 3)), zorder=0)
    for y, v, p in zip(ys, vals, top["mw_p"]):
        c = POS_C if v >= 0 else NEG_C
        ax.plot([0, v], [y, y], color=c, lw=2.4, solid_capstyle="butt", zorder=2)
        ax.scatter([v], [y], s=90, color=c, edgecolors="white", linewidths=0.8, zorder=3)
        star = "*" if p < 0.05 else ""
        ax.text(
            v + (0.04 if v >= 0 else -0.04),
            y,
            f"{v:+.2f}{star}",
            ha="left" if v >= 0 else "right",
            va="center",
            fontproperties=fp(10),
            color="#222222",
            clip_on=False,
        )

    ax.set_yticks(ys)
    ax.set_yticklabels([wrap_label(x, 26) for x in top["label"]], fontproperties=fp(11))
    ax.set_xlabel("Cohen's d  (positive − negative)", fontproperties=fp(13, True), labelpad=8)
    ax.set_title(
        f"B. Top {TOP_N} distinguishing topics  (|d| ranking)",
        fontproperties=fp(14, True),
        loc="left",
        pad=10,
    )
    ax.tick_params(axis="x", labelsize=11, width=1.4, length=5)
    ax.tick_params(axis="y", length=0, pad=4)
    for t in ax.get_xticklabels():
        t.set_fontproperties(fp(11))
    for t in ax.get_yticklabels():
        t.set_fontproperties(fp(11))
        t.set_clip_on(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    lim = max(1.55, float(np.nanmax(np.abs(vals))) + 0.35)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.7, n - 0.3)

    # right-side p column
    axr = fig.add_axes([0.84, 0.12, 0.12, 0.78], sharey=ax)
    axr.set_xlim(0, 1)
    axr.axis("off")
    axr.text(0.5, n - 0.15, "p", ha="center", va="bottom", fontproperties=fp(11, True), clip_on=False)
    for y, p in zip(ys, top["mw_p"]):
        txt = "<0.001" if p < 0.001 else f"{p:.3f}"
        axr.text(0.5, y, txt, ha="center", va="center", fontproperties=fp(10), clip_on=False)

    fig.text(
        0.40,
        0.035,
        "* Mann–Whitney U p < 0.05  ·  d > 0: enriched in positive-residual cities",
        fontproperties=fp(9),
        color="#333333",
    )
    save_fig(fig, OUT / "fig3b_top_distinguishing_topics")
    return top


def fig_c_profiles(enr: pd.DataFrame, meta: dict, top: pd.DataFrame) -> None:
    """Heatmap: representative cities × top distinguishing topics."""
    # Order topics by delta (pos-enriched left → neg-enriched right) within the top set
    topics = top.sort_values("delta", ascending=False).reset_index(drop=True)
    cols = topics["col"].tolist()
    # Two-line wrap + 45° ticks keep Times ~12 pt without neighbor collisions
    tlabels = [wrap_label(heat_tick_label(x), 14) for x in topics["label"]]

    mat = meta["matrix"].set_index("city_name")
    z = meta["city_z"]
    cities = [c for c in PROFILE_CITIES if c in mat.index]
    X = mat.loc[cities, cols].to_numpy(dtype=float)

    # row annotations: mean_z and pattern
    row_labs = []
    for c in cities:
        mz = float(z.loc[c, "mean_z"])
        pat = str(z.loc[c, "pattern"]).replace("\u2212", "−")
        row_labs.append(f"{c}\n(mean z={mz:+.2f}, {pat})")

    fig = plt.figure(figsize=(A4_W, A4_H * 0.66))
    ax = fig.add_axes([0.22, 0.36, 0.64, 0.46])
    vmax = max(0.06, float(np.nanpercentile(X, 95)))
    im = ax.imshow(X, aspect="auto", cmap=CMAP, vmin=0.0, vmax=vmax, interpolation="nearest")
    ax.set_xticks(np.arange(len(tlabels)))
    ax.set_xticklabels(
        tlabels,
        rotation=45,
        ha="right",
        va="top",
        rotation_mode="anchor",
        fontproperties=fp(12),
        linespacing=1.05,
    )
    ax.set_yticks(np.arange(len(cities)))
    ax.set_yticklabels(row_labs, fontproperties=fp(10), linespacing=1.15)
    ax.set_title(
        "C. Semantic profiles of representative cities\n(top distinguishing topics)",
        fontproperties=fp(13, True),
        loc="left",
        pad=8,
    )
    for t in ax.get_xticklabels():
        t.set_fontproperties(fp(12))
        t.set_clip_on(False)
    for t in ax.get_yticklabels():
        t.set_fontproperties(fp(10))
        t.set_clip_on(False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    cax = fig.add_axes([0.88, 0.38, 0.025, 0.38])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("TopicScore", fontproperties=fp(11, True), labelpad=8)
    cbar.ax.tick_params(labelsize=10, width=1.2, length=4)
    for t in cbar.ax.get_yticklabels():
        t.set_fontproperties(fp(10))

    fig.text(
        0.22,
        0.025,
        "Cities: strong +z (Dubai, Lagos), strong −z (Stockholm, Paris), mixed-sign (Cairo, Rome).\n"
        "Topics ordered left→right from positive-enriched to negative-enriched.",
        fontproperties=fp(9),
        color="#333333",
        linespacing=1.35,
    )
    save_fig(fig, OUT / "fig3c_city_semantic_profiles")


def fig_c_entropy_vs_divergence(meta: dict) -> pd.DataFrame:
    """C. Semantic entropy H vs mean absolute standardized residual D_c."""
    mat = meta["matrix"].copy()
    topic_cols = [c for c in mat.columns if c.startswith("topic_")]
    H = shannon(mat[topic_cols].to_numpy(dtype=float))
    z = meta["city_z"].reset_index()
    if "city_name" not in z.columns:
        z = z.rename(columns={"index": "city_name"})
    div = city_divergence(z)
    plot = pd.DataFrame({"city_name": mat["city_name"], "H": H}).merge(div, on="city_name")
    plot = plot.dropna(subset=["H", "D_c"]).copy()
    if plot.empty:
        raise SystemExit("no cities with both H and D_c")

    x = plot["H"].to_numpy(dtype=float)
    y = plot["D_c"].to_numpy(dtype=float)
    rho, p, lo, hi = spearman_rho_ci(x, y)
    n = len(plot)
    slope, intercept, *_ = stats.linregress(x, y)
    xx = np.linspace(float(x.min()), float(x.max()), 80)

    fig = plt.figure(figsize=(A4_W, A4_H * 0.78))
    ax = fig.add_axes([0.13, 0.14, 0.82, 0.74])
    pos = plot["mean_z"] > 0
    ax.scatter(
        plot.loc[pos, "H"],
        plot.loc[pos, "D_c"],
        s=64,
        c=POS_C,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
        label=r"mean $z>0$",
    )
    ax.scatter(
        plot.loc[~pos, "H"],
        plot.loc[~pos, "D_c"],
        s=64,
        c=NEG_C,
        edgecolors="white",
        linewidths=0.8,
        zorder=3,
        label=r"mean $z<0$",
    )
    ax.plot(xx, intercept + slope * xx, color="#111111", lw=1.8, zorder=2)
    ax.set_xlabel("Semantic entropy  $H$  (nats)", fontproperties=fp(13, True), labelpad=8)
    ax.set_ylabel(
        r"Mean absolute standardized residual  $D_c$",
        fontproperties=fp(13, True),
        labelpad=8,
    )
    ax.set_title(
        "C. Semantic entropy and divergence magnitude",
        fontproperties=fp(14, True),
        loc="left",
        pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=11, width=1.4, length=5)
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_fontproperties(fp(11))
    xpad = 0.07 * (float(x.max()) - float(x.min()) or 0.1)
    ypad = 0.10 * (float(y.max()) - float(y.min()) or 0.1)
    ax.set_xlim(float(x.min()) - xpad, float(x.max()) + xpad)
    ax.set_ylim(max(0.0, float(y.min()) - ypad), float(y.max()) + ypad)

    annotate_all_cities(
        ax,
        plot["city_name"].astype(str).tolist(),
        x,
        y,
        fontproperties=fp(7.2, True),
        stroke_lw=2.5,
        mag=9.0,
    )

    box = (
        rf"Spearman $\rho$ = {fmt_rho(rho)}" "\n"
        rf"95% CI [{fmt_rho(lo)}, {fmt_rho(hi)}]" "\n"
        f"$P$ = {fmt_p(p)}" "\n"
        f"$n$ = {n}"
    )
    ax.text(
        0.97,
        0.97,
        box,
        transform=ax.transAxes,
        fontproperties=fp(11),
        va="top",
        ha="right",
        color="#222222",
        linespacing=1.4,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 4},
    )
    fig.text(
        0.14,
        0.035,
        r"$D_c=\frac{1}{|M_c|}\sum_{m\in M_c}|z_{c,m}|$"
        r"  ·  red: mean $z>0$;  blue: mean $z<0$"
        r"  ·  not $|\bar{z}_c|$",
        fontproperties=fp(9),
        color="#333333",
    )
    save_fig(fig, OUT / "fig3c_entropy_vs_divergence")

    plot["spearman_rho"] = rho
    plot["spearman_p"] = p
    plot["spearman_ci_low"] = lo
    plot["spearman_ci_high"] = hi
    out = plot.sort_values("D_c", ascending=False)
    TAB.mkdir(parents=True, exist_ok=True)
    path = TAB / "fig3_city_entropy_vs_divergence.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(
        f"Fig.3C H vs D_c: Spearman ρ={rho:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  "
        f"P={p:.4g}  n={n}  wrote {path}"
    )
    return out


def fig_combined(enr: pd.DataFrame, meta: dict, top: pd.DataFrame) -> None:
    """Optional single-page ABC layout (compact)."""
    fig = plt.figure(figsize=(A4_W, A4_H))
    gs = GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[1.35, 1.05, 1.15],
        hspace=0.42,
        left=0.38,
        right=0.92,
        top=0.96,
        bottom=0.16,
    )

    # --- A (subset: show all but smaller) ---
    ax = fig.add_subplot(gs[0])
    plot = enr.sort_values("delta", ascending=True).reset_index(drop=True)
    ys = np.arange(len(plot), dtype=float)
    vals = plot["delta"].to_numpy(dtype=float)
    ax.axvline(0, color=ZERO_C, lw=1.0, ls=(0, (4, 3)), zorder=0)
    ax.barh(ys, vals, height=0.78, color=[POS_C if v >= 0 else NEG_C for v in vals], edgecolor="none")
    ax.set_yticks(ys)
    ax.set_yticklabels([short_label(x, 32) for x in plot["label"]], fontproperties=fp(6.5))
    ax.set_xlabel("Δ mean TopicScore (pos − neg)", fontproperties=fp(10, True))
    ax.set_title(
        f"A. Topic enrichment  (n+={meta['n_pos']}, n−={meta['n_neg']})",
        fontproperties=fp(12, True),
        loc="left",
    )
    ax.tick_params(axis="y", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for t in ax.get_xticklabels():
        t.set_fontproperties(fp(9))
    for t in ax.get_yticklabels():
        t.set_fontproperties(fp(6.5))

    # --- B ---
    ax = fig.add_subplot(gs[1])
    bt = top.sort_values("cohen_d", ascending=True).reset_index(drop=True)
    ys = np.arange(len(bt), dtype=float)
    vals = bt["cohen_d"].to_numpy(dtype=float)
    ax.axvline(0, color=ZERO_C, lw=1.0, ls=(0, (4, 3)), zorder=0)
    for y, v in zip(ys, vals):
        c = POS_C if v >= 0 else NEG_C
        ax.plot([0, v], [y, y], color=c, lw=2.0, zorder=2)
        ax.scatter([v], [y], s=55, color=c, edgecolors="white", linewidths=0.6, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([short_label(x, 30) for x in bt["label"]], fontproperties=fp(9))
    ax.set_xlabel("Cohen's d", fontproperties=fp(10, True))
    ax.set_title(f"B. Top {TOP_N} distinguishing topics", fontproperties=fp(12, True), loc="left")
    ax.tick_params(axis="y", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for t in ax.get_xticklabels():
        t.set_fontproperties(fp(9))
    for t in ax.get_yticklabels():
        t.set_fontproperties(fp(9))

    # --- C ---
    ax = fig.add_subplot(gs[2])
    topics = top.sort_values("delta", ascending=False).reset_index(drop=True)
    cols = topics["col"].tolist()
    mat = meta["matrix"].set_index("city_name")
    z = meta["city_z"]
    cities = [c for c in PROFILE_CITIES if c in mat.index]
    X = mat.loc[cities, cols].to_numpy(dtype=float)
    vmax = max(0.06, float(np.nanpercentile(X, 95)))
    im = ax.imshow(X, aspect="auto", cmap=CMAP, vmin=0.0, vmax=vmax)
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(
        [wrap_label(heat_tick_label(x), 16) for x in topics["label"]],
        rotation=45,
        ha="right",
        va="top",
        rotation_mode="anchor",
        fontproperties=fp(10),
        linespacing=1.05,
    )
    ax.set_yticks(np.arange(len(cities)))
    ax.set_yticklabels(
        [f"{c} ({float(z.loc[c, 'mean_z']):+.2f})" for c in cities],
        fontproperties=fp(9),
    )
    ax.set_title("C. Representative city profiles", fontproperties=fp(12, True), loc="left")
    ax.tick_params(axis="both", length=0, pad=3)
    for t in ax.get_xticklabels():
        t.set_fontproperties(fp(10))
        t.set_clip_on(False)
    for t in ax.get_yticklabels():
        t.set_fontproperties(fp(9))
    cax = fig.add_axes([0.935, 0.145, 0.018, 0.16])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Score", fontproperties=fp(8, True))
    for t in cbar.ax.get_yticklabels():
        t.set_fontproperties(fp(8))

    save_fig(fig, OUT / "fig3_residual_topic_prominence")


def main() -> None:
    global REG, SCORE, NAMED, OUT, TAB
    ap = argparse.ArgumentParser(description="Fig.3 residual topic prominence")
    ap.add_argument("--reg-dir", type=Path, default=REG)
    ap.add_argument("--score-matrix", type=Path, default=SCORE)
    ap.add_argument("--topics-named", type=Path, default=NAMED)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--tables-dir", type=Path, default=TAB)
    ap.add_argument("--only-c", action="store_true", help="Only redraw Fig. 3C scatter")
    args = ap.parse_args()
    REG = args.reg_dir
    SCORE = args.score_matrix
    NAMED = args.topics_named
    OUT = args.out_dir
    TAB = args.tables_dir

    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    enr, _df, meta = load_enrichment()
    enr_out = enr.drop(columns=["col"]).copy()
    enr_path = TAB / "fig3_topic_enrichment_pos_vs_neg.csv"
    enr_out.to_csv(enr_path, index=False, encoding="utf-8-sig")
    print(f"wrote {enr_path}")
    print(f"positive cities ({meta['n_pos']}): {', '.join(meta['pos_cities'])}")
    print(f"negative cities ({meta['n_neg']}): {', '.join(meta['neg_cities'])}")

    if args.only_c:
        fig_c_entropy_vs_divergence(meta)
        return

    fig_a_enrichment(enr, meta)
    top = fig_b_top_topics(enr)
    fig_c_profiles(enr, meta, top)
    fig_c_entropy_vs_divergence(meta)
    fig_combined(enr, meta, top)


if __name__ == "__main__":
    main()
