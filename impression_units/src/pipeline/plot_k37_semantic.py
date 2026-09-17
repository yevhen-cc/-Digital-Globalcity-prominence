# -*- coding: utf-8 -*-
"""Redraw semantic panels (a–d) from 37 LLM-merged topics (down_v2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patheffects import withStroke
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

PIPE = Path(__file__).resolve().parents[2]
TAG = "k37_down_v2"
STEM_SUFFIX = "__k37_down_v2"
FOOTER = "k37_down_v2  ·  37 LLM-merged topics  ·  impression_units/pipeline/runs/down_v2"
RUN = PIPE / "output" / "pipeline" / "runs" / "down_v2"
MATRIX = RUN / "03_city_topic_scores" / "city_topic_score_matrix.csv"
TOPICS = RUN / "02_merged" / "topics_merged.csv"
OUT = RUN / "viz_k37"
FIG = OUT / "semantic" / "figures"
TAB = OUT / "semantic" / "tables"
FONT_DIR = Path(r"C:\Windows\Fonts")
N_LOAD = 10
CMAP = LinearSegmentedColormap.from_list(
    "topic_seq",
    ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#084594"],
    N=256,
)
POS_C = "#2166ac"
NEG_C = "#b2182b"
# Residual polarity (Fig. 1/3): red = above expected, blue = below expected
RES_POS_C = "#b2182b"
RES_NEG_C = "#2166ac"
Z_BENCH = ("Oxford", "Kearney", "GCIM")
N_BOOT = 5000
BOOT_SEED = 20260817
# Cities that illustrate mixed-sign cancellation or entropy extremes
DIVERGENCE_LABELS = {
    "Munich": (8, 10),
    "New York": (8, -12),
    "Geneva": (10, -14),
    "Cairo": (14, 6),
    "Rome": (-52, 10),
    "Istanbul": (8, -12),
    "Lagos": (8, 10),
    "Dubai": (-46, 8),
    "Stockholm": (-72, -12),
}


def fp(size: float, bold: bool = False) -> FontProperties:
    name = "timesbd.ttf" if bold else "times.ttf"
    path = FONT_DIR / name
    if path.exists():
        return FontProperties(fname=str(path), size=size)
    return FontProperties(family="Times New Roman", size=size, weight="bold" if bold else "normal")


def _setup_style() -> None:
    for fname in ("times.ttf", "timesbd.ttf", "arial.ttf"):
        path = FONT_DIR / fname
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 600,
            "axes.unicode_minus": True,
        }
    )


def load_matrix() -> tuple[pd.DataFrame, np.ndarray, list[str], list[str], pd.Series]:
    mat = pd.read_csv(MATRIX)
    topics = pd.read_csv(TOPICS)
    id_col = "topic_id" if "topic_id" in topics.columns else "topic_id"
    topics = topics.sort_values(id_col)
    labels = {int(getattr(r, id_col)): str(r.label) for r in topics.itertuples(index=False)}
    topic_cols = [c for c in mat.columns if c.startswith("topic_")]
    topic_cols = sorted(topic_cols, key=lambda c: int(c.split("_")[1]))
    X = mat[topic_cols].to_numpy(dtype=float)
    ids = [int(c.split("_")[1]) for c in topic_cols]
    heat = [labels[i] for i in ids]
    full = [f"T{i} {labels[i]}" for i in ids]
    return mat, X, heat, full, mat["city_name"]


def shannon(X: np.ndarray) -> np.ndarray:
    p = np.clip(X, 0, None)
    row = p.sum(axis=1, keepdims=True)
    p = np.divide(p, row, out=np.zeros_like(p), where=row > 0)
    logp = np.zeros_like(p)
    np.log(p, out=logp, where=p > 0)
    return -np.sum(p * logp, axis=1)


def mean_abs_standardized_residual(z: pd.DataFrame) -> pd.DataFrame:
    """D_c = mean |z_{c,m}| over available benchmarks (skip NaN, no sign cancellation)."""
    abs_z = z.loc[:, list(Z_BENCH)].apply(pd.to_numeric, errors="coerce").abs()
    out = z[["city_name"]].copy()
    out["D_c"] = abs_z.mean(axis=1, skipna=True)
    out["n_benchmarks"] = abs_z.notna().sum(axis=1).astype(int)
    out["mean_z"] = pd.to_numeric(z["mean_z"], errors="coerce")
    out["abs_mean_z"] = out["mean_z"].abs()
    for col in Z_BENCH:
        out[col] = pd.to_numeric(z[col], errors="coerce")
    return out


def spearman_rho_ci(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> tuple[float, float, float, float]:
    rho, p = stats.spearmanr(x, y)
    n = len(x)
    rhos = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        rhos[i] = float(stats.spearmanr(x[idx], y[idx])[0])
    lo, hi = np.nanpercentile(rhos, [2.5, 97.5])
    return float(rho), float(p), float(lo), float(hi)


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
    fontsize: float = 6.5,
    fontproperties=None,
    stroke_lw: float = 2.3,
    mag: float = 9.5,
) -> None:
    """Label every point; push overlapping names apart in offset-point space."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    n = len(names)
    off = np.zeros((n, 2), dtype=float)
    for i in range(n):
        off[i] = _LABEL_DIRS[i % len(_LABEL_DIRS)] * mag

    kw: dict = {
        "color": "#111111",
        "ha": "center",
        "va": "center",
        "zorder": 4,
        "clip_on": False,
        "annotation_clip": False,
        "path_effects": [withStroke(linewidth=stroke_lw, foreground="white")],
    }
    if fontproperties is not None:
        kw["fontproperties"] = fontproperties
    else:
        kw["fontsize"] = fontsize
        kw["fontweight"] = "bold"

    texts = []
    for i, name in enumerate(names):
        texts.append(
            ax.annotate(
                name,
                (float(xs[i]), float(ys[i])),
                textcoords="offset points",
                xytext=(float(off[i, 0]), float(off[i, 1])),
                **kw,
            )
        )

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    max_abs = 26.0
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
                step = 2.6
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


def pca_city_topic(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xc = X - X.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    scores = xc @ vt[:2].T
    loadings = vt[:2].T
    ev = (s ** 2) / (s ** 2).sum()
    return scores, loadings, ev


def cluster_order(X: np.ndarray, axis: int) -> np.ndarray:
    data = X if axis == 0 else X.T
    z = linkage(pdist(data, metric="euclidean"), method="ward")
    return leaves_list(z)


A4_W = 210 / 25.4
A4_H = 297 / 25.4


def savefig(
    fig: plt.Figure,
    stem: str,
    *,
    fixed_page: bool = False,
    draw_footer: bool = True,
) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    if draw_footer:
        fig.text(
            0.01,
            0.006 if fixed_page else 0.004,
            FOOTER,
            fontsize=8 if fixed_page else 7,
            color="#666666",
            ha="left",
            va="bottom",
        )
    out = FIG / f"{stem}{STEM_SUFFIX}"
    if fixed_page:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
        fig.savefig(out.with_suffix(".png"), dpi=300)
    else:
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.10)
        fig.savefig(out.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    print(f"wrote {out.with_suffix('.pdf')}")
    return out


def heatmap_vmax(X: np.ndarray) -> float:
    q = float(np.quantile(X, 0.98))
    return float(max(0.12, min(0.45, np.ceil(q * 20.0) / 20.0)))


def wrap_topic_label(s: str, width: int = 18) -> str:
    return "\n".join(textwrap.wrap(s, width=width)) or s


# Match plot_city_keyword_cluster_map.COLORS
CITY_CLUSTER_COLORS = {
    0: "#6c3483",
    1: "#c0392b",
    2: "#d4a017",
    3: "#2471a3",
    4: "#1e8449",
    5: "#a04000",
    6: "#7f8c8d",
    7: "#1abc9c",
}


def _lighten(hex_color: str, factor: float = 0.82) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"


def load_city_clusters(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = {"cluster_id", "city_name"}
    if not need.issubset(df.columns):
        raise SystemExit(f"city clusters CSV needs {need}, got {list(df.columns)}")
    return df


def city_order_by_clusters(cities: pd.Series, clusters: pd.DataFrame) -> tuple[list[int], list[int], list[str]]:
    """Return matrix row indices, cluster_id per ordered city, and city names."""
    name_to_i = {str(n): i for i, n in enumerate(cities.tolist())}
    # Order clusters by size desc, then id; cities alpha within cluster
    sizes = clusters.groupby("cluster_id")["city_name"].count().to_dict()
    cid_order = sorted(sizes, key=lambda c: (-sizes[c], int(c)))
    row_idx: list[int] = []
    cids: list[int] = []
    names: list[str] = []
    missing = []
    for cid in cid_order:
        members = sorted(clusters.loc[clusters["cluster_id"] == cid, "city_name"].astype(str))
        for name in members:
            if name not in name_to_i:
                missing.append(name)
                continue
            row_idx.append(name_to_i[name])
            cids.append(int(cid))
            names.append(name)
    extra = [c for c in cities.astype(str) if c not in set(names)]
    if missing:
        print(f"warn: cluster cities missing from matrix: {missing}", flush=True)
    if extra:
        # append unassigned at end as cluster -1
        for name in sorted(extra):
            row_idx.append(name_to_i[name])
            cids.append(-1)
            names.append(name)
    return row_idx, cids, names


def fig_a_heatmap(
    X: np.ndarray,
    cities: pd.Series,
    topic_labels: list[str],
    vmax: float,
    *,
    city_clusters: pd.DataFrame | None = None,
    transpose: bool = False,
) -> None:
    """Default: cities×topics. With transpose+clusters: topics×cities (topics on y)."""
    if transpose and city_clusters is not None:
        fig_a_heatmap_topics_by_city_cluster(X, cities, topic_labels, vmax, city_clusters)
        return

    r_ord = cluster_order(X, 0)
    c_ord = cluster_order(X, 1)
    Xm = X[r_ord][:, c_ord]
    wide = len(topic_labels) >= 50
    fig, ax = plt.subplots(figsize=(22.0, 11.8) if wide else (18.2, 11.6))
    im = ax.imshow(Xm, aspect="auto", cmap=CMAP, vmin=0, vmax=vmax, interpolation="nearest")
    wrap_w = 12 if wide else 18
    ax.set_xticks(np.arange(len(c_ord)))
    ax.set_xticklabels(
        [wrap_topic_label(topic_labels[j], width=wrap_w) for j in c_ord],
        rotation=45,
        ha="right",
        va="top",
        rotation_mode="anchor",
        linespacing=0.92,
    )
    ax.set_yticks(np.arange(len(r_ord)), [cities.iloc[i] for i in r_ord])
    ax.tick_params(axis="x", length=0, pad=6, labelsize=5.5 if wide else 7.5)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=8)
    ax.set_xlabel("Topic")
    ax.set_ylabel("City")
    ax.text(-0.07, 1.02, "a", transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom")
    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.010)
    cbar.set_label(rf"$S_{{c,k}}$  (topic share; colour clipped at {vmax:.2f})")
    cbar.ax.tick_params(labelsize=9)
    ax.set_xlim(-0.5, Xm.shape[1] - 0.5)
    ax.set_ylim(Xm.shape[0] - 0.5, -0.5)
    fig.subplots_adjust(left=0.09, right=0.93, top=0.96, bottom=0.42 if wide else 0.38)
    savefig(fig, "fig_a_topic_heatmap")


def _adjacent_tick_overlap(
    fig: plt.Figure,
    ticks,
    pad_px: float = 0.8,
    *,
    mode: str = "bbox",
) -> bool:
    """True if neighbouring tick labels collide.

    mode='bbox': full padded bbox overlap (good for horizontal y-labels).
    mode='x': require horizontal gap >= pad_px (good for 90°-rotated city labels).
    mode='y': require vertical gap >= pad_px.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbs = [t.get_window_extent(renderer=renderer) for t in ticks]
    for a, b in zip(bbs, bbs[1:]):
        if mode == "x":
            if (b.x0 - a.x1) < pad_px:
                return True
        elif mode == "y":
            # display y increases upward; adjacent rows may be either order
            gap = max(b.y0 - a.y1, a.y0 - b.y1)
            if gap < pad_px:
                return True
        else:
            if a.padded(pad_px).overlaps(b.padded(pad_px)):
                return True
    return False


def _max_safe_tick_fs(
    fig: plt.Figure,
    apply_fs,
    ticks_getter,
    lo: float,
    hi: float,
    *,
    pad_px: float = 0.8,
    mode: str = "bbox",
    rounds: int = 14,
) -> float:
    """Binary-search largest font size with no adjacent tick collision."""
    best = lo
    apply_fs(lo)
    if _adjacent_tick_overlap(fig, ticks_getter(), pad_px=pad_px, mode=mode):
        return lo
    for _ in range(rounds):
        mid = 0.5 * (lo + hi)
        apply_fs(mid)
        if _adjacent_tick_overlap(fig, ticks_getter(), pad_px=pad_px, mode=mode):
            hi = mid
        else:
            best = mid
            lo = mid
    apply_fs(best)
    return float(round(best, 2))


def fig_a_heatmap_topics_by_city_cluster(
    X: np.ndarray,
    cities: pd.Series,
    topic_labels: list[str],
    vmax: float,
    city_clusters: pd.DataFrame,
) -> None:
    """Topics on y-axis; cities on x-axis; A4; Times New Roman; no tick overlap."""
    city_idx, cids, city_names = city_order_by_clusters(cities, city_clusters)
    Xc = X[np.array(city_idx)]
    t_ord = cluster_order(Xc, 1)
    Xm = Xc[:, t_ord].T
    n_topics, n_cities = Xm.shape

    fig = plt.figure(figsize=(A4_W, A4_H))
    # Heatmap wide; right strip for legend + inward-tick colorbar flush to edge
    # No footer: tighten bottom vs 0.080 so heatmap extends downward
    left, right, bottom, top = 0.185, 0.952, 0.060, 0.972
    ax = fig.add_axes([left, bottom, right - left, top - bottom - 0.014])
    ax_strip = fig.add_axes([left, top - 0.012, right - left, 0.010], sharex=ax)

    im = ax.imshow(Xm, aspect="auto", cmap=CMAP, vmin=0, vmax=vmax, interpolation="nearest")

    i0 = 0
    while i0 < n_cities:
        cid = cids[i0]
        i1 = i0
        while i1 < n_cities and cids[i1] == cid:
            i1 += 1
        color = CITY_CLUSTER_COLORS.get(cid, "#bbbbbb")
        ax_strip.axvspan(i0 - 0.5, i1 - 0.5, facecolor=color, edgecolor="none", alpha=0.92)
        if i1 < n_cities:
            ax.axvline(i1 - 0.5, color="#222222", lw=1.2, zorder=4)
            ax_strip.axvline(i1 - 0.5, color="#222222", lw=1.0)
        mid = 0.5 * (i0 + i1 - 1)
        ax_strip.text(
            mid,
            0.5,
            f"C{cid}·{i1 - i0}" if cid >= 0 else "?",
            ha="center",
            va="center",
            fontproperties=fp(7.5, True),
            color="white",
            clip_on=False,
        )
        i0 = i1

    ax_strip.set_xlim(-0.5, n_cities - 0.5)
    ax_strip.set_ylim(0, 1)
    ax_strip.axis("off")

    ax.set_xticks(np.arange(n_cities))
    ax.set_xticklabels(city_names, rotation=90, ha="center", va="top")

    # Shorter truncation → smaller left margin
    ylabs = []
    for j in t_ord:
        s = str(topic_labels[j])
        if len(s) > 22:
            s = s[:21] + "…"
        ylabs.append(s)
    ax.set_yticks(np.arange(n_topics))
    ax.set_yticklabels(ylabs)

    def _apply_city_fs(fs: float) -> None:
        for tick, cid in zip(ax.get_xticklabels(), cids):
            tick.set_fontproperties(fp(fs, True))
            tick.set_color(CITY_CLUSTER_COLORS.get(cid, "#222222"))

    def _apply_topic_fs(fs: float) -> None:
        for tick in ax.get_yticklabels():
            tick.set_fontproperties(fp(fs))
            tick.set_clip_on(False)

    # Binary-search largest safe TNR sizes (raised hi after dropping footer)
    city_fs = _max_safe_tick_fs(
        fig, _apply_city_fs, ax.get_xticklabels, 5.4, 6.4, pad_px=3.5, mode="x"
    )
    topic_fs = _max_safe_tick_fs(
        fig, _apply_topic_fs, ax.get_yticklabels, 6.5, 11.0, pad_px=1.4, mode="y"
    )
    print(f"fig_a heatmap fonts: city_fs={city_fs}, topic_fs={topic_fs}; margins=({left}, {right}, {bottom}, {top})")

    ax.tick_params(axis="x", length=0, pad=0.4)
    ax.tick_params(axis="y", length=0, pad=0.8)
    ax.set_xlabel("City  (keyword-similarity clusters)", fontproperties=fp(9, True), labelpad=1.0)
    ax.set_ylabel("Topic", fontproperties=fp(9, True), labelpad=0.8)
    ax.text(-0.004, 1.014, "a", transform=ax.transAxes, fontproperties=fp(13, True), va="bottom")

    # Guard against clipped labels on fixed A4 page
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    min_y = min(t.get_window_extent(renderer=renderer).y0 for t in ax.get_xticklabels())
    min_x = min(t.get_window_extent(renderer=renderer).x0 for t in ax.get_yticklabels())
    xlab = ax.xaxis.label.get_window_extent(renderer=renderer)
    print(f"clip check: min_y={min_y:.1f} min_x={min_x:.1f} xlab_y0={xlab.y0:.1f}")
    if min_y < 3 or min_x < 2 or xlab.y0 < 2:
        print(f"warning: possible clip min_y={min_y:.1f} min_x={min_x:.1f} xlab_y0={xlab.y0:.1f}")

    # Colorbar flush to page edge; ticks face left (toward heatmap)
    cax = fig.add_axes([0.978, 0.28, 0.014, 0.40])
    cbar = fig.colorbar(im, cax=cax)
    cbar.ax.yaxis.set_ticks_position("left")
    cbar.ax.set_title(rf"$S_{{c,k}}$", fontproperties=fp(7, True), pad=2)
    cbar.ax.tick_params(labelsize=6)
    for t in cbar.ax.get_yticklabels():
        t.set_fontproperties(fp(6))

    ax.set_xlim(-0.5, n_cities - 0.5)
    ax.set_ylim(n_topics - 0.5, -0.5)

    from matplotlib.patches import Patch

    uniq, seen = [], set()
    for cid in cids:
        if cid not in seen:
            uniq.append(cid)
            seen.add(cid)
    handles = [
        Patch(
            facecolor=CITY_CLUSTER_COLORS.get(cid, "#bbb"),
            edgecolor="#333333",
            label=f"C{cid}" if cid >= 0 else "unassigned",
        )
        for cid in uniq
    ]
    leg = fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.958, 0.90),
        frameon=False,
        fontsize=6.5,
        title="Cluster",
        title_fontsize=7.5,
        prop=fp(6.5),
        handlelength=0.7,
        handletextpad=0.25,
        borderaxespad=0.0,
        labelspacing=0.22,
    )
    if leg.get_title() is not None:
        leg.get_title().set_fontproperties(fp(7.5, True))

    savefig(fig, "fig_a_topic_heatmap", fixed_page=True, draw_footer=False)


def fig_b_pca(scores: np.ndarray, ev: np.ndarray, cities: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 10.0))
    ax.scatter(scores[:, 0], scores[:, 1], c=POS_C, s=32, edgecolors="white", linewidths=0.4, zorder=3)
    stroke = [withStroke(linewidth=2.2, foreground="white")]
    xy = np.column_stack([scores[:, 0], scores[:, 1]])
    rad = np.hypot(xy[:, 0], xy[:, 1])
    dist = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    nn = dist.min(axis=1)
    right_arm = (xy[:, 0] > 0.14) & (np.abs(xy[:, 1]) < 0.04)
    near_point = ((nn > 0.038) | (rad > 0.18)) & ~right_arm
    arrow = {"arrowstyle": "-", "color": "#8a8a8a", "lw": 0.4, "shrinkA": 0, "shrinkB": 1.5}

    core_idx = np.flatnonzero(~right_arm & ~near_point)
    ring_out = 0.24
    if len(core_idx):
        angs = np.arctan2(xy[core_idx, 1], xy[core_idx, 0])
        order = np.argsort(angs)
        n = len(order)
        ring_in, ring_out = 0.16, 0.24
        gap = 0.55
        thetas = np.linspace(gap, 2.0 * np.pi - gap, n, endpoint=True)
        for k, j in enumerate(order):
            i = int(core_idx[j])
            theta = float(thetas[k])
            ring = ring_out if k % 2 else ring_in
            lx, ly = ring * np.cos(theta), ring * np.sin(theta)
            if abs(np.cos(theta)) < 0.32:
                ha = "center"
            else:
                ha = "left" if np.cos(theta) > 0 else "right"
            if abs(np.sin(theta)) < 0.32:
                va = "center"
            else:
                va = "bottom" if np.sin(theta) > 0 else "top"
            ax.annotate(
                str(cities.iloc[i]),
                xy=(float(xy[i, 0]), float(xy[i, 1])),
                xytext=(lx, ly),
                textcoords="data",
                fontsize=6.5,
                color="#111111",
                ha=ha,
                va=va,
                path_effects=stroke,
                zorder=4,
                arrowprops=arrow,
            )

    for i in np.flatnonzero(near_point):
        x, y = float(xy[i, 0]), float(xy[i, 1])
        ang = np.arctan2(y, x)
        ax.annotate(
            str(cities.iloc[i]),
            xy=(x, y),
            xytext=(7 * np.cos(ang), 7 * np.sin(ang)),
            textcoords="offset points",
            fontsize=7,
            color="#111111",
            ha="left" if np.cos(ang) >= 0 else "right",
            va="bottom" if np.sin(ang) >= 0 else "top",
            path_effects=stroke,
            zorder=4,
        )

    right_idx = np.flatnonzero(right_arm)
    if len(right_idx):
        order = right_idx[np.argsort(xy[right_idx, 0])]
        n = len(order)
        y_span = max(0.20, 0.024 * n)
        y_lab = np.linspace(-y_span, y_span, n)
        x_lab = float(xy[right_idx, 0].max()) + 0.07
        for k, i in enumerate(order):
            ax.annotate(
                str(cities.iloc[int(i)]),
                xy=(float(xy[i, 0]), float(xy[i, 1])),
                xytext=(x_lab, float(y_lab[k])),
                textcoords="data",
                fontsize=6.5,
                color="#111111",
                ha="left",
                va="center",
                path_effects=stroke,
                zorder=5,
                arrowprops=arrow,
            )

    ax.axhline(0, color="#bbbbbb", lw=0.7, zorder=0)
    ax.axvline(0, color="#bbbbbb", lw=0.7, zorder=0)
    xmax = max(float(np.abs(xy[:, 0]).max()), ring_out)
    ymax = max(float(np.abs(xy[:, 1]).max()), ring_out)
    ax.set_xlim(-1.18 * xmax, 1.58 * xmax)
    ax.set_ylim(-1.22 * ymax, 1.22 * ymax)
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.1f}%)")
    ax.set_aspect("equal", adjustable="box")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(-0.08, 1.02, "b", transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom")
    fig.tight_layout()
    savefig(fig, "fig_b_pca")


def _loading_panel(ax, loadings: np.ndarray, topic_labels: list[str], pc: int) -> None:
    vec = loadings[:, pc]
    idx = np.argsort(np.abs(vec))[-N_LOAD:]
    idx = idx[np.argsort(vec[idx])]
    vals = vec[idx]
    names = [
        textwrap.fill(topic_labels[i], width=44, break_long_words=False, break_on_hyphens=False)
        for i in idx
    ]
    colors = [POS_C if v >= 0 else NEG_C for v in vals]
    y = np.arange(len(idx))
    ax.barh(y, vals, color=colors, height=0.72, edgecolor="none")
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_yticks(y, names)
    ax.set_xlabel("Loading")
    ax.set_title(f"PC{pc + 1}", loc="left", fontweight="bold", fontsize=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=9)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)


def fig_c_loadings(loadings: np.ndarray, topic_labels: list[str]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 9.6), sharex=True)
    lim = 1.08 * np.max(np.abs(loadings[:, :2]))
    for ax, pc in zip(axes, (0, 1)):
        _loading_panel(ax, loadings, topic_labels, pc)
        ax.set_xlim(-lim, lim)
    axes[0].text(-0.02, 1.08, "c", transform=axes[0].transAxes, fontsize=16, fontweight="bold", va="bottom")
    fig.subplots_adjust(left=0.48, right=0.97, top=0.93, bottom=0.08, hspace=0.34)
    savefig(fig, "fig_c_pca_loadings")


def fig_d_entropy(cities: pd.Series, H: np.ndarray, n_topics: int) -> None:
    order = np.argsort(H)
    names = [cities.iloc[i] for i in order]
    vals = H[order]
    hmax = np.log(n_topics)
    hnorm = H / hmax
    neff = np.exp(H)
    fig, ax = plt.subplots(figsize=(8.2, 9.6))
    y = np.arange(len(order))
    ax.barh(y, vals, color=POS_C, height=0.72, edgecolor="none")
    ax.axvline(hmax, color="#888888", ls="--", lw=0.9, label=rf"uniform  $\ln K$ = {hmax:.2f}")
    ax.set_yticks(y, names)
    ax.set_xlabel("Shannon entropy  $H$  (nats)")
    ax.set_ylabel("City")
    pad = max(0.04, 0.12 * (vals.max() - vals.min() or 0.1))
    ax.set_xlim(vals.min() - pad, max(vals.max(), hmax) + pad)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.text(
        0.02,
        0.02,
        rf"$H/\ln K$ = {hnorm.min():.2f}–{hnorm.max():.2f}" "\n"
        rf"$N_{{\mathrm{{eff}}}}$ = {neff.min():.1f}–{neff.max():.1f} topics",
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        ha="left",
        color="#333333",
    )
    ax.text(-0.18, 1.02, "d", transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom")
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    savefig(fig, "fig_d_shannon_entropy")


def fig_d_entropy_vs_divergence(
    cities: pd.Series,
    H: np.ndarray,
    z: pd.DataFrame,
    *,
    panel_letter: str = "d",
    stem: str = "fig_d_entropy_vs_divergence",
) -> pd.DataFrame:
    """Scatter: semantic entropy H vs mean absolute standardized residual D_c."""
    div = mean_abs_standardized_residual(z)
    plot = pd.DataFrame({"city_name": cities.to_numpy(), "H": H}).merge(div, on="city_name")
    plot = plot.dropna(subset=["H", "D_c"]).copy()
    if plot.empty:
        raise SystemExit("no cities with both H and D_c")

    x = plot["H"].to_numpy(dtype=float)
    y = plot["D_c"].to_numpy(dtype=float)
    rng = np.random.default_rng(BOOT_SEED)
    rho, p, lo, hi = spearman_rho_ci(x, y, rng)
    n = len(plot)
    slope, intercept, *_ = stats.linregress(x, y)
    xx = np.linspace(float(x.min()), float(x.max()), 80)

    fig, ax = plt.subplots(figsize=(10.4, 9.2))
    pos = plot["mean_z"] > 0
    ax.scatter(
        plot.loc[pos, "H"],
        plot.loc[pos, "D_c"],
        s=42,
        c=RES_POS_C,
        edgecolors="white",
        linewidths=0.6,
        zorder=3,
        label="_nolegend_",
    )
    ax.scatter(
        plot.loc[~pos, "H"],
        plot.loc[~pos, "D_c"],
        s=42,
        c=RES_NEG_C,
        edgecolors="white",
        linewidths=0.6,
        zorder=3,
        label="_nolegend_",
    )
    ax.plot(xx, intercept + slope * xx, color="#222222", lw=1.15, zorder=2)
    ax.set_xlabel(r"Semantic entropy  $H$  (nats)")
    ax.set_ylabel(r"Mean absolute standardized residual  $D_c$")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    xpad = 0.07 * (float(x.max()) - float(x.min()) or 0.1)
    ypad = 0.10 * (float(y.max()) - float(y.min()) or 0.1)
    ax.set_xlim(float(x.min()) - xpad, float(x.max()) + xpad)
    ax.set_ylim(max(0.0, float(y.min()) - ypad), float(y.max()) + ypad)

    annotate_all_cities(
        ax,
        plot["city_name"].astype(str).tolist(),
        x,
        y,
        fontsize=6.4,
        stroke_lw=2.2,
        mag=8.5,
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
        fontsize=9,
        va="top",
        ha="right",
        color="#222222",
        linespacing=1.35,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 3.5},
    )
    ax.text(
        0.03,
        0.02,
        r"$D_c=\frac{1}{|M_c|}\sum_{m\in M_c}|z_{c,m}|$"
        r"  ·  red: mean $z>0$;  blue: mean $z<0$"
        "  ·  $M_c$: Oxford / Kearney / GCIM (available only)",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        color="#444444",
    )
    ax.text(
        -0.12,
        1.02,
        panel_letter,
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        va="bottom",
    )
    fig.tight_layout()
    savefig(fig, stem)

    plot["spearman_rho"] = rho
    plot["spearman_p"] = p
    plot["spearman_ci_low"] = lo
    plot["spearman_ci_high"] = hi
    out = plot.sort_values("D_c", ascending=False)
    TAB.mkdir(parents=True, exist_ok=True)
    path = TAB / f"city_entropy_vs_divergence{STEM_SUFFIX}.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(
        f"H vs D_c: Spearman ρ={rho:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  "
        f"P={p:.4g}  n={n}  wrote {path}"
    )
    return out


def write_tables(
    mat: pd.DataFrame,
    X: np.ndarray,
    topic_labels: list[str],
    scores: np.ndarray,
    loadings: np.ndarray,
    ev: np.ndarray,
    H: np.ndarray,
    vmax: float,
) -> dict:
    TAB.mkdir(parents=True, exist_ok=True)
    k = X.shape[1]
    out = pd.DataFrame(
        {
            "city_id": mat["city_id"],
            "city_name": mat["city_name"],
            "pc1": scores[:, 0],
            "pc2": scores[:, 1],
            "shannon_H": H,
            "H_norm": H / np.log(k),
            "n_effective": np.exp(H),
            "max_share": X.max(axis=1),
            "dominant_topic": [topic_labels[i] for i in X.argmax(axis=1)],
        }
    )
    out.to_csv(TAB / f"city_pca_entropy{STEM_SUFFIX}.csv", index=False, encoding="utf-8-sig")
    load_df = pd.DataFrame(
        {
            "topic": topic_labels,
            "pc1_loading": loadings[:, 0],
            "pc2_loading": loadings[:, 1],
            "pc1_abs": np.abs(loadings[:, 0]),
            "pc2_abs": np.abs(loadings[:, 1]),
        }
    )
    load_df.to_csv(TAB / f"pca_topic_loadings{STEM_SUFFIX}.csv", index=False, encoding="utf-8-sig")
    summary = {
        "tag": TAG,
        "n_cities": int(X.shape[0]),
        "n_topics": int(k),
        "row_sum_min": float(X.sum(axis=1).min()),
        "row_sum_max": float(X.sum(axis=1).max()),
        "share_min": float(X.min()),
        "share_max": float(X.max()),
        "heatmap_vmax": vmax,
        "pc1_var": float(ev[0]),
        "pc2_var": float(ev[1]),
        "pc12_cum": float(ev[:2].sum()),
        "H_min": float(H.min()),
        "H_median": float(np.median(H)),
        "H_max": float(H.max()),
        "H_uniform": float(np.log(k)),
        "H_norm_min": float((H / np.log(k)).min()),
        "H_norm_max": float((H / np.log(k)).max()),
        "n_eff_min": float(np.exp(H).min()),
        "n_eff_max": float(np.exp(H).max()),
        "source_matrix": str(MATRIX),
        "source_topics": str(TOPICS),
    }
    pd.DataFrame([summary]).to_csv(TAB / f"run_summary{STEM_SUFFIX}.csv", index=False, encoding="utf-8-sig")
    (TAB / f"run_summary{STEM_SUFFIX}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote tables in {TAB}")
    return summary


def main() -> dict:
    global TOPICS, STEM_SUFFIX, FOOTER, TAG, MATRIX, RUN, OUT, FIG, TAB
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", type=Path, default=None)
    ap.add_argument("--matrix", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="viz root (figures/ + tables/)")
    ap.add_argument("--stem-suffix", type=str, default=None)
    ap.add_argument("--footer", type=str, default=None)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--heatmap-only", action="store_true")
    ap.add_argument(
        "--residual-z",
        type=Path,
        default=None,
        help="residual_z_matrix.csv (Oxford/Kearney/GCIM). Default: <out-dir>/regression/residual_z_matrix.csv",
    )
    ap.add_argument(
        "--only-entropy-divergence",
        action="store_true",
        help="Only redraw H vs D_c scatter (skip heatmap/PCA/loadings/entropy bars)",
    )
    ap.add_argument(
        "--city-clusters",
        type=Path,
        default=None,
        help="CSV with cluster_id,city_name (keyword-similarity city clusters)",
    )
    ap.add_argument(
        "--transpose",
        action="store_true",
        help="topics on y-axis, cities on x-axis (use with --city-clusters)",
    )
    args = ap.parse_args()
    if args.topics is not None:
        TOPICS = args.topics
    if args.matrix is not None:
        MATRIX = args.matrix
    if args.out_dir is not None:
        OUT = args.out_dir
        FIG = OUT / "semantic" / "figures"
        TAB = OUT / "semantic" / "tables"
    if args.stem_suffix is not None:
        STEM_SUFFIX = args.stem_suffix
    if args.footer is not None:
        FOOTER = args.footer
    if args.tag is not None:
        TAG = args.tag

    _setup_style()
    mat, X, heat_labels, full_labels, cities = load_matrix()
    vmax = heatmap_vmax(X)
    H = shannon(X)
    residual_path = args.residual_z
    if residual_path is None:
        residual_path = OUT / "regression" / "residual_z_matrix.csv"
    z = pd.read_csv(residual_path) if residual_path.exists() else None
    if args.only_entropy_divergence:
        if z is None:
            raise SystemExit(f"missing residual matrix: {residual_path}")
        fig_d_entropy_vs_divergence(cities, H, z)
        summary = {
            "tag": TAG,
            "n_cities": int(X.shape[0]),
            "n_topics": int(X.shape[1]),
            "H_min": float(H.min()),
            "H_max": float(H.max()),
            "residual_z": str(residual_path),
        }
        print(f"{TAG}  H vs D_c only  H {H.min():.3f}–{H.max():.3f}")
        return summary

    scores, loadings, ev = pca_city_topic(X)
    clusters = load_city_clusters(args.city_clusters) if args.city_clusters else None
    if args.transpose and clusters is None:
        raise SystemExit("--transpose requires --city-clusters")
    fig_a_heatmap(
        X,
        cities,
        heat_labels,
        vmax,
        city_clusters=clusters,
        transpose=bool(args.transpose),
    )
    if not args.heatmap_only:
        fig_b_pca(scores, ev, cities)
        fig_c_loadings(loadings, full_labels)
        fig_d_entropy(cities, H, X.shape[1])
        if z is not None:
            fig_d_entropy_vs_divergence(cities, H, z)
        else:
            print(f"skip H vs D_c (no residual matrix at {residual_path})")
        summary = write_tables(mat, X, full_labels, scores, loadings, ev, H, vmax)
    else:
        summary = {
            "tag": TAG,
            "n_cities": int(X.shape[0]),
            "n_topics": int(X.shape[1]),
            "topics_csv": str(TOPICS),
            "vmax": vmax,
        }
    print(
        f"{TAG}  PC1 {100*ev[0]:.1f}%  PC2 {100*ev[1]:.1f}%  "
        f"H {H.min():.3f}–{H.max():.3f}  vmax={vmax:.2f}"
    )
    return summary


if __name__ == "__main__":
    main()
