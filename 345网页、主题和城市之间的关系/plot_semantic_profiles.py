# -*- coding: utf-8 -*-
"""Journal figures for city–topic semantic profiles S_{c,k}.

(a) city × topic heatmap
(b) PCA of cities in topic space
(c) PC1 / PC2 loading bars (top 10 |loading|)
(d) Shannon entropy of each city's topic mix
"""
from __future__ import annotations

from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
MATRIX = HERE / "output" / "city_topic_score_matrix.csv"
NAMES = HERE / "output" / "city_topic_scores.csv"
TOPICS = HERE.parent / "2LLM 迭代合并相似主题" / "output" / "topics_merged.csv"
FIG = HERE / "output" / "figures"
TAB = HERE / "output" / "semantic_viz"
N_LOAD = 10
CMAP = LinearSegmentedColormap.from_list(
    "topic_seq",
    ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#084594"],
    N=256,
)
POS_C = "#2166ac"
NEG_C = "#b2182b"
DISPLAY = {
    0: "City images",
    1: "Cultural Europe",
    2: "Arab cities",
    3: "US urban life",
    4: "Lima & São Paulo",
    5: "Singapore & KL",
    6: "Prague & Geneva",
    7: "Seoul & Santiago",
    8: "Scandinavia",
    9: "Canada",
    10: "Cairo & Istanbul",
    11: "Nordic cities",
    12: "Hong Kong & Taipei",
    13: "German cities",
    14: "US overview",
    15: "Dublin & Madrid",
    16: "Budapest & Tokyo",
    17: "Brussels",
    18: "Chicago",
    19: "Lagos",
    20: "Seattle",
    21: "Phoenix",
    22: "Houston",
    23: "Charlotte",
    24: "Flights",
}
ALWAYS_LABEL = {
    "New York",
    "London",
    "Paris",
    "Tokyo",
    "Dubai",
    "Abu Dhabi",
    "Los Angeles",
    "Singapore",
    "Hong Kong",
    "Lagos",
    "Riyadh",
    "Miami",
    "Chicago",
    "Milan",
    "Prague",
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


def short_topic_labels(n_topics: int) -> list[str]:
    return [f"T{i} {DISPLAY[i]}" for i in range(n_topics)]


def full_topic_labels(n_topics: int) -> list[str]:
    raw = pd.read_csv(TOPICS)
    return [str(raw.loc[raw["topic_id"] == i, "label"].iloc[0]) for i in range(n_topics)]


def load_matrix() -> tuple[pd.DataFrame, np.ndarray, list[str], list[str], pd.Series]:
    mat = pd.read_csv(MATRIX)
    names = pd.read_csv(NAMES)[["city_id", "city_name"]]
    mat = mat.merge(names, on="city_id", how="left")
    topic_cols = [c for c in mat.columns if c not in {"city_id", "city_name"}]
    X = mat[topic_cols].to_numpy(dtype=float)
    return mat, X, short_topic_labels(X.shape[1]), full_topic_labels(X.shape[1]), mat["city_name"]


def shannon(X: np.ndarray) -> np.ndarray:
    p = np.clip(X, 0, None)
    p = p / p.sum(axis=1, keepdims=True)
    return -np.sum(np.where(p > 0, p * np.log(p), 0.0), axis=1)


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


def savefig(fig: plt.Figure, stem: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"wrote {FIG / (stem + '.pdf')}")


def fig_a_heatmap(X: np.ndarray, cities: pd.Series, topic_labels: list[str]) -> None:
    r_ord = cluster_order(X, 0)
    c_ord = cluster_order(X, 1)
    Xm = X[r_ord][:, c_ord]
    fig, ax = plt.subplots(figsize=(10.6, 9.4))
    im = ax.imshow(Xm, aspect="auto", cmap=CMAP, vmin=0, vmax=0.13, interpolation="nearest")
    ax.set_xticks(np.arange(len(c_ord)), [topic_labels[j] for j in c_ord], rotation=90, ha="center", va="top")
    ax.set_yticks(np.arange(len(r_ord)), [cities.iloc[i] for i in r_ord])
    ax.tick_params(axis="x", length=0, pad=2, labelsize=8)
    ax.tick_params(axis="y", length=0, pad=3, labelsize=8)
    ax.set_xlabel("Topic")
    ax.set_ylabel("City")
    ax.text(-0.12, 1.02, "a", transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom")
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(r"$S_{c,k}$  (topic share)")
    cbar.ax.tick_params(labelsize=9)
    ax.set_xlim(-0.5, Xm.shape[1] - 0.5)
    ax.set_ylim(Xm.shape[0] - 0.5, -0.5)
    fig.tight_layout()
    savefig(fig, "fig_a_topic_heatmap")


def cities_to_label(scores: np.ndarray, cities: pd.Series) -> set[str]:
    r = np.hypot(scores[:, 0], scores[:, 1])
    keep = set(ALWAYS_LABEL)
    for i in np.argsort(r)[-12:]:
        keep.add(str(cities.iloc[i]))
    return keep


def fig_b_pca(scores: np.ndarray, ev: np.ndarray, cities: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 7.4))
    ax.scatter(
        scores[:, 0],
        scores[:, 1],
        c=POS_C,
        s=48,
        edgecolors="white",
        linewidths=0.45,
        zorder=3,
    )
    stroke = [withStroke(linewidth=2.4, foreground="white")]
    labeled = cities_to_label(scores, cities)
    for (x, y), name in zip(scores, cities):
        if name not in labeled:
            continue
        ha = "left" if x >= 0 else "right"
        va = "bottom" if y >= 0 else "top"
        dx = 4.5 if x >= 0 else -4.5
        dy = 4.0 if y >= 0 else -4.0
        ax.annotate(
            name,
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
            color="#111111",
            ha=ha,
            va=va,
            path_effects=stroke,
            zorder=4,
        )
    ax.axhline(0, color="#bbbbbb", lw=0.7, zorder=0)
    ax.axvline(0, color="#bbbbbb", lw=0.7, zorder=0)
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100 * ev[1]:.1f}%)")
    ax.set_aspect("equal", adjustable="datalim")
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
        textwrap.fill(topic_labels[i], width=42, break_long_words=False, break_on_hyphens=False)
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
    ax.tick_params(axis="y", length=0, pad=4, labelsize=10)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)


def fig_c_loadings(loadings: np.ndarray, topic_labels: list[str]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 9.4), sharex=True)
    lim = 1.08 * np.max(np.abs(loadings[:, :2]))
    for ax, pc in zip(axes, (0, 1)):
        _loading_panel(ax, loadings, topic_labels, pc)
        ax.set_xlim(-lim, lim)
    axes[0].text(-0.02, 1.08, "c", transform=axes[0].transAxes, fontsize=16, fontweight="bold", va="bottom")
    fig.subplots_adjust(left=0.50, right=0.97, top=0.93, bottom=0.07, hspace=0.34)
    savefig(fig, "fig_c_pca_loadings")


def fig_d_entropy(cities: pd.Series, H: np.ndarray, n_topics: int) -> None:
    order = np.argsort(H)
    names = [cities.iloc[i] for i in order]
    vals = H[order]
    hmax = np.log(n_topics)
    fig, ax = plt.subplots(figsize=(8.2, 9.6))
    y = np.arange(len(order))
    ax.barh(y, vals, color=POS_C, height=0.72, edgecolor="none")
    ax.axvline(hmax, color="#888888", ls="--", lw=0.9, label=rf"uniform  $\ln K$ = {hmax:.2f}")
    ax.set_yticks(y, names)
    ax.set_xlabel("Shannon entropy  $H$  (nats)")
    ax.set_ylabel("City")
    ax.set_xlim(3.08, 3.24)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    ax.text(
        0.02,
        0.02,
        r"$H/\ln K$ = 0.97–0.99" "\n" r"$N_{\mathrm{eff}}$ = 22.5–24.3 topics",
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


def write_tables(mat: pd.DataFrame, X: np.ndarray, topic_labels: list[str], scores: np.ndarray, loadings: np.ndarray, ev: np.ndarray, H: np.ndarray) -> None:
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
    out.to_csv(TAB / "city_pca_entropy.csv", index=False, encoding="utf-8-sig")
    load_df = pd.DataFrame(
        {
            "topic": topic_labels,
            "pc1_loading": loadings[:, 0],
            "pc2_loading": loadings[:, 1],
            "pc1_abs": np.abs(loadings[:, 0]),
            "pc2_abs": np.abs(loadings[:, 1]),
        }
    )
    load_df.to_csv(TAB / "pca_topic_loadings.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(
        [
            {
                "n_cities": int(X.shape[0]),
                "n_topics": int(k),
                "pc1_var": float(ev[0]),
                "pc2_var": float(ev[1]),
                "pc12_cum": float(ev[:2].sum()),
                "H_min": float(H.min()),
                "H_median": float(np.median(H)),
                "H_max": float(H.max()),
                "H_uniform": float(np.log(k)),
            }
        ]
    )
    summary.to_csv(TAB / "run_summary.csv", index=False, encoding="utf-8-sig")
    print(f"wrote tables in {TAB}")


def main() -> None:
    _setup_style()
    mat, X, short_labels, full_labels, cities = load_matrix()
    H = shannon(X)
    scores, loadings, ev = pca_city_topic(X)
    fig_a_heatmap(X, cities, short_labels)
    fig_b_pca(scores, ev, cities)
    fig_c_loadings(loadings, full_labels)
    fig_d_entropy(cities, H, X.shape[1])
    write_tables(mat, X, full_labels, scores, loadings, ev, H)
    print(f"PC1 {100*ev[0]:.1f}%  PC2 {100*ev[1]:.1f}%  H {H.min():.3f}–{H.max():.3f}")


if __name__ == "__main__":
    main()
