# -*- coding: utf-8 -*-
"""2D cluster maps for a unit-clustering run (does not overwrite 5D UMAP)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[1]
DEFAULT_RUN = PIPE / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1"


def _style() -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    arial = Path(r"C:\Windows\Fonts\arial.ttf")
    if arial.exists():
        font_manager.fontManager.addfont(str(arial))
        plt.rcParams["font.family"] = "Arial"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 400,
            "axes.unicode_minus": True,
        }
    )


def load_labels_named(run_dir: Path) -> dict[int, str]:
    path = run_dir / "topics_named_modobj.csv"
    out: dict[int, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[int(row["topic_id"])] = (row.get("label") or f"T{row['topic_id']}").strip()
    return out


def topic_colors(n: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hues = np.linspace(0.0, 1.0, n, endpoint=False)
    rng.shuffle(hues)
    import matplotlib.colors as mcolors

    return np.array([mcolors.hsv_to_rgb((h, 0.72, 0.88)) for h in hues])


def ensure_umap2d(umap5: np.ndarray, out_path: Path) -> np.ndarray:
    if out_path.exists() and np.load(out_path).shape == (len(umap5), 2):
        return np.load(out_path)
    from umap import UMAP

    xy = UMAP(
        n_neighbors=15,
        n_components=2,
        min_dist=0.15,
        metric="euclidean",
        random_state=42,
    ).fit_transform(umap5)
    np.save(out_path, xy)
    return xy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = ap.parse_args()
    run_dir = args.run_dir
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    docs = json.loads((run_dir / "docs_order.json").read_text(encoding="utf-8"))
    labels = np.load(run_dir / "best_labels.npy")
    umap5 = np.load(run_dir / "umap_embeddings.npy")
    if not (len(docs) == len(labels) == len(umap5)):
        raise SystemExit(f"length mismatch docs={len(docs)} labels={len(labels)} umap={len(umap5)}")

    freq = {}
    with (run_dir / "unique_unit_topics.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            freq[rec["unit"]] = int(rec.get("freq") or 1)

    named = load_labels_named(run_dir)
    xy = ensure_umap2d(umap5, fig_dir / "umap_2d_viz.npy")
    clustered = labels >= 0
    tids = sorted({int(t) for t in labels if t >= 0})
    palette = topic_colors(len(tids))
    color_of = {tid: palette[i] for i, tid in enumerate(tids)}
    point_c = np.array([color_of[int(t)] if t >= 0 else (0.72, 0.72, 0.74) for t in labels])

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    _style()

    fig, ax = plt.subplots(figsize=(8.2, 7.2))
    ax.scatter(
        xy[~clustered, 0],
        xy[~clustered, 1],
        s=6,
        c=[(0.78, 0.78, 0.80)],
        alpha=0.25,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    ax.scatter(
        xy[clustered, 0],
        xy[clustered, 1],
        s=8,
        c=point_c[clustered],
        alpha=0.72,
        linewidths=0,
        rasterized=True,
        zorder=2,
    )
    sizes = {tid: int((labels == tid).sum()) for tid in tids}
    top = sorted(tids, key=lambda t: sizes[t], reverse=True)[:12]
    for tid in top:
        m = labels == tid
        cx, cy = xy[m].mean(axis=0)
        ax.scatter([cx], [cy], s=18, c="white", edgecolors="black", linewidths=0.5, zorder=4)
        ax.annotate(
            f"T{tid} {named.get(tid, '')}",
            (cx, cy),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7.5,
            color="#111111",
            zorder=5,
        )
    n_out = int((~clustered).sum())
    ax.set_xlabel("UMAP-1 (2D projection of 5D clustering space)")
    ax.set_ylabel("UMAP-2")
    ax.set_title(
        f"unit_ctx_enlocal_tr_v1  ·  mcs20_eom  ·  68 topics"
        f"  ·  n={len(labels):,}  ·  outliers={n_out:,} ({n_out / len(labels):.0%})"
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c7c7c9", markersize=7, label=f"outlier ({n_out})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#4c78a8", markersize=7, label="in-cluster unit"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig_cluster_umap2d.{ext}", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    order = sorted(tids, key=lambda t: sizes[t], reverse=True)
    fig, ax = plt.subplots(figsize=(8.4, 11.2))
    y = np.arange(len(order))
    ax.barh(
        y,
        [sizes[t] for t in order],
        color=[color_of[t] for t in order],
        height=0.82,
        edgecolor="white",
        linewidth=0.2,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([f"T{t}  {named.get(t, '')}" for t in order], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Unique units in cluster (fit set)")
    ax.set_title("Topic sizes  ·  68 clusters  ·  unique units assigned at fit")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"fig_topic_sizes.{ext}", bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    import plotly.graph_objects as go

    def rgb_str(rgb) -> str:
        r, g, b = (int(255 * x) for x in rgb)
        return f"rgb({r},{g},{b})"

    hover = [
        f"{docs[i]}<br>T{int(labels[i])} {named.get(int(labels[i]), 'outlier')}<br>freq={freq.get(docs[i], 1)}"
        if labels[i] >= 0
        else f"{docs[i]}<br>outlier<br>freq={freq.get(docs[i], 1)}"
        for i in range(len(docs))
    ]
    figp = go.Figure()
    figp.add_trace(
        go.Scattergl(
            x=xy[~clustered, 0],
            y=xy[~clustered, 1],
            mode="markers",
            name=f"outlier (n={n_out})",
            marker=dict(size=5, color="rgba(180,180,184,0.45)"),
            text=[hover[i] for i in np.flatnonzero(~clustered)],
            hoverinfo="text",
        )
    )
    figp.add_trace(
        go.Scattergl(
            x=xy[clustered, 0],
            y=xy[clustered, 1],
            mode="markers",
            name=f"clustered (n={int(clustered.sum())})",
            marker=dict(
                size=6,
                color=[rgb_str(point_c[i]) for i in np.flatnonzero(clustered)],
                opacity=0.75,
            ),
            text=[hover[i] for i in np.flatnonzero(clustered)],
            hoverinfo="text",
        )
    )
    figp.add_trace(
        go.Scatter(
            x=[xy[labels == t].mean(axis=0)[0] for t in top],
            y=[xy[labels == t].mean(axis=0)[1] for t in top],
            mode="markers+text",
            name="largest 12 (centroid)",
            marker=dict(size=9, color="white", line=dict(width=1, color="black")),
            text=[f"T{t} {named.get(t, '')}" for t in top],
            textposition="top right",
            textfont=dict(size=10, color="#111"),
            hoverinfo="skip",
        )
    )
    figp.update_layout(
        title="unit_ctx_enlocal_tr_v1 · 68 topics (mcs20_eom) · 2D UMAP of 5D clustering space",
        width=1100,
        height=860,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False, scaleanchor="x", scaleratio=1),
        plot_bgcolor="white",
        margin=dict(l=20, r=20, t=70, b=20),
    )
    html_path = fig_dir / "fig_cluster_umap2d.html"
    figp.write_html(html_path, include_plotlyjs="cdn")
    print(f"wrote {fig_dir}")
    print(f"interactive {html_path}")


if __name__ == "__main__":
    main()
