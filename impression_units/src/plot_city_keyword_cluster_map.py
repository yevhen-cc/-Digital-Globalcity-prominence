# -*- coding: utf-8 -*-
"""Cluster 50 cities by keyword (topic-count) similarity; map like the geographic figure."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Ellipse, Polygon
from matplotlib.ticker import MultipleLocator
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_cluster_worldmap import (
    COORDS,
    PIPE,
    ensure_land,
    region_topics,
    wrap_label,
)

CLUSTER_RUN = PIPE / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1"
DOWN_RUN = PIPE / "output" / "pipeline" / "runs" / "unit_ctx_enlocal_tr_down_relabel_v1"
VIZ_MAIN_FIG = DOWN_RUN / "viz_main_noexcl_ny_v2" / "figures"
OCCURRENCE = CLUSTER_RUN / "occurrence_topics.jsonl"
NAMED = CLUSTER_RUN / "topics_named_modobj.csv"

TNR = "Times New Roman"
FONT_DIR = Path(r"C:\Windows\Fonts")

# Pull red (cid0 Ancient Heritage) away from brown (cid5 Europe); avoid harsh crimson.
COLORS = [
    "#d35400",  # 0 vivid orange-rust (not crimson)
    "#c9a227",  # 1 gold
    "#2e86ab",  # 2 blue
    "#6b4c9a",  # 3 purple
    "#2d6a4f",  # 4 green
    "#6e4c2e",  # 5 mid brown (readable, distinct from rust)
    "#5a6a7a",  # 6 slate
    "#1a9b8e",  # 7 teal spare
]

# Well-separated ocean slots (Eurasia: N Russia / Indian Ocean / Gulf east / Pacific).
WORD_SLOTS = [
    (-168.0, 50.0),   # N America west
    (-168.0, -18.0),  # S America west
    (-30.0, 74.0),    # Europe N Atlantic
    (6.0, -24.0),     # S Atlantic / Africa
    (62.0, 70.0),     # N Eurasia (Jewish Quarter etc.)
    (70.0, -36.0),    # S Indian Ocean (Ancient Heritage)
    (96.0, 36.0),     # E of Gulf (Financial) — clear of Indian Ocean stack
    (175.0, 26.0),    # W Pacific (E Asia)
    (118.0, -30.0),   # Australia south
]

KW_FONTSIZE = 8.5
DOT_SIZE = 76.0
CITY_LABEL_FS = 6.0
AXIS_LABEL_FS = 17.0
TICK_FS = 13.0


def fp(size: float, bold: bool = False) -> FontProperties:
    name = "timesbd.ttf" if bold else "times.ttf"
    return FontProperties(fname=str(FONT_DIR / name), size=size)


def tnr_style() -> None:
    for fname in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
        path = FONT_DIR / fname
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [TNR, "Times"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.unicode_minus": True,
        }
    )


def ellipse_params_tight(
    lons: np.ndarray, lats: np.ndarray, nstd: float = 1.45, ridge: float = 2.2
) -> tuple:
    """Tighter ellipses than the shared helper (less ridge padding, lower nstd)."""
    pts = np.column_stack([lons, lats])
    mean = pts.mean(axis=0)
    if len(pts) == 1:
        return mean, 10.0, 7.0, 0.0
    if len(pts) == 2:
        d = pts[1] - pts[0]
        angle = float(np.degrees(np.arctan2(d[1], d[0])))
        width = float(max(np.hypot(d[0], d[1]) * 1.55, 10.0))
        height = 8.0
        return mean, width, height, angle
    cov = np.cov(pts.T) + np.eye(2) * ridge
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    angle = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
    width = float(2 * nstd * np.sqrt(max(evals[0], 1e-6)))
    height = float(2 * nstd * np.sqrt(max(evals[1], 1e-6)))
    width = max(width, 9.0)
    height = max(height, 6.0)
    return mean, width, height, angle


def draw_scale_tnr(ax) -> None:
    lon0, lat0 = 95.0, -78.0
    km = np.array([0.0, 1000.0, 3000.0, 5000.0])
    deg = km / 111.32
    ax.plot([lon0, lon0 + deg[-1]], [lat0, lat0], color="#222222", lw=1.4, solid_capstyle="butt", zorder=6)
    for x, lab in zip(lon0 + deg, ["", "1000km", "3000km", "5000km"]):
        ax.plot([x, x], [lat0 - 1.6, lat0 + 1.6], color="#222222", lw=1.1, zorder=6)
        if lab:
            ax.text(
                x,
                lat0 + 3.4,
                lab,
                ha="center",
                va="bottom",
                color="#333333",
                zorder=6,
                fontproperties=fp(7.5),
            )


def load_named() -> dict[int, str]:
    df = pd.read_csv(NAMED)
    return {int(r.topic_id): str(r.label).strip() for r in df.itertuples(index=False)}

def city_topic_counts(named: dict[int, str]) -> tuple[list[str], np.ndarray, dict[str, Counter]]:
    topic_ids = sorted(named)
    col = {t: i for i, t in enumerate(topic_ids)}
    n_t = len(topic_ids)
    raw: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_t, dtype=np.float64))
    unit_freq: dict[str, Counter] = defaultdict(Counter)
    with OCCURRENCE.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            city = rec.get("city_name") or ""
            tid = int(rec.get("topic_id", -1))
            unit = (rec.get("unit_text") or "").strip()
            if city not in COORDS:
                continue
            if unit:
                unit_freq[city][unit] += 1
            if tid in col:
                raw[city][col[tid]] += 1.0
    cities = [c for c in COORDS if c in raw]
    X = np.stack([raw[c] for c in cities])
    return cities, X, {c: unit_freq[c] for c in cities}


def pick_k(Xn: np.ndarray) -> tuple[int, dict[int, float], np.ndarray]:
    D = cosine_distances(Xn)
    scores = {}
    labels_by_k = {}
    for k in range(4, 9):
        lab = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage="average").fit_predict(D)
        scores[k] = float(silhouette_score(D, lab, metric="precomputed"))
        labels_by_k[k] = lab
    k_best = max(scores, key=scores.get)
    return k_best, scores, labels_by_k[k_best]


def geo_components(cities: list[str], lon_span: float = 42.0, lat_span: float = 22.0) -> list[list[str]]:
    """Recursively split a semantic cluster into geographically tight ellipse groups."""
    if len(cities) <= 1:
        return [cities]
    pts = np.array([COORDS[c] for c in cities])
    if np.ptp(pts[:, 0]) <= lon_span and np.ptp(pts[:, 1]) <= lat_span:
        if len(cities) == 3:
            d01 = float(np.hypot(*(pts[0] - pts[1])))
            d02 = float(np.hypot(*(pts[0] - pts[2])))
            d12 = float(np.hypot(*(pts[1] - pts[2])))
            farthest = max(d01, d02, d12)
            if farthest > 22.0:
                pairs = ((d01, 0, 1, 2), (d02, 0, 2, 1), (d12, 1, 2, 0))
                _, a, b, c = max(pairs)
                d_ca = float(np.hypot(*(pts[c] - pts[a])))
                d_cb = float(np.hypot(*(pts[c] - pts[b])))
                if d_ca <= d_cb:
                    return [[cities[b]], [cities[a], cities[c]]]
                return [[cities[a]], [cities[b], cities[c]]]
        return [cities]
    if len(cities) == 2:
        return [[cities[0]], [cities[1]]]
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(pts)
    groups: dict[int, list[str]] = defaultdict(list)
    for c, g in zip(cities, km.labels_):
        groups[int(g)].append(c)
    parts = [g for g in groups.values() if g]
    if len(parts) < 2:
        return [cities]
    out: list[list[str]] = []
    for g in parts:
        out.extend(geo_components(g, lon_span, lat_span))
    return out


def _region_slot(lon: float, lat: float) -> tuple[float, float]:
    """Preferred ocean slot; Eurasia slots are vertically/horizontally separated."""
    if lon <= -40:
        return (-168.0, -18.0) if lat < 8 else (-168.0, 50.0)
    if lon < 25 and lat >= 36:
        return (-30.0, 74.0)  # W/C Europe → N Atlantic
    if lon < 20:
        return (6.0, -24.0)
    if lat >= 42:
        return (62.0, 70.0)  # C/E Europe / Jewish Quarter → N Eurasia
    if lon < 45 and lat >= 28:
        # E Med (Cairo/Istanbul etc.) → S Indian Ocean
        return (70.0, -36.0)
    if lon < 75 and lat >= 18:
        # Gulf / ME financial → east of Gulf, clear of Indian Ocean stack
        return (96.0, 36.0)
    if lon < 55:
        return (70.0, -36.0)
    if lon < 100:
        return (95.0, 6.0)
    if lat < -10:
        return (118.0, -30.0)
    if lat >= 15:
        return (175.0, 26.0)
    return (118.0, -8.0)


def assign_slots(cluster_cities: dict[int, list[str]]) -> dict[int, tuple[float, float]]:
    """Place each cluster's word stack in the ocean nearest its largest geographic component."""
    want: dict[int, tuple[float, float]] = {}
    for cid, cities in cluster_cities.items():
        largest = max(geo_components(cities), key=len)
        lon = float(np.median([COORDS[c][0] for c in largest]))
        lat = float(np.median([COORDS[c][1] for c in largest]))
        want[cid] = _region_slot(lon, lat)
    used: set[tuple[float, float]] = set()
    out: dict[int, tuple[float, float]] = {}
    for cid in sorted(cluster_cities, key=lambda c: (-len(cluster_cities[c]), c)):
        preferred = want[cid]
        if preferred not in used:
            out[cid] = preferred
            used.add(preferred)
            continue
        lon = preferred[0]
        lat = preferred[1]
        order = sorted(
            WORD_SLOTS,
            key=lambda xy: (xy in used, (xy[0] - lon) ** 2 + (xy[1] - lat) ** 2),
        )
        out[cid] = order[0]
        used.add(order[0])
    return out


def load_topic_score(named: dict[int, str]) -> tuple[list[str], np.ndarray, list[str]]:
    """City × topic TopicScore matrix used by the geographic (first) map."""
    mat = pd.read_csv(DOWN_RUN / "03_city_topic_scores" / "city_topic_score_matrix.csv")
    cols = sorted(
        [c for c in mat.columns if c.startswith("topic_")],
        key=lambda c: int(c.split("_")[1]),
    )
    labels = [named[int(c.split("_")[1])] for c in cols]
    names = [str(n) for n in mat["city_name"]]
    X = mat[cols].to_numpy(dtype=float)
    return names, X, labels


def lonlab(x, _p):
    x = int(round(x))
    if x == 0:
        return "0°"
    return f"{abs(x)}°{'E' if x > 0 else 'W'}"


def latlab(y, _p):
    y = int(round(y))
    if y == 0:
        return "0°"
    return f"{abs(y)}°{'N' if y > 0 else 'S'}"


def render_map(
    *,
    out_stem: Path,
    cluster_cities: dict[int, list[str]],
    cloud: dict[int, list[tuple[str, float]]],
    slots: dict[int, tuple[float, float]],
    land: list,
    draw_ellipses: bool,
) -> None:
    tnr_style()
    fig, ax = plt.subplots(figsize=(16.4, 8.6))
    ax.set_facecolor("#f4f4f2")
    for ring in land:
        ax.add_patch(Polygon(ring, closed=True, facecolor="#deddd8", edgecolor="#c5c4be", lw=0.35, zorder=0))
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(30))
    ax.yaxis.set_major_locator(MultipleLocator(30))
    ax.tick_params(labelsize=TICK_FS, length=4.5, width=0.9, color="#555555")
    ax.grid(True, color="#cfcfcf", lw=0.45, zorder=0)
    ax.set_xlabel("Longitude", fontproperties=fp(AXIS_LABEL_FS), labelpad=8)
    ax.set_ylabel("Latitude", fontproperties=fp(AXIS_LABEL_FS), labelpad=6)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lonlab))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(latlab))
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_fontproperties(fp(TICK_FS))
    for sp in ax.spines.values():
        sp.set_color("#888888")
        sp.set_linewidth(0.7)

    stroke = [patheffects.withStroke(linewidth=2.2, foreground="white")]
    for cid in sorted(cluster_cities):
        color = COLORS[cid % len(COLORS)]
        members = cluster_cities[cid]
        for group in geo_components(members):
            lons = np.array([COORDS[c][0] for c in group])
            lats = np.array([COORDS[c][1] for c in group])
            if draw_ellipses and len(group) >= 2:
                mean, width, height, angle = ellipse_params_tight(lons, lats, nstd=1.45, ridge=2.2)
                ax.add_patch(
                    Ellipse(
                        xy=mean,
                        width=width,
                        height=height,
                        angle=angle,
                        fill=False,
                        edgecolor=color,
                        lw=1.2,
                        ls=(0, (4, 2.4)),
                        zorder=2,
                    )
                )
            ax.scatter(
                lons,
                lats,
                s=DOT_SIZE,
                c=color,
                edgecolors="white",
                linewidths=0.65,
                zorder=4,
            )
            for c, x, y in zip(group, lons, lats):
                ax.annotate(
                    c,
                    (x, y),
                    textcoords="offset points",
                    xytext=(3.8, 2.8),
                    color="#111111",
                    fontproperties=fp(CITY_LABEL_FS),
                    path_effects=stroke,
                    zorder=5,
                )
        ranked = cloud[cid]
        wx, wy = slots[cid]
        ha = "right" if wx > 140 else "left"
        y_cursor = wy
        for phrase, _w in ranked:
            txt = wrap_label(phrase, 24)
            ax.text(
                wx,
                y_cursor,
                txt,
                fontproperties=fp(KW_FONTSIZE),
                color=color,
                ha=ha,
                va="top",
                linespacing=0.95,
                zorder=6,
                path_effects=stroke,
                clip_on=True,
            )
            y_cursor -= 4.35 + 1.05 * txt.count("\n")

    draw_scale_tnr(ax)
    fig.tight_layout()
    # Re-apply TNR after layout (tick labels can reset).
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_fontproperties(fp(TICK_FS))
    ax.xaxis.label.set_fontproperties(fp(AXIS_LABEL_FS))
    ax.yaxis.label.set_fontproperties(fp(AXIS_LABEL_FS))
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    fig.savefig(out_stem.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    print(f"wrote {out_stem.with_suffix('.png')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=VIZ_MAIN_FIG)
    ap.add_argument(
        "--wordcloud",
        choices=("frequency", "distinctiveness"),
        default="frequency",
        help="frequency = map 2; distinctiveness = map 1 scoring on topic-similarity clusters",
    )
    ap.add_argument(
        "--modes",
        choices=("no_ellipse", "tight_ellipse", "both"),
        default="both",
        help="no_ellipse (preferred), tight_ellipse, or both",
    )
    args = ap.parse_args()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    named = load_named()
    topic_ids = sorted(named)
    topic_labels = [named[t] for t in topic_ids]
    cities, counts, unit_freq = city_topic_counts(named)
    Xn = normalize(counts, norm="l1")
    k_best, sil_scores, labels = pick_k(Xn)

    print("silhouette (cosine, average linkage) k=4..8:")
    for k, s in sil_scores.items():
        mark = "  ← selected" if k == k_best else ""
        print(f"  k={k}  silhouette={s:.3f}{mark}")
    print(f"\nselected k={k_best}\n")

    score_names, S, score_labels = load_topic_score(named)
    name_to_s = {n: i for i, n in enumerate(score_names)}
    use_distinct = args.wordcloud == "distinctiveness"

    cluster_cities: dict[int, list[str]] = defaultdict(list)
    for city, cl in zip(cities, labels):
        cluster_cities[int(cl)].append(city)

    cloud: dict[int, list[tuple[str, float]]] = {}
    rows_assign = []
    rows_kw = []
    mode = "distinctiveness (map-1 score on topic-similarity clusters)" if use_distinct else "frequency"
    print(f"city clusters (keyword-similarity); wordcloud={mode}:")
    for cid in sorted(cluster_cities, key=lambda c: -len(cluster_cities[c])):
        members = sorted(cluster_cities[cid])
        print(f"  C{cid}  n={len(members)}  {', '.join(members)}")
        if use_distinct:
            sidx = np.array([name_to_s[c] for c in members], dtype=int)
            ranked = region_topics(S, score_labels, sidx, k=8)
            cloud[cid] = ranked
            print("      distinct: " + "; ".join(f"{p} ({w:.3f})" for p, w in ranked))
            for rank, (phrase, w) in enumerate(ranked, 1):
                rows_kw.append(
                    {
                        "cluster_id": cid,
                        "rank": rank,
                        "keyword": phrase,
                        "kind": "topic_distinctiveness",
                        "score": round(w, 4),
                    }
                )
        else:
            idx = np.array([cities.index(c) for c in members])
            freq = counts[idx].sum(axis=0)
            top_t = np.argsort(-freq)[:8]
            cloud[cid] = [(topic_labels[j], float(freq[j])) for j in top_t]
            top_units = Counter()
            for c in members:
                top_units.update(unit_freq[c])
            unit_top = top_units.most_common(8)
            print("      topics: " + "; ".join(f"{topic_labels[j]} ({int(freq[j])})" for j in top_t))
            print("      units:  " + "; ".join(f"{u} ({n})" for u, n in unit_top))
            for rank, j in enumerate(top_t, 1):
                rows_kw.append(
                    {
                        "cluster_id": cid,
                        "rank": rank,
                        "keyword": topic_labels[j],
                        "kind": "topic_label",
                        "count": int(freq[j]),
                    }
                )
            for rank, (u, n) in enumerate(unit_top, 1):
                rows_kw.append(
                    {"cluster_id": cid, "rank": rank, "keyword": u, "kind": "unit_text", "count": int(n)}
                )
        geo = geo_components(members)
        if len(geo) > 1:
            print("      map ellipses: " + " | ".join(", ".join(sorted(g)) for g in geo))
        for c in members:
            rows_assign.append({"cluster_id": cid, "n_cities": len(members), "city_name": c})

    # CSV sidecars with _v2 suffix so bertopic/figures masters are not overwritten.
    if use_distinct:
        pd.DataFrame(rows_kw).to_csv(
            out_dir / "city_keyword_cluster_distinct_keywords_v2.csv", index=False, encoding="utf-8-sig"
        )
    else:
        pd.DataFrame(rows_assign).to_csv(
            out_dir / "city_keyword_clusters_v2.csv", index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(rows_kw).to_csv(
            out_dir / "city_keyword_cluster_keywords_v2.csv", index=False, encoding="utf-8-sig"
        )

    slots = assign_slots(cluster_cities)
    print("\nlabel slots:")
    for cid in sorted(slots):
        print(f"  C{cid}: {slots[cid]}")

    land = ensure_land()
    base = "fig_cluster_worldmap_keyword_distinct" if use_distinct else "fig_cluster_worldmap_keyword"
    modes = []
    if args.modes in ("no_ellipse", "both"):
        modes.append(("no_ellipse", False))
    if args.modes in ("tight_ellipse", "both"):
        modes.append(("tight_ellipse", True))

    for suffix, draw_ellipses in modes:
        render_map(
            out_stem=out_dir / f"{base}_{suffix}",
            cluster_cities=cluster_cities,
            cloud=cloud,
            slots=slots,
            land=land,
            draw_ellipses=draw_ellipses,
        )


if __name__ == "__main__":
    main()
