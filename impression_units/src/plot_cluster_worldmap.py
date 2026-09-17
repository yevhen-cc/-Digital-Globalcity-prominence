# -*- coding: utf-8 -*-
"""World-map view of 50 cities + regional word clouds from 68-topic clustering.

Layout follows the geographic-cluster map: equirectangular grid, dashed
region ellipses, city dots, stacked topic labels sized by distinctiveness.
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.patches import Ellipse, Polygon
from matplotlib.ticker import MultipleLocator

PIPE = Path(__file__).resolve().parents[1]
ROOT = PIPE.parent
DEFAULT_RUN = PIPE / "output" / "pipeline" / "runs" / "unit_ctx_enlocal_tr_down_relabel_v1"
LAND_JSON = ROOT / "data" / "ne_110m_land.geojson"
LAND_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "master/geojson/ne_110m_land.geojson"
)

# lon, lat
COORDS: dict[str, tuple[float, float]] = {
    "Abu Dhabi": (54.38, 24.45),
    "Atlanta": (-84.39, 33.75),
    "Barcelona": (2.17, 41.39),
    "Berlin": (13.40, 52.52),
    "Boston": (-71.06, 42.36),
    "Brussels": (4.35, 50.85),
    "Budapest": (19.04, 47.50),
    "Cairo": (31.24, 30.04),
    "Charlotte": (-80.84, 35.23),
    "Chicago": (-87.63, 41.88),
    "Copenhagen": (12.57, 55.68),
    "Dubai": (55.27, 25.20),
    "Dublin": (-6.26, 53.35),
    "Geneva": (6.14, 46.20),
    "Helsinki": (24.94, 60.17),
    "Hong Kong": (114.17, 22.32),
    "Houston": (-95.37, 29.76),
    "Istanbul": (28.98, 41.01),
    "Kuala Lumpur": (101.69, 3.14),
    "Lagos": (3.38, 6.52),
    "Lima": (-77.04, -12.05),
    "Lisbon": (-9.14, 38.72),
    "London": (-0.13, 51.51),
    "Los Angeles": (-118.24, 34.05),
    "Madrid": (-3.70, 40.42),
    "Melbourne": (144.96, -37.81),
    "Miami": (-80.19, 25.76),
    "Milan": (9.19, 45.46),
    "Munich": (11.58, 48.14),
    "New York": (-74.01, 40.71),
    "Oslo": (10.75, 59.91),
    "Paris": (2.35, 48.86),
    "Philadelphia": (-75.17, 39.95),
    "Phoenix": (-112.07, 33.45),
    "Prague": (14.44, 50.08),
    "Riyadh": (46.68, 24.71),
    "Rome": (12.50, 41.90),
    "Santiago": (-70.67, -33.45),
    "Seattle": (-122.33, 47.61),
    "Seoul": (126.98, 37.57),
    "Singapore": (103.82, 1.35),
    "Stockholm": (18.07, 59.33),
    "Sydney": (151.21, -33.87),
    "São Paulo": (-46.63, -23.55),
    "Taipei": (121.57, 25.03),
    "Tel Aviv": (34.78, 32.08),
    "Tokyo": (139.69, 35.68),
    "Toronto": (-79.38, 43.65),
    "Vancouver": (-123.12, 49.28),
    "Vienna": (16.37, 48.21),
}

REGIONS: dict[str, dict] = {
    "North America": {
        "color": "#c0392b",
        "cities": [
            "Atlanta", "Boston", "Charlotte", "Chicago", "Houston", "Los Angeles",
            "Miami", "New York", "Philadelphia", "Phoenix", "Seattle", "Toronto",
            "Vancouver",
        ],
        "nstd": 2.15,
        "words_xy": (-168, 42),
        "words_ha": "left",
    },
    "Latin America": {
        "color": "#7f8c8d",
        "cities": ["Lima", "Santiago", "São Paulo"],
        "nstd": 1.85,
        "words_xy": (-168, -18),
        "words_ha": "left",
    },
    "Europe": {
        "color": "#d4a017",
        "cities": [
            "Barcelona", "Berlin", "Brussels", "Budapest", "Copenhagen", "Dublin",
            "Geneva", "Helsinki", "Lisbon", "London", "Madrid", "Milan", "Munich",
            "Oslo", "Paris", "Prague", "Rome", "Stockholm", "Vienna",
        ],
        "nstd": 2.05,
        "words_xy": (-32, 72),
        "words_ha": "left",
    },
    "Africa": {
        "color": "#a04000",
        "cities": ["Lagos"],
        "nstd": 2.0,
        "words_xy": (-8, -12),
        "words_ha": "left",
    },
    "Middle East": {
        "color": "#6c3483",
        "cities": ["Abu Dhabi", "Cairo", "Dubai", "Istanbul", "Riyadh", "Tel Aviv"],
        "nstd": 2.0,
        "words_xy": (62, 8),
        "words_ha": "left",
    },
    "East & Southeast Asia": {
        "color": "#2471a3",
        "cities": [
            "Hong Kong", "Kuala Lumpur", "Seoul", "Singapore", "Taipei", "Tokyo",
        ],
        "nstd": 1.9,
        "words_xy": (175, 18),
        "words_ha": "right",
    },
    "Oceania": {
        "color": "#1e8449",
        "cities": ["Melbourne", "Sydney"],
        "nstd": 1.7,
        "words_xy": (108, -8),
        "words_ha": "left",
    },
}


def _style() -> None:
    arial = Path(r"C:\Windows\Fonts\arial.ttf")
    if arial.exists():
        font_manager.fontManager.addfont(str(arial))
        plt.rcParams["font.family"] = "Arial"
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})


def ensure_land() -> list:
    if not LAND_JSON.exists():
        LAND_JSON.parent.mkdir(parents=True, exist_ok=True)
        print(f"download land polygons → {LAND_JSON}", flush=True)
        with urllib.request.urlopen(LAND_URL, timeout=60) as resp:
            LAND_JSON.write_bytes(resp.read())
    data = json.loads(LAND_JSON.read_text(encoding="utf-8"))
    polys: list[np.ndarray] = []

    def add_ring(ring) -> None:
        arr = np.asarray(ring, dtype=float)
        if arr.ndim == 2 and len(arr) >= 3:
            polys.append(arr)

    for feat in data.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        if gtype == "Polygon":
            if coords:
                add_ring(coords[0])
        elif gtype == "MultiPolygon":
            for poly in coords:
                if poly:
                    add_ring(poly[0])
    return polys


def ellipse_params(lons: np.ndarray, lats: np.ndarray, nstd: float) -> tuple:
    pts = np.column_stack([lons, lats])
    mean = pts.mean(axis=0)
    if len(pts) == 1:
        return mean, 16.0, 11.0, 0.0
    if len(pts) == 2:
        d = pts[1] - pts[0]
        angle = float(np.degrees(np.arctan2(d[1], d[0])))
        width = float(max(np.hypot(d[0], d[1]) * 2.1, 14.0))
        height = 11.0
        return mean, width, height, angle
    cov = np.cov(pts.T) + np.eye(2) * 9.0
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    angle = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
    width = float(2 * nstd * np.sqrt(max(evals[0], 1e-6)))
    height = float(2 * nstd * np.sqrt(max(evals[1], 1e-6)))
    width = max(width, 12.0)
    height = max(height, 8.0)
    return mean, width, height, angle


def region_topics(X: np.ndarray, labels: list[str], idx: np.ndarray, k: int = 8) -> list[tuple[str, float]]:
    g = X.mean(axis=0)
    r = X[idx].mean(axis=0)
    score = r * np.log((r + 1e-6) / (g + 1e-6))
    score = np.where(r > g, score + 0.35 * r, 0.20 * r)
    order = np.argsort(-score)[:k]
    mx = float(score[order].max()) or 1.0
    return [(labels[i], float(score[i] / mx)) for i in order]


def wrap_label(s: str, width: int = 22) -> str:
    parts, line = [], ""
    for w in s.split():
        trial = (line + " " + w).strip()
        if len(trial) <= width:
            line = trial
        else:
            if line:
                parts.append(line)
            line = w
    if line:
        parts.append(line)
    return "\n".join(parts)


def draw_scale(ax) -> None:
    lon0, lat0 = 95.0, -78.0
    km = np.array([0.0, 1000.0, 3000.0, 5000.0])
    deg = km / 111.32
    ax.plot([lon0, lon0 + deg[-1]], [lat0, lat0], color="#222222", lw=1.4, solid_capstyle="butt", zorder=6)
    for x, lab in zip(lon0 + deg, ["", "1000km", "3000km", "5000km"]):
        ax.plot([x, x], [lat0 - 1.6, lat0 + 1.6], color="#222222", lw=1.1, zorder=6)
        if lab:
            ax.text(x, lat0 + 3.4, lab, ha="center", va="bottom", fontsize=6.5, color="#333333", zorder=6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    run = args.run_dir
    out_dir = args.out or (
        PIPE / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1" / "figures"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    mat = pd.read_csv(run / "03_city_topic_scores" / "city_topic_score_matrix.csv")
    topics = pd.read_csv(run / "02_merged" / "topics_merged.csv")
    lab = {int(r.topic_id): str(r.label) for r in topics.itertuples(index=False)}
    cols = sorted(
        [c for c in mat.columns if c.startswith("topic_")],
        key=lambda c: int(c.split("_")[1]),
    )
    X = mat[cols].to_numpy(dtype=float)
    topic_labels = [lab[int(c.split("_")[1])] for c in cols]
    name_to_i = {str(n): i for i, n in enumerate(mat["city_name"])}

    missing = [c for c in COORDS if c not in name_to_i]
    extra = [c for c in name_to_i if c not in COORDS]
    if missing or extra:
        raise SystemExit(f"coord mismatch missing={missing} extra={extra}")

    _style()
    land = []
    try:
        land = ensure_land()
    except Exception as exc:
        print("land polygons unavailable:", exc, flush=True)

    fig, ax = plt.subplots(figsize=(16.4, 8.6))
    ax.set_facecolor("#f4f4f2")
    for ring in land:
        ax.add_patch(
            Polygon(ring, closed=True, facecolor="#deddd8", edgecolor="#c5c4be", lw=0.35, zorder=0)
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(30))
    ax.yaxis.set_major_locator(MultipleLocator(30))
    ax.tick_params(labelsize=7.5, length=3, color="#888888")
    ax.grid(True, color="#cfcfcf", lw=0.45, zorder=0)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    def lonlab(x, _pos):
        x = int(round(x))
        if x == 0:
            return "0°"
        return f"{abs(x)}°{'E' if x > 0 else 'W'}"

    def latlab(y, _pos):
        y = int(round(y))
        if y == 0:
            return "0°"
        return f"{abs(y)}°{'N' if y > 0 else 'S'}"

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lonlab))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(latlab))
    for sp in ax.spines.values():
        sp.set_color("#888888")
        sp.set_linewidth(0.7)

    stroke = [patheffects.withStroke(linewidth=2.0, foreground="white")]
    rows_out = []
    for region, spec in REGIONS.items():
        color = spec["color"]
        cities = spec["cities"]
        idx = np.array([name_to_i[c] for c in cities], dtype=int)
        lons = np.array([COORDS[c][0] for c in cities])
        lats = np.array([COORDS[c][1] for c in cities])
        mean, width, height, angle = ellipse_params(lons, lats, spec["nstd"])
        ax.add_patch(
            Ellipse(
                xy=mean,
                width=width,
                height=height,
                angle=angle,
                fill=False,
                edgecolor=color,
                lw=1.35,
                ls=(0, (4, 2.4)),
                zorder=2,
            )
        )
        ax.scatter(
            lons,
            lats,
            s=28,
            c=color,
            edgecolors="white",
            linewidths=0.55,
            zorder=4,
        )
        for c, x, y in zip(cities, lons, lats):
            ax.annotate(
                c,
                (x, y),
                textcoords="offset points",
                xytext=(3.5, 2.6),
                fontsize=5.4,
                color="#111111",
                path_effects=stroke,
                zorder=5,
            )
        ranked = region_topics(X, topic_labels, idx, k=8)
        wx, wy = spec["words_xy"]
        y_cursor = wy
        for i, (phrase, w) in enumerate(ranked):
            fs = 11.5 - 0.55 * i
            fs = max(7.0, fs)
            weight = "bold" if i < 2 else "regular"
            txt = wrap_label(phrase, 24)
            ax.text(
                wx,
                y_cursor,
                txt,
                fontsize=fs,
                fontweight=weight,
                color=color,
                ha=spec["words_ha"],
                va="top",
                linespacing=0.92,
                zorder=6,
                path_effects=stroke,
                clip_on=True,
            )
            y_cursor -= 4.6 + 1.15 * txt.count("\n")
            rows_out.append({"region": region, "rank": i + 1, "topic": phrase, "weight": round(w, 4)})
        if region in {"Europe", "Oceania"}:
            ax.annotate(
                "",
                xy=(mean[0], mean[1] + 0.35 * height),
                xytext=(wx, wy),
                arrowprops=dict(arrowstyle="-", color="#444444", lw=0.55, shrinkA=2, shrinkB=6),
                zorder=3,
            )

    draw_scale(ax)
    fig.tight_layout()
    stem = out_dir / "fig_cluster_worldmap"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    fig.savefig(stem.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    pd.DataFrame(rows_out).to_csv(out_dir / "fig_cluster_worldmap_topics.csv", index=False, encoding="utf-8-sig")
    print(f"wrote {stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
