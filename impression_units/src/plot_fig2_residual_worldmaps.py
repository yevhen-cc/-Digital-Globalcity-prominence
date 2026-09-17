# -*- coding: utf-8 -*-
"""Fig. 2: standardized residual (residual_z) on world maps.

A Oxford / B Kearney / C GCIM — each city colored by residual_z from
Y = overall_S ~ X (inverted official rank). Positive = semantic above expected.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors, font_manager, patheffects
from matplotlib.colors import TwoSlopeNorm
from matplotlib.font_manager import FontProperties
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Polygon
from matplotlib.ticker import MultipleLocator

PIPE = Path(__file__).resolve().parents[1]
ROOT = PIPE.parent
RUN = PIPE / "output" / "pipeline" / "runs" / "unit_ctx_enlocal_tr_down_relabel_v1"
VIZ_MAIN = RUN / "viz_main_noexcl_ny_v2"
REG = VIZ_MAIN / "regression"
OUT = VIZ_MAIN / "figures"
LAND_JSON = ROOT / "data" / "ne_110m_land.geojson"
PANELS: list[dict] = []

TNR = "Times New Roman"
FONT_DIR = Path(r"C:\Windows\Fonts")
A4_W = 210 / 25.4
A4_H = 297 / 25.4
Z_STAR = 1.96

CMAP = colors.LinearSegmentedColormap.from_list(
    "residual_div",
    ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"],
    N=256,
)

# lon, lat — same 50-city set as cluster world map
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

def _build_panels(reg: Path) -> list[dict]:
    return [
        {
            "id": "oxford",
            "letter": "A",
            "title": "Oxford Economics GCI",
            "csv": reg / "oxford_residuals.csv",
            "stem": "fig2a_oxford_residual_z_worldmap",
        },
        {
            "id": "kearney",
            "letter": "B",
            "title": "Kearney GCI 2025",
            "csv": reg / "kearney_residuals.csv",
            "stem": "fig2b_kearney_residual_z_worldmap",
        },
        {
            "id": "gcim",
            "letter": "C",
            "title": "GCIM",
            "csv": reg / "gcim_residuals.csv",
            "stem": "fig2c_gcim_residual_z_worldmap",
        },
    ]

# Anchor / extreme cities; offsets avoid Europe–ME pile-ups
LABEL_XY: dict[str, tuple[float, float]] = {
    "Lagos": (8, -14),
    "Dubai": (10, 8),
    "Riyadh": (12, -14),
    "Rome": (-8, -16),
    "Cairo": (-18, -16),
    "Istanbul": (10, 12),
    "Stockholm": (8, 10),
    "London": (-38, 10),
    "New York": (10, 6),
    "Tokyo": (10, 6),
    "Singapore": (10, -12),
    "São Paulo": (10, -12),
    "Sydney": (10, -10),
    "Phoenix": (-10, -14),
    "Milan": (-36, 2),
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
            "font.size": 14,
            "axes.labelsize": 18,
            "axes.labelweight": "bold",
            "axes.titlesize": 18,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "axes.linewidth": 2.8,
            "xtick.major.width": 2.4,
            "ytick.major.width": 2.4,
            "xtick.major.size": 7.0,
            "ytick.major.size": 7.0,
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


def load_land() -> list[np.ndarray]:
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


def prepare_cities(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)[["city_name", "residual_z"]].copy()
    miss = [c for c in df["city_name"] if c not in COORDS]
    if miss:
        raise SystemExit(f"missing coords: {miss}")
    df["lon"] = df["city_name"].map(lambda c: COORDS[c][0])
    df["lat"] = df["city_name"].map(lambda c: COORDS[c][1])
    df["abs_z"] = df["residual_z"].abs()
    return df.sort_values("abs_z")  # large |z| on top


def draw_map(ax, land: list[np.ndarray], cities: pd.DataFrame, title: str, norm: TwoSlopeNorm):
    ax.set_facecolor("#f3f3f0")
    for ring in land:
        ax.add_patch(
            Polygon(ring, closed=True, facecolor="#deddd8", edgecolor="#c5c4be", lw=0.35, zorder=0)
        )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-62, 78)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(60))
    ax.yaxis.set_major_locator(MultipleLocator(30))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lonlab))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(latlab))
    ax.grid(True, color="#cfcfcf", lw=0.55, zorder=0)
    ax.set_xlabel("Longitude", fontproperties=fp(17, True), labelpad=8)
    ax.set_ylabel("Latitude", fontproperties=fp(17, True), labelpad=6)
    ax.tick_params(axis="both", labelsize=12, width=2.4, length=7.0, colors="#111111")
    for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        t.set_fontproperties(fp(12, True))
    for sp in ax.spines.values():
        sp.set_color("#111111")
        sp.set_linewidth(2.8)

    sizes = 55 + 95 * np.clip(cities["abs_z"].to_numpy() / 2.5, 0, 1)
    edge_w = np.where(cities["abs_z"] >= Z_STAR, 1.8, 0.7)
    sc = ax.scatter(
        cities["lon"],
        cities["lat"],
        c=cities["residual_z"],
        s=sizes,
        cmap=CMAP,
        norm=norm,
        edgecolors="#111111",
        linewidths=edge_w,
        zorder=4,
    )

    stroke = [patheffects.withStroke(linewidth=2.6, foreground="white")]
    for rec in cities.itertuples(index=False):
        name = str(rec.city_name)
        if name not in LABEL_XY and rec.abs_z < Z_STAR:
            continue
        off = LABEL_XY.get(name, (5, 4))
        ax.annotate(
            name,
            (rec.lon, rec.lat),
            textcoords="offset points",
            xytext=off,
            fontproperties=fp(9, True) if rec.abs_z >= Z_STAR else fp(8),
            color="#111111",
            path_effects=stroke,
            zorder=5,
            clip_on=True,
        )

    ax.set_title(title, fontproperties=fp(18, True), pad=10, loc="left")
    return sc


def save_fig(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), dpi=300)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.png')}")


def shared_norm(frames: list[pd.DataFrame]) -> TwoSlopeNorm:
    vmax = max(2.6, float(max(df["abs_z"].max() for df in frames)))
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def fig_panels_separate(land: list[np.ndarray], frames: dict[str, pd.DataFrame], norm: TwoSlopeNorm) -> None:
    for panel in PANELS:
        cities = frames[panel["id"]]
        fig = plt.figure(figsize=(A4_W, A4_H * 0.42))
        ax = fig.add_axes([0.10, 0.18, 0.78, 0.72])
        sc = draw_map(ax, land, cities, f"{panel['letter']}.  {panel['title']}", norm)
        cax = fig.add_axes([0.90, 0.22, 0.025, 0.62])
        cbar = fig.colorbar(sc, cax=cax)
        cbar.set_label("Standardized residual  z", fontproperties=fp(13, True), labelpad=10)
        cbar.ax.tick_params(labelsize=11, width=1.6, length=4.5)
        for t in cbar.ax.get_yticklabels():
            t.set_fontproperties(fp(11))
        fig.text(
            0.10,
            0.045,
            "Red: semantic score above model-expected · Blue: below  ·  Thick edge: |z| ≥ 1.96",
            fontproperties=fp(10),
            color="#333333",
        )
        save_fig(fig, OUT / panel["stem"])


def fig_combined(land: list[np.ndarray], frames: dict[str, pd.DataFrame], norm: TwoSlopeNorm) -> None:
    fig = plt.figure(figsize=(A4_W, A4_H))
    gs = GridSpec(
        3,
        1,
        figure=fig,
        hspace=0.32,
        left=0.11,
        right=0.86,
        top=0.955,
        bottom=0.08,
    )
    sc_last = None
    for i, panel in enumerate(PANELS):
        ax = fig.add_subplot(gs[i])
        sc_last = draw_map(ax, land, frames[panel["id"]], f"{panel['letter']}.  {panel['title']}", norm)
        if i < 2:
            ax.set_xlabel("")
    cax = fig.add_axes([0.885, 0.30, 0.028, 0.40])
    cbar = fig.colorbar(sc_last, cax=cax)
    cbar.set_label("Standardized residual  z", fontproperties=fp(14, True), labelpad=12)
    cbar.ax.tick_params(labelsize=12, width=1.8, length=5.0)
    for t in cbar.ax.get_yticklabels():
        t.set_fontproperties(fp(12))
    fig.text(
        0.11,
        0.018,
        "Red: semantic above expected · Blue: below  ·  Thick edge: |z| ≥ 1.96",
        fontproperties=fp(11),
        color="#333333",
    )
    save_fig(fig, OUT / "fig2_residual_z_worldmaps")


def main() -> None:
    global REG, OUT, PANELS
    ap = argparse.ArgumentParser(description="Fig.2 residual world maps")
    ap.add_argument("--reg-dir", type=Path, default=REG)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    REG = args.reg_dir
    OUT = args.out_dir
    PANELS = _build_panels(REG)

    _style()
    if not LAND_JSON.exists():
        raise SystemExit(f"missing land file: {LAND_JSON}")
    land = load_land()
    frames = {p["id"]: prepare_cities(p["csv"]) for p in PANELS}
    norm = shared_norm(list(frames.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    fig_panels_separate(land, frames, norm)
    fig_combined(land, frames, norm)


if __name__ == "__main__":
    main()
