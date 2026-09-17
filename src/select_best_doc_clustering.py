"""
Data-driven HDBSCAN model selection for document topics.

Fixes the old bias: selection_score used to reward |n_topics - 30|,
which made larger min_cluster_size look artificially better.

This script:
  1) fixes SBERT embeddings
  2) fits UMAP once
  3) sweeps HDBSCAN (eom + leaf, mcs grid)
  4) ranks by interpretable metrics (no target topic count)

Usage:
  .\\.venv\\Scripts\\python.exe impression_units\\src\\select_best_doc_clustering.py --run-id best_select_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR
from typing import Any

import numpy as np
import yaml

DEFAULT_CFG = CONFIGS_DIR / "doc_bertopic.yaml"
DEFAULT_EMB = PIPE / "output" / "doc_bertopic" / "runs" / "full_v1" / "embeddings.npy"
OUTPUT_ROOT = PIPE / "output" / "doc_bertopic"


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def metrics_for_labels(
    labels: np.ndarray,
    emb_hi: np.ndarray,
    emb_lo: np.ndarray,
) -> dict[str, Any]:
    from sklearn.metrics import silhouette_score

    labels = np.asarray(labels)
    n = len(labels)
    n_out = int((labels == -1).sum())
    outlier_ratio = n_out / n if n else 1.0
    clustered = labels != -1
    uniq = sorted(set(labels[clustered].tolist())) if clustered.any() else []
    n_topics = len(uniq)

    sizes = np.array([(labels == t).sum() for t in uniq], dtype=float) if uniq else np.array([])
    if len(sizes):
        size_cv = float(sizes.std() / sizes.mean()) if sizes.mean() > 0 else None
        min_size = int(sizes.min())
        max_size = int(sizes.max())
        mega_ratio = float(sizes.max() / sizes.sum())
    else:
        size_cv, min_size, max_size, mega_ratio = None, 0, 0, 1.0

    # Silhouette on original SBERT space (cosine) — subsample for speed
    sil_hi = None
    if clustered.sum() >= 20 and n_topics >= 2:
        idx = np.where(clustered)[0]
        if len(idx) > 4000:
            rng = np.random.default_rng(42)
            idx = rng.choice(idx, size=4000, replace=False)
        try:
            sil_hi = float(
                silhouette_score(
                    emb_hi[idx],
                    labels[idx],
                    metric="cosine",
                    sample_size=min(len(idx), 2500),
                )
            )
        except Exception:
            sil_hi = None

    # Silhouette on UMAP space (euclidean)
    sil_lo = None
    if clustered.sum() >= 20 and n_topics >= 2:
        idx = np.where(clustered)[0]
        if len(idx) > 4000:
            rng = np.random.default_rng(42)
            idx = rng.choice(idx, size=4000, replace=False)
        try:
            sil_lo = float(
                silhouette_score(
                    emb_lo[idx],
                    labels[idx],
                    metric="euclidean",
                    sample_size=min(len(idx), 2500),
                )
            )
        except Exception:
            sil_lo = None

    # DBCV on UMAP space (native for density clustering)
    dbcv = None
    if clustered.sum() >= 20 and n_topics >= 2:
        try:
            from hdbscan.validity import validity_index

            # validity_index expects noise as -1 already
            dbcv = float(validity_index(emb_lo.astype(np.float64), labels, metric="euclidean"))
        except Exception as exc:
            dbcv = None
            dbcv_error = str(exc)
        else:
            dbcv_error = None
    else:
        dbcv_error = "too_few_clusters_or_points"

    # --- Interpretable composite (NO target n_topics) ---
    # Higher is better.
    sil = sil_hi if sil_hi is not None else (sil_lo if sil_lo is not None else 0.0)
    db = dbcv if dbcv is not None else 0.0
    cv_pen = min(size_cv if size_cv is not None else 3.0, 3.0)
    mega_pen = max(0.0, mega_ratio - 0.35)  # penalize only if one topic >35% of clustered mass
    # Soft feasibility: extremely few/many topics get a mild penalty (not a target)
    if n_topics < 5:
        extreme_pen = (5 - n_topics) * 0.15
    elif n_topics > 150:
        extreme_pen = (n_topics - 150) / 150 * 0.3
    else:
        extreme_pen = 0.0

    score = (
        2.0 * sil
        + 1.5 * (1.0 - outlier_ratio)
        + 1.0 * db
        - 0.5 * cv_pen
        - 1.0 * mega_pen
        - extreme_pen
    )

    return {
        "n_documents": n,
        "n_topics": n_topics,
        "n_outliers": n_out,
        "outlier_ratio": round(outlier_ratio, 4),
        "silhouette_sbert_cosine": round(sil_hi, 4) if sil_hi is not None else None,
        "silhouette_umap_euclidean": round(sil_lo, 4) if sil_lo is not None else None,
        "dbcv_umap": round(dbcv, 4) if dbcv is not None else None,
        "dbcv_error": dbcv_error,
        "min_topic_size": min_size,
        "max_topic_size": max_size,
        "topic_size_cv": round(size_cv, 4) if size_cv is not None else None,
        "mega_topic_ratio": round(mega_ratio, 4),
        "selection_score": round(float(score), 4),
        "score_formula": (
            "2*sil_sbert + 1.5*(1-outlier) + 1*DBCV "
            "- 0.5*min(size_cv,3) - mega(>35%) - extreme_n_topics; "
            "NO target topic count"
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    ap.add_argument("--run-id", type=str, default="best_select_v1")
    ap.add_argument("--mcs-min", type=int, default=5)
    ap.add_argument("--mcs-max", type=int, default=100)
    ap.add_argument("--mcs-step", type=int, default=5)
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_cfg(args.config)
    out_dir = OUTPUT_ROOT / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    emb_hi = np.load(args.embeddings)
    print(f"embeddings: {args.embeddings} shape={emb_hi.shape}")

    from umap import UMAP
    from hdbscan import HDBSCAN

    umap_cfg = dict(cfg["umap"])
    print(f"Fit UMAP once: {umap_cfg}")
    umap_model = UMAP(**umap_cfg)
    emb_lo = umap_model.fit_transform(emb_hi)
    np.save(out_dir / "umap_embeddings.npy", emb_lo)

    methods = ["eom", "leaf"]
    mcs_list = list(range(args.mcs_min, args.mcs_max + 1, args.mcs_step))
    trials: list[dict] = []
    best = None  # (labels, metrics, hp)

    for method in methods:
        for mcs in mcs_list:
            hp = {
                "min_cluster_size": mcs,
                "cluster_selection_method": method,
                "metric": "euclidean",
                "prediction_data": True,
            }
            label = f"mcs{mcs}_{method}"
            print(f">>> {label}", flush=True)
            clusterer = HDBSCAN(**hp)
            labels = clusterer.fit_predict(emb_lo)
            metrics = metrics_for_labels(labels, emb_hi, emb_lo)
            row = {"run_name": label, **hp, **metrics}
            trials.append(row)
            print(
                f"    topics={row['n_topics']} out={row['outlier_ratio']} "
                f"sil={row['silhouette_sbert_cosine']} dbcv={row['dbcv_umap']} "
                f"score={row['selection_score']}",
                flush=True,
            )
            if best is None or row["selection_score"] > best[1]["selection_score"]:
                best = (labels.copy(), row, hp)

    assert best is not None
    best_labels, best_row, best_hp = best

    # Also report "elbow-like" candidates: top by DBCV, top by silhouette, top by coverage
    def top_by(key: str, k: int = 5):
        valid = [t for t in trials if t.get(key) is not None]
        return sorted(valid, key=lambda x: x[key], reverse=True)[:k]

    summary = {
        "run_id": args.run_id,
        "embeddings": str(args.embeddings),
        "umap": umap_cfg,
        "grid": {"mcs": mcs_list, "methods": methods},
        "selection_policy": {
            "description": (
                "Maximize interpretable quality without fixing topic count. "
                "Score combines SBERT silhouette, coverage (1-outlier), DBCV, "
                "and penalties for size imbalance / mega-topic / extreme n_topics."
            ),
            "formula": best_row["score_formula"],
            "why_not_old_score": (
                "Old score penalized |n_topics-30|, which systematically favored "
                "larger min_cluster_size even when clusters were coarser."
            ),
        },
        "best": best_row,
        "runners_up": sorted(trials, key=lambda x: -x["selection_score"])[:10],
        "top_by_dbcv": [
            {k: t[k] for k in ("run_name", "n_topics", "dbcv_umap", "selection_score", "outlier_ratio")}
            for t in top_by("dbcv_umap")
        ],
        "top_by_silhouette": [
            {
                k: t[k]
                for k in (
                    "run_name",
                    "n_topics",
                    "silhouette_sbert_cosine",
                    "selection_score",
                    "outlier_ratio",
                )
            }
            for t in top_by("silhouette_sbert_cosine")
        ],
        "top_by_coverage": sorted(trials, key=lambda x: x["outlier_ratio"])[:5],
        "all_trials": trials,
    }

    (out_dir / "model_selection_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # flat csv
    import csv

    keys = [
        "run_name",
        "min_cluster_size",
        "cluster_selection_method",
        "n_topics",
        "n_outliers",
        "outlier_ratio",
        "silhouette_sbert_cosine",
        "silhouette_umap_euclidean",
        "dbcv_umap",
        "topic_size_cv",
        "mega_topic_ratio",
        "min_topic_size",
        "max_topic_size",
        "selection_score",
    ]
    with (out_dir / "model_selection_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for t in sorted(trials, key=lambda x: -x["selection_score"]):
            w.writerow(t)

    np.save(out_dir / "best_labels.npy", best_labels)
    (out_dir / "best_params.json").write_text(
        json.dumps({"hdbscan": best_hp, "metrics": best_row}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # human-readable explanation
    expl = [
        f"Selected run: {best_row['run_name']}",
        f"  n_topics = {best_row['n_topics']} (data-driven; not pre-set)",
        f"  selection_score = {best_row['selection_score']}",
        f"  SBERT silhouette = {best_row['silhouette_sbert_cosine']}",
        f"  DBCV(UMAP) = {best_row['dbcv_umap']}",
        f"  outlier_ratio = {best_row['outlier_ratio']}",
        f"  topic-size CV = {best_row['topic_size_cv']}; mega-topic share = {best_row['mega_topic_ratio']}",
        "",
        "Notes:",
        "1) No |n_topics-30| bonus, so fewer topics do not automatically score higher.",
        "2) Higher silhouette: tighter within topics, larger gaps between topics.",
        "3) DBCV is for density clustering; higher is a clearer density structure.",
        "4) Low outlier ratio: more documents assigned; too high means over-fragmented or too strict.",
        "5) Size CV / mega share penalise one giant topic.",
        "6) The topic count is a by-product of the selected quality scores.",
    ]
    (out_dir / "best_explanation.txt").write_text("\n".join(expl), encoding="utf-8")
    print("\n".join(expl))
    print(f"\nSaved: {out_dir / 'model_selection_report.json'}")
    print(f"Table: {out_dir / 'model_selection_table.csv'}")


if __name__ == "__main__":
    main()
