# -*- coding: utf-8 -*-
"""Cross-algorithm clustering concordance vs HDBSCAN mcs20_eom.

Reuses embeddings from unit_ctx_enlocal_tr_v1_stability (no re-embed).
Does not overwrite unit_ctx_enlocal_tr_v1.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering, Birch, KMeans, MiniBatchKMeans
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

PIPE = Path(__file__).resolve().parents[1]
STAB = PIPE / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1_stability"
OUT = STAB / "alt_algorithms"
REF_NAME = "mcs20_eom"
K_REF = 68
KS = (38, 61, 68)  # coarse / neighbor / matched


def scores(a: np.ndarray, b: np.ndarray) -> dict:
    return {
        "ari": round(float(adjusted_rand_score(a, b)), 4),
        "nmi": round(float(normalized_mutual_info_score(a, b)), 4),
        "ami": round(float(adjusted_mutual_info_score(a, b)), 4),
        "n": int(len(a)),
        "n_topics_a": int(len(set(a.tolist()))),
        "n_topics_b": int(len(set(b.tolist()))),
    }


def fit_labels(name: str, X: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    if name == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    if name == "minibatch_kmeans":
        return MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=1024, n_init=10).fit_predict(X)
    if name == "agglomerative_ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    if name == "agglomerative_average":
        return AgglomerativeClustering(n_clusters=k, linkage="average", metric="euclidean").fit_predict(X)
    if name == "gmm":
        return GaussianMixture(n_components=k, covariance_type="full", random_state=seed, max_iter=200).fit_predict(X)
    if name == "birch":
        # threshold tuned so ~k clusters; fall back to n_clusters if available
        try:
            return Birch(n_clusters=k, threshold=0.5).fit_predict(X)
        except TypeError:
            return Birch(n_clusters=k).fit_predict(X)
    raise ValueError(name)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "labels").mkdir(exist_ok=True)

    emb_lo = np.load(STAB / "umap_embeddings.npy")
    emb_hi = np.load(STAB / "embeddings.npy")
    ref = np.load(STAB / "labels" / f"{REF_NAME}.npy").astype(int)
    mask = ref >= 0
    n_nn = int(mask.sum())
    print(f"ref={REF_NAME} n={len(ref)} clustered={n_nn} K_ref={len(set(ref[mask].tolist()))}", flush=True)

    algos = [
        "kmeans",
        "minibatch_kmeans",
        "agglomerative_ward",
        "agglomerative_average",
        "gmm",
        "birch",
    ]
    spaces = {
        "umap5": emb_lo,
        # SBERT only for scalable algos (avoid O(n^2) ward on 384-d full set cost/time)
        "sbert": emb_hi,
    }
    sbert_ok = {"kmeans", "minibatch_kmeans", "gmm", "birch"}

    rows = []
    for space, Xfull in spaces.items():
        for algo in algos:
            if space == "sbert" and algo not in sbert_ok:
                continue
            for k in KS:
                for protocol in ("fit_all_eval_nonnoise", "fit_nonnoise"):
                    t0 = time.time()
                    try:
                        if protocol == "fit_nonnoise":
                            labs_sub = fit_labels(algo, Xfull[mask], k)
                            # expand to full length with -1 on noise
                            labs = np.full(len(ref), -1, dtype=int)
                            labs[mask] = labs_sub
                            ev = scores(ref[mask], labs_sub)
                            sil = None
                            if k >= 2 and len(labs_sub) > k:
                                sil = round(float(silhouette_score(Xfull[mask], labs_sub, metric="euclidean", sample_size=min(3000, len(labs_sub)), random_state=42)), 4)
                        else:
                            labs = fit_labels(algo, Xfull, k).astype(int)
                            ev = scores(ref[mask], labs[mask])
                            sil = None
                            if k >= 2:
                                sil = round(float(silhouette_score(Xfull[mask], labs[mask], metric="euclidean", sample_size=min(3000, int(mask.sum())), random_state=42)), 4)
                        dt = round(time.time() - t0, 2)
                        stem = f"{space}__{algo}__k{k}__{protocol}"
                        np.save(OUT / "labels" / f"{stem}.npy", labs)
                        row = {
                            "space": space,
                            "algorithm": algo,
                            "k": k,
                            "protocol": protocol,
                            "seconds": dt,
                            "silhouette_euclid_on_eval": sil,
                            **{f"vs_{REF_NAME}_{m}": ev[m] for m in ("ari", "nmi", "ami", "n", "n_topics_a", "n_topics_b")},
                        }
                        rows.append(row)
                        print(
                            f"{stem:55s} ARI={ev['ari']:.4f} NMI={ev['nmi']:.4f} sil={sil}  ({dt}s)",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"FAIL {space} {algo} k={k} {protocol}: {exc}", flush=True)
                        rows.append(
                            {
                                "space": space,
                                "algorithm": algo,
                                "k": k,
                                "protocol": protocol,
                                "seconds": None,
                                "error": str(exc),
                            }
                        )

    # write CSV
    keys = [
        "space",
        "algorithm",
        "k",
        "protocol",
        "seconds",
        "silhouette_euclid_on_eval",
        f"vs_{REF_NAME}_ari",
        f"vs_{REF_NAME}_nmi",
        f"vs_{REF_NAME}_ami",
        f"vs_{REF_NAME}_n",
        f"vs_{REF_NAME}_n_topics_a",
        f"vs_{REF_NAME}_n_topics_b",
        "error",
    ]
    with (OUT / "alt_algorithm_concordance.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # focus: umap, k=68, fit_nonnoise
    focus = [
        r
        for r in rows
        if r.get("space") == "umap5" and r.get("k") == K_REF and r.get("protocol") == "fit_nonnoise" and "error" not in r
    ]
    focus_sorted = sorted(focus, key=lambda r: -float(r.get(f"vs_{REF_NAME}_ari") or -1))

    summary = {
        "reference": REF_NAME,
        "n_docs": int(len(ref)),
        "n_nonnoise": n_nn,
        "protocols": {
            "fit_nonnoise": "Fit alt algorithm only on HDBSCAN-clustered units; ARI vs HDBSCAN on that set.",
            "fit_all_eval_nonnoise": "Fit on all units; evaluate ARI only on HDBSCAN non-noise subset.",
        },
        "focus_umap_k68_fit_nonnoise": focus_sorted,
        "pass_ari_ge_0.5": {
            r["algorithm"]: float(r[f"vs_{REF_NAME}_ari"]) >= 0.5 for r in focus_sorted
        },
        "pass_ari_ge_0.3": {
            r["algorithm"]: float(r[f"vs_{REF_NAME}_ari"]) >= 0.3 for r in focus_sorted
        },
    }
    (OUT / "alt_algorithm_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# Cross-algorithm concordance vs HDBSCAN mcs20_eom",
        "",
        "Space: primarily **UMAP-5** (same as HDBSCAN). Also SBERT for scalable methods.",
        "",
        "## Primary protocol: fit on non-noise units, K=68, UMAP-5",
        "",
        "| Algorithm | ARI | NMI | AMI | sil |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in focus_sorted:
        lines.append(
            f"| {r['algorithm']} | {r[f'vs_{REF_NAME}_ari']} | {r[f'vs_{REF_NAME}_nmi']} | "
            f"{r[f'vs_{REF_NAME}_ami']} | {r.get('silhouette_euclid_on_eval')} |"
        )
    lines.extend(
        [
            "",
            f"ARI≥0.5 pass: `{summary['pass_ari_ge_0.5']}`",
            f"ARI≥0.3 pass: `{summary['pass_ari_ge_0.3']}`",
            "",
            "Full table: `alt_algorithm_concordance.csv`.",
            "Note: k-means/GMM force every point into a cluster and optimize different criteria than HDBSCAN density clustering; moderate ARI can still support shared coarse structure.",
        ]
    )
    (OUT / "ALT_ALGORITHMS_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'ALT_ALGORITHMS_SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
