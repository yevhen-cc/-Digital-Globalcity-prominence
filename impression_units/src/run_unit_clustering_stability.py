# -*- coding: utf-8 -*-
"""Stability / concordance for unit_ctx_enlocal_tr_v1 topic clustering.

Re-embeds with the same EXP-004 settings, re-runs neighborhood HDBSCAN
settings, and reports pairwise ARI/NMI (non-noise intersection).

Writes ONLY to a new run dir; never overwrites unit_ctx_enlocal_tr_v1.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE / "src"))

from run_bertopic_units import load_cfg, load_units  # noqa: E402
from select_best_doc_clustering import metrics_for_labels  # noqa: E402
from select_best_unit_clustering import encode_local, write_trials_csv  # noqa: E402
from unit_ctx_common import encode_unit_mean_sentences  # noqa: E402

SRC_RUN = PIPE / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1"
OUT_DEFAULT = PIPE / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1_stability"
CFG = PIPE / "configs" / "bertopic.yaml"

# Neighborhood + coarse cuts from original model_selection_table Top-5 (+ leaf twin)
TRIALS = [
    ("mcs20_eom", 20, "eom"),
    ("mcs25_eom", 25, "eom"),
    ("mcs20_leaf", 20, "leaf"),
    ("mcs25_leaf", 25, "leaf"),
    ("mcs50_leaf", 50, "leaf"),
    ("mcs100_eom", 100, "eom"),
]


def load_original_labels(docs: list[str], src: Path) -> np.ndarray:
    """Align unique_unit_topics.jsonl to docs_order."""
    path = src / "unique_unit_topics.jsonl"
    m: dict[str, int] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m[(r.get("unit") or "").strip().lower()] = int(r["topic_id"])
    labs = np.array([m.get(d.strip().lower(), -1) for d in docs], dtype=int)
    miss = int(np.sum(labs < -1))  # unused
    n_hit = int(np.sum([(d.strip().lower() in m) for d in docs]))
    print(f"original labels aligned: {n_hit}/{len(docs)} docs; outliers={(labs < 0).sum()}", flush=True)
    if n_hit < len(docs):
        missing = [d for d in docs if d.strip().lower() not in m][:5]
        print(f"  warn missing examples: {missing}", flush=True)
    return labs


def concordance(a: np.ndarray, b: np.ndarray) -> dict:
    """Scores on intersection of non-noise points; also full-label ARI."""
    both = (a >= 0) & (b >= 0)
    n_both = int(both.sum())
    out = {
        "n_a_clustered": int((a >= 0).sum()),
        "n_b_clustered": int((b >= 0).sum()),
        "n_both_clustered": n_both,
        "frac_both_clustered": round(n_both / len(a), 4) if len(a) else 0.0,
        "ari_full": round(float(adjusted_rand_score(a, b)), 4),
        "nmi_full": round(float(normalized_mutual_info_score(a, b)), 4),
        "ami_full": round(float(adjusted_mutual_info_score(a, b)), 4),
    }
    if n_both >= 10:
        out["ari_nonnoise"] = round(float(adjusted_rand_score(a[both], b[both])), 4)
        out["nmi_nonnoise"] = round(float(normalized_mutual_info_score(a[both], b[both])), 4)
        out["ami_nonnoise"] = round(float(adjusted_mutual_info_score(a[both], b[both])), 4)
        out["n_topics_a_on_both"] = int(len(set(a[both].tolist())))
        out["n_topics_b_on_both"] = int(len(set(b[both].tolist())))
    else:
        out["ari_nonnoise"] = None
        out["nmi_nonnoise"] = None
        out["ami_nonnoise"] = None
        out["n_topics_a_on_both"] = None
        out["n_topics_b_on_both"] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-run", type=Path, default=SRC_RUN)
    ap.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--config", type=Path, default=CFG)
    ap.add_argument("--reuse-embeddings", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    src = args.src_run
    out = args.out_dir
    if out.resolve() == src.resolve():
        raise SystemExit("refusing to write into the source run directory")
    out.mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    (out / "README.md").write_text(
        "# unit_ctx_enlocal_tr_v1_stability\n\n"
        "Re-embed + neighborhood HDBSCAN concordance for mcs20_eom trust check.\n"
        "Does not overwrite `unit_ctx_enlocal_tr_v1`.\n",
        encoding="utf-8",
    )

    docs = json.loads((src / "docs_order.json").read_text(encoding="utf-8"))
    units_path = src / "units_filtered.jsonl"
    rows = load_units(units_path)
    print(f"docs={len(docs)} occurrence_rows={len(rows)}", flush=True)

    cfg = load_cfg(args.config)
    emb_path = out / "embeddings.npy"
    umap_path = out / "umap_embeddings.npy"
    emb_meta_path = out / "embed_meta.json"

    if args.reuse_embeddings and emb_path.exists() and np.load(emb_path).shape[0] == len(docs):
        print(f"reuse {emb_path}", flush=True)
        emb_hi = np.load(emb_path)
        emb_meta = json.loads(emb_meta_path.read_text(encoding="utf-8")) if emb_meta_path.exists() else {}
    else:
        batch = int(cfg.get("embedding_batch_size", 64))
        model_name = cfg["embedding_model"]

        def _enc(texts, batch_size=batch):
            return encode_local(texts, model_name, batch_size)

        print("embed unique units via mean≤5 source_sentences (mask_cities=True)...", flush=True)
        emb_hi, emb_meta = encode_unit_mean_sentences(
            docs, rows, _enc, mask_cities=True, max_sents=5, batch_size=batch
        )
        np.save(emb_path, emb_hi)
        emb_meta_path.write_text(json.dumps(emb_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"embed_meta={emb_meta}", flush=True)

    from hdbscan import HDBSCAN
    from umap import UMAP

    umap_cfg = dict(cfg["umap"])
    if args.reuse_embeddings and umap_path.exists() and np.load(umap_path).shape[0] == len(docs):
        print(f"reuse {umap_path}", flush=True)
        emb_lo = np.load(umap_path)
    else:
        print(f"UMAP once: {umap_cfg}", flush=True)
        emb_lo = UMAP(**umap_cfg).fit_transform(emb_hi)
        np.save(umap_path, emb_lo)

    # original published labels
    orig = load_original_labels(docs, src)
    np.save(out / "labels" / "original_mcs20_eom.npy", orig)

    label_map: dict[str, np.ndarray] = {"original_mcs20_eom": orig}
    trials = []
    for name, mcs, method in TRIALS:
        hp = {
            "min_cluster_size": mcs,
            "cluster_selection_method": method,
            "metric": "euclidean",
            "prediction_data": False,
        }
        print(f"HDBSCAN {name}...", flush=True)
        labs = HDBSCAN(**hp).fit_predict(emb_lo).astype(int)
        np.save(out / "labels" / f"{name}.npy", labs)
        label_map[name] = labs
        metrics = metrics_for_labels(labs, emb_hi, emb_lo)
        row = {"run_name": name, **hp, **metrics}
        trials.append(row)
        print(
            f"  {name:16s} K={row['n_topics']:3d} out={row['outlier_ratio']:.3f} "
            f"sil={row['silhouette_sbert_cosine']} dbcv={row['dbcv_umap']} "
            f"score={row['selection_score']}",
            flush=True,
        )

    write_trials_csv(out / "stability_selection_table.csv", trials)

    # pairwise concordance
    names = list(label_map.keys())
    pairs = []
    for a, b in combinations(names, 2):
        c = concordance(label_map[a], label_map[b])
        pairs.append({"a": a, "b": b, **c})
        print(
            f"concordance {a} vs {b}: ARI_nn={c['ari_nonnoise']} NMI_nn={c['nmi_nonnoise']} "
            f"both={c['n_both_clustered']}",
            flush=True,
        )

    with (out / "label_concordance.csv").open("w", encoding="utf-8-sig", newline="") as f:
        keys = list(pairs[0].keys())
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(pairs)

    # focus summary vs original + vs mcs20_eom rerun
    focus = [p for p in pairs if "original_mcs20_eom" in (p["a"], p["b"]) or set((p["a"], p["b"])) == {"mcs20_eom", "mcs25_eom"}]
    best = max(trials, key=lambda r: r["selection_score"])
    report = {
        "source_run": str(src),
        "out_dir": str(out),
        "n_docs": len(docs),
        "embed_meta": emb_meta,
        "umap": umap_cfg,
        "trials": trials,
        "best_by_score_on_rerun": best,
        "score_still_picks_mcs20_eom": best["run_name"] == "mcs20_eom",
        "concordance_pairs": pairs,
        "success_criteria": {
            "neighbor_ari_nonnoise_ge_0.5": None,
            "rerun_vs_original_ari_nonnoise_ge_0.5": None,
        },
        "notes": [
            "ARI/NMI_nonnoise = intersection of points clustered (label>=0) in both partitions.",
            "UMAP random_state=42; HDBSCAN is deterministic given emb_lo.",
            "Re-embedding may differ slightly from the 2026-08-30 run if HF snapshot/order differs.",
        ],
    }
    # fill success flags
    def find_pair(x, y):
        for p in pairs:
            if {p["a"], p["b"]} == {x, y}:
                return p
        return None

    p_nb = find_pair("mcs20_eom", "mcs25_eom")
    p_orig = find_pair("original_mcs20_eom", "mcs20_eom")
    if p_nb and p_nb["ari_nonnoise"] is not None:
        report["success_criteria"]["neighbor_ari_nonnoise_ge_0.5"] = p_nb["ari_nonnoise"] >= 0.5
        report["neighbor_mcs20_vs_mcs25"] = p_nb
    if p_orig and p_orig["ari_nonnoise"] is not None:
        report["success_criteria"]["rerun_vs_original_ari_nonnoise_ge_0.5"] = p_orig["ari_nonnoise"] >= 0.5
        report["rerun_vs_original"] = p_orig

    (out / "stability_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # human summary
    lines = [
        "# Clustering stability report",
        "",
        f"- Source: `{src.name}`",
        f"- Docs: {len(docs)}",
        f"- Best score on re-run among trials: **{best['run_name']}** (score={best['selection_score']})",
        f"- Still picks mcs20_eom: **{best['run_name'] == 'mcs20_eom'}**",
        "",
        "## Key concordance (non-noise ARI / NMI)",
        "",
        "| A | B | ARI_nn | NMI_nn | n_both |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for p in pairs:
        if p["a"].startswith("original") or p["b"].startswith("original") or (
            p["a"].startswith("mcs20") or p["a"].startswith("mcs25")
        ) and (p["b"].startswith("mcs20") or p["b"].startswith("mcs25") or p["b"].startswith("mcs50")):
            lines.append(
                f"| {p['a']} | {p['b']} | {p['ari_nonnoise']} | {p['nmi_nonnoise']} | {p['n_both_clustered']} |"
            )
    lines.extend(
        [
            "",
            "## Success criteria",
            "",
            f"- neighbor mcs20_eom vs mcs25_eom ARI_nn ≥ 0.5: "
            f"**{report['success_criteria']['neighbor_ari_nonnoise_ge_0.5']}**",
            f"- re-run mcs20_eom vs original labels ARI_nn ≥ 0.5: "
            f"**{report['success_criteria']['rerun_vs_original_ari_nonnoise_ge_0.5']}**",
            "",
            "Files: `label_concordance.csv`, `stability_selection_table.csv`, `labels/*.npy`, `embeddings.npy`.",
        ]
    )
    (out / "STABILITY_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'STABILITY_SUMMARY.md'}", flush=True)
    print(f"wrote {out / 'stability_report.json'}", flush=True)


if __name__ == "__main__":
    main()
