# -*- coding: utf-8 -*-
"""Sweep HDBSCAN on filtered impression units; pick best without a target K.

Score = same unbiased formula as select_best_doc_clustering.py
(SBERT silhouette + coverage + DBCV − size imbalance). No |n−37| or |n−30|.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

import numpy as np

sys.path.insert(0, str(SRC_DIR))

from filter_units_modobj import is_boilerplate, load_city_parts  # noqa: E402
from run_bertopic_units import load_cfg, load_units, unique_corpus  # noqa: E402
from select_best_doc_clustering import metrics_for_labels  # noqa: E402
from unit_ctx_common import (  # noqa: E402
    build_embed_texts_for_units,
    encode_unit_mean_sentences,
)


def hf_minilm_path(emb_name: str) -> Path:
    cache = Path.home() / ".cache" / "huggingface" / "hub"
    slug = "models--" + emb_name.replace("/", "--")
    snaps = cache / slug / "snapshots"
    if not snaps.exists():
        raise FileNotFoundError(f"no local HF snapshot for {emb_name} under {snaps}")
    cands = [p for p in snaps.iterdir() if p.is_dir()]
    if not cands:
        raise FileNotFoundError(f"empty snapshots for {emb_name}")
    return sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)[0]


def encode_local(docs: list[str], model_name: str, batch_size: int) -> np.ndarray:
    """Mean-pool MiniLM from the local HF cache; skip SentenceTransformer Hub HEAD calls."""
    from run_geo_ablation_bertopic import MiniLMEncoder

    path = hf_minilm_path(model_name)
    print(f"encode {len(docs)} units from local snapshot {path}", flush=True)
    enc = MiniLMEncoder(str(path))
    return np.asarray(
        enc.encode(docs, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    )


def write_trials_csv(path: Path, trials: list[dict]) -> None:
    keys = [
        "run_name", "min_cluster_size", "cluster_selection_method", "n_topics",
        "n_outliers", "outlier_ratio", "silhouette_sbert_cosine",
        "silhouette_umap_euclidean", "dbcv_umap", "topic_size_cv",
        "mega_topic_ratio", "min_topic_size", "max_topic_size", "selection_score",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for t in sorted(trials, key=lambda x: -x["selection_score"]):
            w.writerow(t)

DEFAULT_UNITS = PIPE / "output" / "latest" / "units.jsonl"
DEFAULT_CFG = CONFIGS_DIR / "bertopic.yaml"
OUTPUT_ROOT = PIPE / "output" / "bertopic"


def assign_nearest(docs: list[str], labels: np.ndarray, emb: np.ndarray, rest: list[str], rest_emb: np.ndarray) -> dict[str, int]:
    mapping = {d.lower(): int(lb) for d, lb in zip(docs, labels)}
    if not rest:
        return mapping
    ids = sorted({int(x) for x in labels if int(x) >= 0})
    if not ids:
        return mapping
    cents = []
    for tid in ids:
        mask = labels == tid
        cents.append(emb[mask].mean(axis=0))
    cents = np.stack(cents)
    cents /= np.clip(np.linalg.norm(cents, axis=1, keepdims=True), 1e-9, None)
    rest_n = rest_emb / np.clip(np.linalg.norm(rest_emb, axis=1, keepdims=True), 1e-9, None)
    hits = rest_n @ cents.T
    for text, j in zip(rest, hits.argmax(axis=1)):
        mapping[text.lower()] = ids[int(j)]
    return mapping


def export_topics(docs: list[str], labels: np.ndarray, freq: dict[str, int], out_dir: Path) -> list[dict]:
    buckets: dict[int, Counter[str]] = defaultdict(Counter)
    for doc, tid in zip(docs, labels):
        buckets[int(tid)][doc] += freq.get(doc.lower(), 1)
    rows = []
    for tid in sorted(buckets):
        if tid < 0:
            continue
        ranked = buckets[tid].most_common(20)
        others = set()
        for oid, ctr in buckets.items():
            if oid == tid or oid < 0:
                continue
            others.update(u.lower() for u, _ in ctr.most_common(20))
        distinctive = [u for u, _ in ranked if u.lower() not in others]
        name_bits = [u for u, _ in ranked[:4]]
        rows.append(
            {
                "topic_id": tid,
                "name": f"{tid}_{'_'.join(name_bits)}",
                "n_unique_units": int(sum(1 for t in labels if int(t) == tid)),
                "n_occurrences": int(sum(c for _, c in buckets[tid].items())),
                "representative_keywords": [{"unit": u, "score": float(c)} for u, c in ranked],
                "top_units_by_freq": [{"unit": u, "freq": c} for u, c in ranked],
                "distinctive_head": distinctive[:8],
            }
        )
    (out_dir / "topics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "topics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["topic_id", "name", "n_unique_units", "n_occurrences", "top_units"],
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "topic_id": r["topic_id"],
                    "name": r["name"],
                    "n_unique_units": r["n_unique_units"],
                    "n_occurrences": r["n_occurrences"],
                    "top_units": ", ".join(x["unit"] for x in r["top_units_by_freq"][:8]),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=Path, default=DEFAULT_UNITS)
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--run-id", type=str, default="unit_select_v1")
    ap.add_argument("--min-unit-freq", type=int, default=2)
    ap.add_argument("--mcs-min", type=int, default=15)
    ap.add_argument("--mcs-max", type=int, default=100)
    ap.add_argument("--mcs-step", type=int, default=5)
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument(
        "--embed-field",
        choices=["unit", "sentence"],
        default="unit",
        help="unit=isolated phrase (baseline A); sentence=source_sentence (EXP-004 B)",
    )
    ap.add_argument(
        "--mask-cities",
        action="store_true",
        help="mask city names in embed text (default on for sentence)",
    )
    ap.add_argument("--no-mask-cities", action="store_true")
    ap.add_argument(
        "--sentence-pool",
        choices=["modal", "mean5"],
        default="mean5",
        help="for embed-field=sentence: modal sentence or mean of up to 5",
    )
    args = ap.parse_args()
    if args.embed_field == "sentence" and not args.no_mask_cities:
        args.mask_cities = True
    if args.no_mask_cities:
        args.mask_cities = False
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_cfg(args.config)
    out_dir = OUTPUT_ROOT / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "EXP").write_text(
        f"EXP-004 arm={'B_contextual_unit' if args.embed_field == 'sentence' else 'A_isolated_unit'}\n",
        encoding="utf-8",
    )

    rows = load_units(args.units)
    n_in = len(rows)
    if not args.no_filter:
        city_parts = load_city_parts(rows)
        rows = [r for r in rows if not is_boilerplate(r.get("unit_text") or "", city_parts)]
    filt_path = out_dir / "units_filtered.jsonl"
    if filt_path.resolve() != args.units.resolve():
        with filt_path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    docs, freq, rows = unique_corpus(rows, args.min_unit_freq, None)
    print(f"occurrences in={n_in} kept={len(rows)} fit_unique={len(docs)} min_freq={args.min_unit_freq}", flush=True)
    (out_dir / "docs_order.json").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")

    emb_path = out_dir / "embeddings.npy"
    umap_path = out_dir / "umap_embeddings.npy"
    emb_meta_path = out_dir / "embed_meta.json"
    emb_meta: dict = {}
    if emb_path.exists() and np.load(emb_path).shape[0] == len(docs):
        print(f"reuse {emb_path}", flush=True)
        emb_hi = np.load(emb_path)
        emb_meta = json.loads(emb_meta_path.read_text(encoding="utf-8")) if emb_meta_path.exists() else {}
    else:
        batch = int(cfg.get("embedding_batch_size", 64))
        model_name = cfg["embedding_model"]

        def _enc(texts, batch_size=batch):
            return encode_local(texts, model_name, batch_size)

        if args.embed_field == "sentence" and args.sentence_pool == "mean5":
            print(
                f"embed unique units via mean≤5 source_sentences "
                f"(mask_cities={args.mask_cities})...",
                flush=True,
            )
            emb_hi, emb_meta = encode_unit_mean_sentences(
                docs,
                rows,
                _enc,
                mask_cities=args.mask_cities,
                max_sents=5,
                batch_size=batch,
            )
        elif args.embed_field == "sentence":
            texts, emb_meta = build_embed_texts_for_units(
                docs,
                rows,
                embed_field="sentence",
                mask_cities=args.mask_cities,
                sentence_pool="modal",
            )
            (out_dir / "embed_texts.json").write_text(
                json.dumps(texts, ensure_ascii=False), encoding="utf-8"
            )
            print(f"embed modal sentences (mask_cities={args.mask_cities})...", flush=True)
            emb_hi = encode_local(texts, model_name, batch)
        else:
            emb_meta = {"embed_field": "unit", "mask_cities": False}
            print("embed unique units (isolated phrases)...", flush=True)
            emb_hi = encode_local(docs, model_name, batch)
        np.save(emb_path, emb_hi)
        emb_meta_path.write_text(json.dumps(emb_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"embed_meta={emb_meta}", flush=True)

    from hdbscan import HDBSCAN
    from umap import UMAP

    umap_cfg = dict(cfg["umap"])
    if umap_path.exists() and np.load(umap_path).shape[0] == len(docs):
        print(f"reuse {umap_path}", flush=True)
        emb_lo = np.load(umap_path)
    else:
        print(f"UMAP once: {umap_cfg}", flush=True)
        emb_lo = UMAP(**umap_cfg).fit_transform(emb_hi)
        np.save(umap_path, emb_lo)

    methods = ["eom", "leaf"]
    mcs_list = list(range(args.mcs_min, args.mcs_max + 1, args.mcs_step))
    trials = []
    best = None
    table_path = out_dir / "model_selection_table.csv"
    for method in methods:
        for mcs in mcs_list:
            hp = {
                "min_cluster_size": mcs,
                "cluster_selection_method": method,
                "metric": "euclidean",
                "prediction_data": False,
            }
            name = f"mcs{mcs}_{method}"
            labels = HDBSCAN(**hp).fit_predict(emb_lo)
            metrics = metrics_for_labels(labels, emb_hi, emb_lo)
            row = {"run_name": name, **hp, **metrics}
            trials.append(row)
            print(
                f"  {name:16s}  K={row['n_topics']:3d}  out={row['outlier_ratio']:.3f}  "
                f"sil={row['silhouette_sbert_cosine']}  dbcv={row['dbcv_umap']}  "
                f"score={row['selection_score']}",
                flush=True,
            )
            write_trials_csv(table_path, trials)
            if best is None or row["selection_score"] > best[1]["selection_score"]:
                best = (labels.copy(), row, hp)
                np.save(out_dir / "best_labels.npy", best[0])

    assert best is not None
    best_labels, best_row, best_hp = best
    np.save(out_dir / "best_labels.npy", best_labels)
    write_trials_csv(table_path, trials)

    summary = {
        "run_id": args.run_id,
        "arm": "B_contextual_unit" if args.embed_field == "sentence" else "A_isolated_unit",
        "embed_field": args.embed_field,
        "mask_cities": args.mask_cities,
        "sentence_pool": args.sentence_pool if args.embed_field == "sentence" else None,
        "embed_meta": emb_meta,
        "n_fit_unique": len(docs),
        "n_occurrences_kept": len(rows),
        "filtered": not args.no_filter,
        "selection_policy": best_row.get("score_formula"),
        "best": best_row,
        "runners_up": sorted(trials, key=lambda x: -x["selection_score"])[:8],
        "all_trials": trials,
    }
    (out_dir / "model_selection_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "best_params.json").write_text(
        json.dumps({"hdbscan": best_hp, "metrics": best_row}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    export_topics(docs, best_labels, freq, out_dir)
    remaining = [k for k in freq if k not in {d.lower() for d in docs}]
    unit_to_topic = {d.lower(): int(lb) for d, lb in zip(docs, best_labels)}
    if remaining:
        # Hapax: modal sentence (or bare unit) — avoid mean5 over tens of thousands of phrases.
        print(f"assign {len(remaining)} remaining unique units by nearest centroid...", flush=True)
        batch = int(cfg.get("embedding_batch_size", 64))
        model_name = cfg["embedding_model"]
        if args.embed_field == "sentence":
            texts, _ = build_embed_texts_for_units(
                remaining,
                rows,
                embed_field="sentence",
                mask_cities=args.mask_cities,
                sentence_pool="modal",
            )
            rest_emb = encode_local(texts, model_name, batch)
        else:
            rest_emb = encode_local(remaining, model_name, batch)
        unit_to_topic = assign_nearest(docs, best_labels, emb_hi, remaining, rest_emb)

    with (out_dir / "unique_unit_topics.jsonl").open("w", encoding="utf-8") as f:
        for d, lb in zip(docs, best_labels):
            f.write(json.dumps({"unit": d, "topic_id": int(lb), "freq": freq.get(d.lower(), 1)}) + "\n")

    n_occ_map = 0
    with (out_dir / "occurrence_topics.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            key = (r.get("unit_text") or "").strip().lower()
            tid = unit_to_topic.get(key, -1)
            o = {**r, "topic_id": int(tid)}
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
            n_occ_map += 1

    expl = [
        f"Selected run: {best_row['run_name']}",
        f"  n_topics = {best_row['n_topics']} (from the scan; not a pre-set 37)",
        f"  selection_score = {best_row['selection_score']}",
        f"  SBERT silhouette = {best_row['silhouette_sbert_cosine']}",
        f"  DBCV(UMAP) = {best_row['dbcv_umap']}",
        f"  outlier_ratio = {best_row['outlier_ratio']}",
        f"  size CV = {best_row['topic_size_cv']}  mega share = {best_row['mega_topic_ratio']}",
        f"  embed_field={args.embed_field} mask_cities={args.mask_cities} "
        f"sentence_pool={args.sentence_pool if args.embed_field == 'sentence' else '-'}",
        "",
        "Score does not use |K-37| / |K-30|. Embed once, UMAP once, scan HDBSCAN only.",
        f"occurrence rows written: {n_occ_map}",
    ]
    (out_dir / "best_explanation.txt").write_text("\n".join(expl), encoding="utf-8")
    (out_dir / "README_RUN.md").write_text(
        "\n".join(
            [
                f"# {args.run_id}",
                "",
                f"- arm: {'B contextual unit' if args.embed_field == 'sentence' else 'A isolated unit'}",
                f"- embed_field: {args.embed_field}",
                f"- mask_cities: {args.mask_cities}",
                f"- sentence_pool: {args.sentence_pool if args.embed_field == 'sentence' else 'n/a'}",
                "",
                *expl,
                "",
                "Key files: `model_selection_table.csv`, `topics.csv`, `occurrence_topics.jsonl`, `embed_meta.json`",
            ]
        ),
        encoding="utf-8",
    )
    print("\n".join(expl))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
