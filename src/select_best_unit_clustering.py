# -*- coding: utf-8 -*-
"""Sweep HDBSCAN on filtered impression units; pick best without a target K.

Score = SBERT silhouette + coverage + DBCV − size imbalance. No |n−37| or |n−30|.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from paths import CITIES_CSV, CONFIGS_DIR, PIPE_DIR as PIPE

import numpy as np

from filter_units_modobj import is_boilerplate, load_city_parts
from page_type_filter import load_page_types, matched_page_type
from unit_ctx_common import (
    MiniLMEncoder,
    build_embed_texts_for_units,
    encode_unit_mean_sentences,
    load_cfg,
    load_units,
    metrics_for_labels,
    unique_corpus,
)


def hf_minilm_path(emb_name: str) -> Path:
    from huggingface_hub import snapshot_download, try_to_load_from_cache

    local = Path(emb_name)
    if local.is_dir():
        return local.resolve()
    cached = try_to_load_from_cache(emb_name, "model.safetensors")
    if not isinstance(cached, str):
        cached = try_to_load_from_cache(emb_name, "pytorch_model.bin")
    if isinstance(cached, str) and (Path(cached).parent / "tokenizer_config.json").is_file():
        return Path(cached).parent
    return Path(snapshot_download(
        emb_name, allow_patterns=["*.json", "*.txt", "*.safetensors", "pytorch_model.bin"]
    ))


def encode_local(docs: list[str], model_name: str, batch_size: int) -> np.ndarray:
    """Mean-pool MiniLM from the local HF cache; skip SentenceTransformer Hub HEAD calls."""
    path = hf_minilm_path(model_name)
    print(f"encode {len(docs)} units from local snapshot {path}", flush=True)
    enc = MiniLMEncoder(str(path))
    return np.asarray(
        enc.encode(docs, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    )


def embedding_cache_key(docs: list[str], rows: list[dict], settings: dict) -> str:
    digest = hashlib.sha256()
    for item in chain((settings, docs), rows):
        digest.update(json.dumps(item, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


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
    ap.add_argument(
        "--pages-dir",
        type=Path,
        default=None,
        help="Translated pages dir; used with --drop-shell-pages.",
    )
    ap.add_argument(
        "--drop-shell-pages",
        action="store_true",
        help="Drop hotel/flight/Commons/appstore/jobs/weather pages before clustering.",
    )
    args = ap.parse_args()
    if args.min_unit_freq < 1 or args.mcs_step < 1 or not 2 <= args.mcs_min <= args.mcs_max:
        ap.error("Invalid unit frequency or HDBSCAN sweep range")
    if args.embed_field == "sentence" and not args.no_mask_cities:
        args.mask_cities = True
    if args.no_mask_cities:
        args.mask_cities = False
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_cfg(args.config)
    out_dir = OUTPUT_ROOT / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_units(args.units)
    n_in = len(rows)
    shell_stats: dict = {}
    if args.drop_shell_pages:
        if args.pages_dir is None:
            raise SystemExit("--drop-shell-pages requires --pages-dir")
        page_types = load_page_types(args.pages_dir)
        reasons: Counter[str] = Counter()
        dropped_pages: set[str] = set()
        kept: list[dict] = []
        for r in rows:
            pid = str(r.get("page_id") or "")
            why = matched_page_type(page_types, pid)
            if why:
                reasons[why] += 1
                dropped_pages.add(pid)
                continue
            kept.append(r)
        rows = kept
        shell_stats = {
            "n_units_dropped_shell": int(sum(reasons.values())),
            "n_pages_dropped_shell": len(dropped_pages),
            "shell_drop_reasons": dict(reasons),
        }
        print(
            f"drop shell pages: units {n_in}->{len(rows)} "
            f"pages={shell_stats['n_pages_dropped_shell']} reasons={dict(reasons)}",
            flush=True,
        )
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
    mcs_list = list(range(args.mcs_min, min(args.mcs_max, len(docs) - 1) + 1, args.mcs_step))
    if not mcs_list:
        raise SystemExit("Too few eligible units for the requested HDBSCAN sweep.")
    if len(docs) <= int(cfg["umap"]["n_components"]) + 1 and cfg["umap"].get("init", "spectral") == "spectral":
        raise SystemExit("Too few eligible units for spectral UMAP; use a larger corpus or adjust the clustering config.")
    (out_dir / "docs_order.json").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")

    emb_path = out_dir / "embeddings.npy"
    umap_path = out_dir / "umap_embeddings.npy"
    emb_meta_path = out_dir / "embed_meta.json"
    cache_path = out_dir / "embedding_cache_key.txt"
    snapshot = hf_minilm_path(cfg["embedding_model"])
    cache_key = embedding_cache_key(docs, rows, {
        "version": 1,
        "model_snapshot": str(snapshot),
        "config": cfg,
        "embed_field": args.embed_field,
        "sentence_pool": args.sentence_pool,
        "mask_cities": args.mask_cities,
        "cities": CITIES_CSV.read_text(encoding="utf-8-sig") if args.mask_cities and CITIES_CSV.is_file() else None,
    })
    reuse = (
        cache_path.is_file() and cache_path.read_text(encoding="ascii") == cache_key
        and emb_path.is_file() and umap_path.is_file() and emb_meta_path.is_file()
    )
    emb_meta: dict = {}
    if reuse:
        print(f"reuse {emb_path}", flush=True)
        emb_hi = np.load(emb_path)
        emb_meta = json.loads(emb_meta_path.read_text(encoding="utf-8")) if emb_meta_path.exists() else {}
    else:
        cache_path.unlink(missing_ok=True)
        batch = int(cfg.get("embedding_batch_size", 64))
        model_name = str(snapshot)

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
    if reuse:
        print(f"reuse {umap_path}", flush=True)
        emb_lo = np.load(umap_path)
    else:
        print(f"UMAP once: {umap_cfg}", flush=True)
        emb_lo = UMAP(**umap_cfg).fit_transform(emb_hi)
        np.save(umap_path, emb_lo)
        cache_path.write_text(cache_key, encoding="ascii")

    methods = ["eom", "leaf"]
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
        "embedding_snapshot": str(snapshot),
        "embedding_cache_key": cache_key,
        "umap": umap_cfg,
        "n_fit_unique": len(docs),
        "n_occurrences_kept": len(rows),
        "n_occurrences_in": n_in,
        "filtered": not args.no_filter,
        "drop_shell_pages": bool(args.drop_shell_pages),
        "shell_stats": shell_stats,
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
    if best_row["n_topics"] == 0:
        raise SystemExit(f"No topics found; inspect the corpus and sweep in {table_path}.")

    export_topics(docs, best_labels, freq, out_dir)
    unit_to_topic = {d.lower(): int(lb) for d, lb in zip(docs, best_labels)}
    remaining = [k for k in freq if k not in unit_to_topic]
    if remaining:
        # Hapax: modal sentence (or bare unit) — avoid mean5 over tens of thousands of phrases.
        print(f"assign {len(remaining)} remaining unique units by nearest centroid...", flush=True)
        batch = int(cfg.get("embedding_batch_size", 64))
        model_name = str(snapshot)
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
