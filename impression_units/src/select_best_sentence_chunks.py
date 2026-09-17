# -*- coding: utf-8 -*-
"""Control C: cluster unique source_sentences (short windows), not whole pages."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE / "src"))

from filter_units_modobj import is_boilerplate, load_city_parts  # noqa: E402
from run_bertopic_units import load_cfg, load_units  # noqa: E402
from select_best_doc_clustering import metrics_for_labels  # noqa: E402
from select_best_unit_clustering import encode_local, write_trials_csv  # noqa: E402
from unit_ctx_common import build_unique_sentences, word_count  # noqa: E402

OUTPUT_ROOT = PIPE / "output" / "bertopic"


def export_sentence_topics(
    docs: list[str],
    labels: np.ndarray,
    unit_in_sent: dict[str, dict[str, int]],
    freq: dict[str, int],
    out_dir: Path,
) -> list[dict]:
    buckets: dict[int, Counter[str]] = defaultdict(Counter)
    sent_count: Counter[int] = Counter()
    for doc, tid in zip(docs, labels):
        tid = int(tid)
        sent_count[tid] += 1
        key = doc.lower()
        for u, c in (unit_in_sent.get(key) or {}).items():
            buckets[tid][u] += c
    rows = []
    for tid in sorted(buckets):
        if tid < 0:
            continue
        ranked = buckets[tid].most_common(20)
        rows.append(
            {
                "topic_id": tid,
                "name": f"{tid}_{'_'.join(u for u, _ in ranked[:4])}",
                "n_unique_sentences": int(sent_count[tid]),
                "n_unique_units": len(buckets[tid]),
                "n_occurrences": int(sum(buckets[tid].values())),
                "representative_keywords": [{"unit": u, "score": float(c)} for u, c in ranked],
                "top_units_by_freq": [{"unit": u, "freq": c} for u, c in ranked],
            }
        )
    (out_dir / "topics.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out_dir / "topics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "topic_id",
                "name",
                "n_unique_sentences",
                "n_unique_units",
                "n_occurrences",
                "top_units",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    "topic_id": r["topic_id"],
                    "name": r["name"],
                    "n_unique_sentences": r["n_unique_sentences"],
                    "n_unique_units": r["n_unique_units"],
                    "n_occurrences": r["n_occurrences"],
                    "top_units": ", ".join(x["unit"] for x in r["top_units_by_freq"][:8]),
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--units",
        type=Path,
        default=PIPE / "output" / "bertopic" / "runs" / "unit_select_v1" / "units_filtered.jsonl",
    )
    ap.add_argument("--config", type=Path, default=PIPE / "configs" / "bertopic.yaml")
    ap.add_argument("--run-id", type=str, default="unit_chunk_sent_v1")
    ap.add_argument("--max-words", type=int, default=40)
    ap.add_argument("--min-sent-freq", type=int, default=1)
    ap.add_argument("--mcs-min", type=int, default=15)
    ap.add_argument("--mcs-max", type=int, default=100)
    ap.add_argument("--mcs-step", type=int, default=5)
    ap.add_argument("--no-filter", action="store_true")
    ap.add_argument("--no-mask-cities", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_cfg(args.config)
    out_dir = OUTPUT_ROOT / "runs" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "EXP").write_text("EXP-004 control C: sentence chunks\n", encoding="utf-8")

    rows = load_units(args.units)
    n_in = len(rows)
    if not args.no_filter:
        city_parts = load_city_parts(rows)
        rows = [r for r in rows if not is_boilerplate(r.get("unit_text") or "", city_parts)]

    docs, canon_map, occ_rows, meta = build_unique_sentences(
        rows,
        max_words=args.max_words,
        min_sent_freq=args.min_sent_freq,
        mask_cities=not args.no_mask_cities,
    )
    embed_texts = meta.pop("embed_texts")
    freq = meta.pop("freq")
    unit_in_sent = meta.pop("unit_in_sent")
    meta.pop("page_meta", None)
    print(
        f"control C: in={n_in} kept_rows={len(rows)} unique_sents={len(docs)} "
        f"occ_mapped={len(occ_rows)} max_words={args.max_words}",
        flush=True,
    )
    (out_dir / "docs_order.json").write_text(json.dumps(docs, ensure_ascii=False), encoding="utf-8")
    (out_dir / "embed_texts.json").write_text(
        json.dumps(embed_texts, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "prep_stats.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    emb_path = out_dir / "embeddings.npy"
    umap_path = out_dir / "umap_embeddings.npy"
    if emb_path.exists() and np.load(emb_path).shape[0] == len(docs):
        print(f"reuse {emb_path}", flush=True)
        emb_hi = np.load(emb_path)
    else:
        print("embed unique sentences (masked)...", flush=True)
        emb_hi = encode_local(embed_texts, cfg["embedding_model"], int(cfg.get("embedding_batch_size", 64)))
        np.save(emb_path, emb_hi)

    from hdbscan import HDBSCAN
    from umap import UMAP

    umap_cfg = dict(cfg["umap"])
    if umap_path.exists() and np.load(umap_path).shape[0] == len(docs):
        emb_lo = np.load(umap_path)
        print(f"reuse {umap_path}", flush=True)
    else:
        print(f"UMAP once: {umap_cfg}", flush=True)
        emb_lo = UMAP(**umap_cfg).fit_transform(emb_hi)
        np.save(umap_path, emb_lo)

    trials = []
    best = None
    table_path = out_dir / "model_selection_table.csv"
    for method in ("eom", "leaf"):
        for mcs in range(args.mcs_min, args.mcs_max + 1, args.mcs_step):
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
        "arm": "C_sentence_chunk",
        "n_fit_unique_sentences": len(docs),
        "prep": meta,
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

    export_sentence_topics(docs, best_labels, unit_in_sent, freq, out_dir)
    sent_to_topic = {d.lower(): int(lb) for d, lb in zip(docs, best_labels)}

    with (out_dir / "unique_sentence_topics.jsonl").open("w", encoding="utf-8") as f:
        for d, lb in zip(docs, best_labels):
            f.write(
                json.dumps(
                    {
                        "sentence": d,
                        "topic_id": int(lb),
                        "freq": freq.get(d.lower(), 1),
                        "n_words": word_count(d),
                        "top_units": [
                            u for u, _ in Counter(unit_in_sent.get(d.lower(), {})).most_common(8)
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    n_occ = 0
    with (out_dir / "occurrence_topics.jsonl").open("w", encoding="utf-8") as f:
        for r in occ_rows:
            tid = sent_to_topic.get(r["sent_key"], -1)
            o = {k: v for k, v in r.items() if k != "sent_key"}
            o["topic_id"] = int(tid)
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
            n_occ += 1

    expl = [
        f"对照 C 最佳: {best_row['run_name']}",
        f"  n_topics={best_row['n_topics']}  score={best_row['selection_score']}",
        f"  sil={best_row['silhouette_sbert_cosine']}  dbcv={best_row['dbcv_umap']}  "
        f"out={best_row['outlier_ratio']}",
        f"  unique sentences={len(docs)}  occurrence rows={n_occ}",
        "对象=短句/≤40词窗（非500–800词整页块）；主题词=句内 unit。",
    ]
    (out_dir / "best_explanation.txt").write_text("\n".join(expl), encoding="utf-8")
    (out_dir / "README_RUN.md").write_text(
        "\n".join(
            [
                f"# {args.run_id}",
                "",
                "EXP-004 Control C — unique `source_sentence` clustering (masked cities).",
                "",
                *expl,
                "",
                "Key files: `model_selection_table.csv`, `topics.csv`, `occurrence_topics.jsonl`",
            ]
        ),
        encoding="utf-8",
    )
    print("\n".join(expl))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
