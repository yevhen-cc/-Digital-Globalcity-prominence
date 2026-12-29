# -*- coding: utf-8 -*-
"""Page/city topic scores from unit occurrence bags.

θ_{p,k} = n_{p,k} / sum_j n_{p,j} where n = count of units on page p with topic_id=k.
No document hard-cluster fallback. Unassigned pages (no k>=0 units) are dropped
from TopicScore denominators (or listed separately).

Optional two-source blend (--source-blend):
  mixed            all pages in one bag (legacy; bilingual cities overweight)
  equal            0.5 TS_en + 0.5 TS_loc if both sources have assigned pages
  effective_pages  n-weighted: (n_en TS_en + n_loc TS_loc) / (n_en + n_loc)
                   n = pages with at least one assigned unit
The standalone default remains mixed for compatibility. The expanded pipeline
uses equal blending.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from paths import PIPE_DIR as PIPE
from page_type_filter import load_page_types, matched_page_type

OUTPUT_ROOT = PIPE / "output" / "pipeline"

EN_SRC = "en_crawl"
LOC_SRC = "local_language_crawl"


def rank_weight(rank: int) -> float:
    return 1.0 / math.log2(int(rank) + 1.0)


def load_labels(path: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out[int(row["topic_id"])] = row.get("label") or f"topic_{row['topic_id']}"
    return out


def normalize_source(raw: str | None) -> str:
    s = (raw or "").strip()
    if s == LOC_SRC:
        return LOC_SRC
    return EN_SRC


def city_scores_from_pages(
    page_rows: list[dict],
    topic_ids: list[int],
) -> dict[str, dict]:
    by_city: dict[str, dict] = {}
    for p in page_rows:
        cid = p["city_id"]
        if cid not in by_city:
            by_city[cid] = {
                "city_id": cid,
                "city_name": p["city_name"],
                "sum_rank_weight": 0.0,
                "n_pages": 0,
                "weighted": defaultdict(float),
            }
        rw = float(p["rank_weight"])
        by_city[cid]["sum_rank_weight"] += rw
        by_city[cid]["n_pages"] += 1
        for tid in topic_ids:
            by_city[cid]["weighted"][tid] += rw * float(p.get(f"theta_{tid}") or 0.0)
    out: dict[str, dict] = {}
    for cid, data in by_city.items():
        denom = data["sum_rank_weight"] or 1.0
        scores = {tid: data["weighted"][tid] / denom for tid in topic_ids}
        out[cid] = {
            "city_id": cid,
            "city_name": data["city_name"],
            "sum_rank_weight": denom,
            "n_pages": data["n_pages"],
            "scores": scores,
        }
    return out


def blend_city(
    en: dict | None,
    loc: dict | None,
    topic_ids: list[int],
    mode: str,
) -> tuple[dict[int, float], dict]:
    meta = {
        "n_pages_en": int(en["n_pages"]) if en else 0,
        "n_pages_loc": int(loc["n_pages"]) if loc else 0,
        "blend": "en_only",
        "w_en": 1.0,
        "w_loc": 0.0,
    }
    if not loc or loc["n_pages"] <= 0:
        scores = dict(en["scores"]) if en else {t: 0.0 for t in topic_ids}
        return scores, meta
    if not en or en["n_pages"] <= 0:
        meta.update({"blend": "loc_only", "w_en": 0.0, "w_loc": 1.0})
        return dict(loc["scores"]), meta

    n_en = float(en["n_pages"])
    n_loc = float(loc["n_pages"])
    if mode == "equal":
        w_en, w_loc = 0.5, 0.5
        how = "equal"
    else:
        # effective_pages
        w_en = n_en / (n_en + n_loc)
        w_loc = n_loc / (n_en + n_loc)
        how = "effective_pages"
    meta.update({"blend": how, "w_en": round(w_en, 6), "w_loc": round(w_loc, 6)})
    scores = {
        tid: w_en * en["scores"][tid] + w_loc * loc["scores"][tid] for tid in topic_ids
    }
    return scores, meta


def write_wide_long(
    out_dir: Path,
    stem: str,
    city_order: list[str],
    city_names: dict[str, str],
    scores_by_city: dict[str, dict[int, float]],
    labels: dict[int, str],
    topic_ids: list[int],
    extra_by_city: dict[str, dict] | None = None,
) -> None:
    wide, long_rows = [], []
    extra_by_city = extra_by_city or {}
    extra_keys: list[str] = []
    for cid in city_order:
        extra_keys = sorted(extra_by_city.get(cid, {}).keys())
        if extra_keys:
            break
    for cid in city_order:
        extra = extra_by_city.get(cid) or {}
        row = {"city_id": cid, "city_name": city_names.get(cid, cid), **extra}
        for tid in topic_ids:
            score = float(scores_by_city[cid][tid])
            row[f"TopicScore_{tid}"] = round(score, 6)
            long_rows.append(
                {
                    "city_id": cid,
                    "city_name": city_names.get(cid, cid),
                    "topic_id": tid,
                    "label": labels[tid],
                    "topic_score": round(score, 6),
                    **{k: extra.get(k, "") for k in extra_keys},
                }
            )
        wide.append(row)

    csv_path = out_dir / f"{stem}.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(wide[0].keys()))
        w.writeheader()
        w.writerows(wide)
    long_path = out_dir / f"{stem}_long.csv"
    with long_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(long_rows[0].keys()))
        w.writeheader()
        w.writerows(long_rows)

    with (out_dir / f"{stem}_matrix.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["city_id", "city_name", *[f"topic_{t}" for t in topic_ids]]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in wide:
            w.writerow(
                {
                    "city_id": row["city_id"],
                    "city_name": row["city_name"],
                    **{f"topic_{t}": row[f"TopicScore_{t}"] for t in topic_ids},
                }
            )
    with (out_dir / f"{stem}_matrix_labeled.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        fields = ["city_id", "city_name", *[f"T{t}_{labels[t]}" for t in topic_ids]]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in wide:
            w.writerow(
                {
                    "city_id": row["city_id"],
                    "city_name": row["city_name"],
                    **{f"T{t}_{labels[t]}": row[f"TopicScore_{t}"] for t in topic_ids},
                }
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--occurrence",
        type=Path,
        required=True,
        help="occurrence_topics.jsonl from unit clustering run",
    )
    ap.add_argument(
        "--topics-named",
        type=Path,
        required=True,
        help="topics_named_modobj.csv",
    )
    ap.add_argument("--run-id", type=str, default="unit_ctx_enlocal_tr_down_v1")
    ap.add_argument(
        "--source-blend",
        choices=["mixed", "equal", "effective_pages"],
        default="mixed",
        help="mixed=one bag; equal=50/50 sources; effective_pages=weight by assigned pages",
    )
    ap.add_argument(
        "--pages-dir",
        type=Path,
        default=None,
        help="Translated pages dir; used with --drop-shell-pages to read TITLE/text.",
    )
    ap.add_argument(
        "--drop-shell-pages",
        action="store_true",
        help="Drop hotel listings, flights, Commons, app stores, jobs, weather shells.",
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    labels = load_labels(args.topics_named)
    topic_ids = sorted(labels)
    if not topic_ids:
        raise SystemExit("No named topics to score.")
    out_dir = OUTPUT_ROOT / "runs" / args.run_id / "03_city_topic_scores"
    out_dir.mkdir(parents=True, exist_ok=True)

    page_counts: dict[str, Counter[int]] = defaultdict(Counter)
    page_meta: dict[str, dict] = {}
    n_occ = 0
    n_out = 0
    with args.occurrence.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            n_occ += 1
            tid = int(o.get("topic_id", -1))
            pid = o.get("page_id") or ""
            if not pid:
                continue
            if pid not in page_meta:
                page_meta[pid] = {
                    "page_id": pid,
                    "city_id": o.get("city_id"),
                    "city_name": o.get("city_name"),
                    "rank": int(o.get("rank") or 0),
                    "url": o.get("url") or "",
                    "corpus_source": normalize_source(o.get("corpus_source")),
                }
            if tid < 0:
                n_out += 1
                continue
            if tid not in labels:
                continue
            page_counts[pid][tid] += 1

    page_types: dict[str, str | None] = {}
    if args.drop_shell_pages:
        if args.pages_dir is None:
            raise SystemExit("--drop-shell-pages requires --pages-dir")
        page_types = load_page_types(args.pages_dir)

    page_rows = []
    n_unassigned = 0
    dropped_rows = []
    drop_reason = Counter()
    for pid, meta in page_meta.items():
        if args.drop_shell_pages:
            why = matched_page_type(page_types, pid)
            if why:
                drop_reason[why] += 1
                dropped_rows.append(
                    {
                        "page_id": pid,
                        "city_id": meta["city_id"],
                        "city_name": meta["city_name"],
                        "corpus_source": meta["corpus_source"],
                        "reason": why,
                        "url": meta.get("url") or "",
                    }
                )
                continue
        ctr = page_counts.get(pid) or Counter()
        total = sum(ctr.values())
        if total <= 0:
            n_unassigned += 1
            continue
        if meta["rank"] < 1:
            raise SystemExit(f"Expected a positive search rank for page {pid!r}; got {meta['rank']}")
        theta = {tid: ctr[tid] / total for tid in ctr}
        row = {
            "page_id": pid,
            "city_id": meta["city_id"],
            "city_name": meta["city_name"],
            "rank": meta["rank"],
            "url": meta["url"],
            "corpus_source": meta["corpus_source"],
            "rank_weight": round(rank_weight(meta["rank"]), 6),
            "assignment_method": "unit_bag_count",
            "n_units_assigned": total,
            "n_topics_on_page": len(ctr),
            "theta_sum": round(sum(theta.values()), 6),
        }
        for tid in topic_ids:
            row[f"freq_{tid}"] = int(ctr.get(tid, 0))
            row[f"theta_{tid}"] = round(theta.get(tid, 0.0), 6)
        page_rows.append(row)

    if args.drop_shell_pages:
        drop_path = out_dir / "pages_dropped_shell.csv"
        with drop_path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["page_id", "city_id", "city_name", "corpus_source", "reason", "url"]
            )
            w.writeheader()
            w.writerows(dropped_rows)

    if not page_rows:
        raise SystemExit("No retained pages with assigned topics; city-topic scores were not computed.")
    with (out_dir / "page_topic_weights.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(page_rows[0].keys()))
        w.writeheader()
        w.writerows(page_rows)
    with (out_dir / "page_topic_weights.jsonl").open("w", encoding="utf-8") as f:
        for row in page_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    mixed = city_scores_from_pages(page_rows, topic_ids)
    en_pages = [p for p in page_rows if p["corpus_source"] == EN_SRC]
    loc_pages = [p for p in page_rows if p["corpus_source"] == LOC_SRC]
    en_city = city_scores_from_pages(en_pages, topic_ids)
    loc_city = city_scores_from_pages(loc_pages, topic_ids)
    has_sources = bool(loc_pages)

    city_ids = sorted(mixed, key=lambda x: str(x))
    city_names = {cid: mixed[cid]["city_name"] for cid in city_ids}

    # always write mixed + per-source for comparison
    write_wide_long(
        out_dir,
        "city_topic_scores_mixed",
        city_ids,
        city_names,
        {cid: mixed[cid]["scores"] for cid in city_ids},
        labels,
        topic_ids,
    )
    if has_sources:
        src_long = []
        for src_name, src_map in ((EN_SRC, en_city), (LOC_SRC, loc_city)):
            for cid, data in sorted(src_map.items()):
                for tid in topic_ids:
                    src_long.append(
                        {
                            "city_id": cid,
                            "city_name": data["city_name"],
                            "corpus_source": src_name,
                            "n_pages_scored": data["n_pages"],
                            "topic_id": tid,
                            "label": labels[tid],
                            "topic_score": round(data["scores"][tid], 6),
                        }
                    )
        with (out_dir / "city_topic_scores_by_source.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(src_long[0].keys()))
            w.writeheader()
            w.writerows(src_long)

    blend_mode = args.source_blend
    chosen: dict[str, dict[int, float]] = {}
    extras: dict[str, dict] = {}
    blend_rows = []
    for cid in city_ids:
        if blend_mode == "mixed" or not has_sources:
            chosen[cid] = mixed[cid]["scores"]
            extras[cid] = {
                "blend": "mixed",
                "n_pages_en": en_city.get(cid, {}).get("n_pages", 0),
                "n_pages_loc": loc_city.get(cid, {}).get("n_pages", 0),
                "w_en": 1.0,
                "w_loc": 0.0,
            }
        else:
            scores, meta = blend_city(
                en_city.get(cid), loc_city.get(cid), topic_ids, blend_mode
            )
            chosen[cid] = scores
            extras[cid] = {
                "blend": meta["blend"],
                "n_pages_en": meta["n_pages_en"],
                "n_pages_loc": meta["n_pages_loc"],
                "w_en": meta["w_en"],
                "w_loc": meta["w_loc"],
            }
        blend_rows.append({"city_id": cid, "city_name": city_names[cid], **extras[cid]})

    # canonical names used by downstream (03/04/05, three models)
    write_wide_long(
        out_dir,
        "city_topic_scores",
        city_ids,
        city_names,
        chosen,
        labels,
        topic_ids,
        extra_by_city=extras if has_sources and blend_mode != "mixed" else None,
    )
    # keep legacy aliases
    for alias in ("city_topic_score_matrix", "city_topic_score_matrix_labeled"):
        src = out_dir / (
            "city_topic_scores_matrix.csv"
            if alias == "city_topic_score_matrix"
            else "city_topic_scores_matrix_labeled.csv"
        )
        dst = out_dir / f"{alias}.csv"
        if src.exists():
            dst.write_bytes(src.read_bytes())

    if blend_rows:
        with (out_dir / "city_source_blend.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(blend_rows[0].keys()))
            w.writeheader()
            w.writerows(blend_rows)

    topics_out = [{"topic_id": tid, "label": labels[tid]} for tid in topic_ids]
    (out_dir / "topics_used.json").write_text(
        json.dumps(topics_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    multi = sum(1 for p in page_rows if int(p["n_topics_on_page"]) >= 2)
    n_bilingual = sum(1 for r in blend_rows if r.get("n_pages_en", 0) and r.get("n_pages_loc", 0))
    report = {
        "run_id": args.run_id,
        "method": "unit_bag_count",
        "source_blend": blend_mode if has_sources else "mixed",
        "occurrence": str(args.occurrence),
        "topics_named": str(args.topics_named),
        "n_topics": len(topic_ids),
        "n_occurrence_rows": n_occ,
        "n_outlier_units": n_out,
        "n_pages_scored": len(page_rows),
        "n_pages_scored_en": len(en_pages),
        "n_pages_scored_loc": len(loc_pages),
        "n_pages_unassigned": n_unassigned,
        "n_pages_dropped_shell": len(dropped_rows),
        "shell_drop_reasons": dict(drop_reason),
        "drop_shell_pages": bool(args.drop_shell_pages),
        "share_pages_multi": round(multi / len(page_rows), 4) if page_rows else None,
        "n_cities": len(city_ids),
        "n_cities_bilingual_scored": n_bilingual,
        "no_doc_fallback": True,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "README_SCORES.md").write_text(
        "\n".join(
            [
                f"# {args.run_id} — city topic scores from unit bags",
                "",
                "θ = unit counts on page (no keyword scan, no hard-cluster fallback).",
                f"source_blend = `{report['source_blend']}`",
                "",
                f"- pages scored: {len(page_rows)} (en={len(en_pages)}, loc={len(loc_pages)})",
                f"- pages dropped (shell): {len(dropped_rows)} {dict(drop_reason)}",
                f"- pages unassigned: {n_unassigned}",
                f"- multi-topic share: {report['share_pages_multi']}",
                f"- cities: {len(city_ids)} (bilingual scored: {n_bilingual})",
                f"- topics: {len(topic_ids)}",
                "",
                "Canonical: `city_topic_scores.csv`. Comparison: `city_topic_scores_mixed.csv`, "
                "`city_topic_scores_by_source.csv`, `city_source_blend.csv`.",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
