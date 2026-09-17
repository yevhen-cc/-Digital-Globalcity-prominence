# -*- coding: utf-8 -*-
"""Evaluate a unit/sentence clustering run for EXP-004 metrics."""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

PIPE = Path(__file__).resolve().parents[1]

GRAND = ["grand bazaar", "grand hotel", "grand prix", "food market", "street market"]


def load_unit_topics(run_dir: Path) -> dict[str, int]:
    path = run_dir / "unique_unit_topics.jsonl"
    if path.exists():
        out = {}
        with path.open(encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                out[(o.get("unit") or "").lower()] = int(o["topic_id"])
        return out
    # sentence run: map units via topics.json top units + occurrence
    path2 = run_dir / "occurrence_topics.jsonl"
    out = {}
    if path2.exists():
        with path2.open(encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                u = (o.get("unit_text") or "").strip().lower()
                tid = int(o.get("topic_id", -1))
                if u and u not in out and tid >= 0:
                    out[u] = tid
    return out


def city_dom(run_dir: Path) -> dict:
    by_t: dict[int, Counter[str]] = defaultdict(Counter)
    by_page: dict[str, set[int]] = defaultdict(set)
    n_out = 0
    with (run_dir / "occurrence_topics.jsonl").open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            tid = int(o.get("topic_id", -1))
            if tid < 0:
                n_out += 1
                continue
            by_t[tid][o.get("city_id") or o.get("city_name") or "?"] += 1
            pid = o.get("page_id") or ""
            if pid:
                by_page[pid].add(tid)
    shares = []
    for tid, ctr in by_t.items():
        tot = sum(ctr.values())
        shares.append(ctr.most_common(1)[0][1] / tot)
    counts = Counter(len(s) for s in by_page.values())
    n_pages = len(by_page)
    n_multi = sum(v for k, v in counts.items() if k >= 2)
    return {
        "n_topics": len(by_t),
        "outlier_occ": n_out,
        "median_top_city_share": round(st.median(shares), 4) if shares else None,
        "mean_top_city_share": round(st.mean(shares), 4) if shares else None,
        "n_topics_city_dom_ge_0_60": sum(1 for s in shares if s >= 0.60),
        "n_pages_with_topic": n_pages,
        "share_pages_multi": round(n_multi / n_pages, 4) if n_pages else None,
        "mean_topics_per_page": round(
            sum(k * v for k, v in counts.items()) / n_pages, 3
        )
        if n_pages
        else None,
    }


def adj_glue_check(run_dir: Path, adj: str = "grand") -> list[dict]:
    topics = json.loads((run_dir / "topics.json").read_text(encoding="utf-8"))
    hits = []
    for t in topics:
        units = [x["unit"].lower() for x in (t.get("top_units_by_freq") or [])[:10]]
        grandish = [u for u in units if u.split()[:1] == [adj]]
        if len(grandish) >= 2:
            objects = {" ".join(u.split()[1:]) for u in grandish}
            hits.append(
                {
                    "topic_id": t["topic_id"],
                    "n_grandish": len(grandish),
                    "objects": sorted(objects),
                    "units": grandish,
                }
            )
    return hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    run_dir = args.run_dir
    best = {}
    bp = run_dir / "best_params.json"
    if bp.exists():
        best = json.loads(bp.read_text(encoding="utf-8")).get("metrics") or {}
    ut = load_unit_topics(run_dir)
    grand_map = {u: ut.get(u, -1) for u in GRAND}
    bazaar_tid = grand_map.get("grand bazaar", -1)
    grand_triple = {
        "unit_topics": grand_map,
        "bazaar_same_hotel": bazaar_tid >= 0
        and bazaar_tid == grand_map.get("grand hotel"),
        "bazaar_same_prix": bazaar_tid >= 0 and bazaar_tid == grand_map.get("grand prix"),
        "bazaar_same_food_market": bazaar_tid >= 0
        and bazaar_tid == grand_map.get("food market"),
        "pass_split_grand": not (
            (bazaar_tid >= 0 and bazaar_tid == grand_map.get("grand hotel"))
            or (bazaar_tid >= 0 and bazaar_tid == grand_map.get("grand prix"))
        ),
    }
    city = city_dom(run_dir)
    glue = adj_glue_check(run_dir)
    report = {
        "tag": args.tag or run_dir.name,
        "run_dir": str(run_dir),
        "best_metrics": {
            "run_name": best.get("run_name"),
            "n_topics": best.get("n_topics"),
            "selection_score": best.get("selection_score"),
            "silhouette_sbert_cosine": best.get("silhouette_sbert_cosine"),
            "dbcv_umap": best.get("dbcv_umap"),
            "outlier_ratio": best.get("outlier_ratio"),
        },
        "grand_triple_cluster": grand_triple,
        "city_page": city,
        "n_adj_glue_grand_clusters": len(glue),
        "adj_glue_grand": glue[:15],
        "success_checks": {
            "grand_split": grand_triple["pass_split_grand"],
            "city_dom_median_lt_0_60": (city["median_top_city_share"] or 1) < 0.60,
            "multi_page_ge_0_70": (city["share_pages_multi"] or 0) >= 0.70,
        },
    }
    out = run_dir / "eval_exp004.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["success_checks"], ensure_ascii=False))
    print(
        f"K={report['best_metrics'].get('n_topics')} "
        f"city_med={city['median_top_city_share']} "
        f"multi={city['share_pages_multi']} "
        f"grand_glue={len(glue)} "
        f"split={grand_triple['pass_split_grand']}"
    )
    print("saved", out)


if __name__ == "__main__":
    main()
