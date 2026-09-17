# -*- coding: utf-8 -*-
"""Phase 0: compare isolated unit vs source-sentence embeddings on probe pairs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE / "src"))

from run_bertopic_units import load_cfg, load_units  # noqa: E402
from select_best_unit_clustering import encode_local  # noqa: E402
from unit_ctx_common import (  # noqa: E402
    mask_cities_protect_unit,
    load_city_mask_phrases,
    modal_sentence_for_unit,
)

PROBE_UNITS = [
    "grand bazaar",
    "grand hotel",
    "grand prix",
    "food market",
    "street market",
    "royal palace",
    "imperial palace",
    "narrow streets",
    "pedestrian street",
    "public transport",
]

NEAR_PAIRS = [
    ("grand bazaar", "food market"),
    ("grand bazaar", "street market"),
    ("royal palace", "imperial palace"),
    ("narrow streets", "pedestrian street"),
]
FAR_PAIRS = [
    ("grand bazaar", "grand hotel"),
    ("grand bazaar", "grand prix"),
    ("royal palace", "public transport"),
]


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--units",
        type=Path,
        default=PIPE / "output" / "bertopic" / "runs" / "unit_select_v1" / "units_filtered.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=PIPE / "output" / "bertopic" / "runs" / "unit_ctx_probe_v1",
    )
    ap.add_argument("--config", type=Path, default=PIPE / "configs" / "bertopic.yaml")
    ap.add_argument("--mask-cities", action="store_true", default=True)
    ap.add_argument("--no-mask-cities", action="store_true")
    args = ap.parse_args()
    if args.no_mask_cities:
        args.mask_cities = False
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_cfg(args.config)
    rows = load_units(args.units)
    args.out.mkdir(parents=True, exist_ok=True)
    city_phrases = load_city_mask_phrases() if args.mask_cities else []

    present = []
    unit_texts = []
    sent_texts = []
    sent_raw = {}
    for u in PROBE_UNITS:
        modal = modal_sentence_for_unit(rows, u)
        if modal == u and not any((r.get("unit_text") or "").strip().lower() == u for r in rows):
            print(f"skip missing unit: {u}")
            continue
        present.append(u)
        unit_texts.append(u)
        if args.mask_cities:
            sm = mask_cities_protect_unit(modal, u, city_phrases)
        else:
            sm = modal
        sent_texts.append(sm)
        sent_raw[u] = {"modal": modal, "embed_text": sm}

    print(f"encode {len(present)} units × 2 (phrase + sentence)...", flush=True)
    emb_u = encode_local(unit_texts, cfg["embedding_model"], 32)
    emb_s = encode_local(sent_texts, cfg["embedding_model"], 32)
    idx = {u: i for i, u in enumerate(present)}

    rows_out = []
    for kind, pairs in (("near", NEAR_PAIRS), ("far", FAR_PAIRS)):
        for a, b in pairs:
            if a not in idx or b not in idx:
                continue
            ia, ib = idx[a], idx[b]
            rows_out.append(
                {
                    "kind": kind,
                    "a": a,
                    "b": b,
                    "cos_unit": round(cos(emb_u[ia], emb_u[ib]), 4),
                    "cos_sentence": round(cos(emb_s[ia], emb_s[ib]), 4),
                    "delta_sent_minus_unit": round(
                        cos(emb_s[ia], emb_s[ib]) - cos(emb_u[ia], emb_u[ib]), 4
                    ),
                }
            )

    # grand_triple checks
    def g(a, b, space):
        return cos(space[idx[a]], space[idx[b]])

    checks = {}
    if all(x in idx for x in ("grand bazaar", "food market", "grand hotel", "grand prix")):
        for name, space in (("unit", emb_u), ("sentence", emb_s)):
            bm = g("grand bazaar", "food market", space)
            bh = g("grand bazaar", "grand hotel", space)
            bp = g("grand bazaar", "grand prix", space)
            checks[name] = {
                "bazaar_market": round(bm, 4),
                "bazaar_hotel": round(bh, 4),
                "bazaar_prix": round(bp, 4),
                "market_gt_hotel": bool(bm > bh),
                "market_gt_prix": bool(bm > bp),
                "grand_triple_pass": bool(bm > bh and bm > bp),
            }

    csv_path = args.out / "probe_pairwise.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "kind",
                "a",
                "b",
                "cos_unit",
                "cos_sentence",
                "delta_sent_minus_unit",
            ],
        )
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    report = {
        "units_path": str(args.units),
        "mask_cities": args.mask_cities,
        "n_probe_units": len(present),
        "probe_units": present,
        "sentences": sent_raw,
        "pairwise": rows_out,
        "grand_triple": checks,
        "decision": (
            "Go B (MiniLM sentence)"
            if checks.get("sentence", {}).get("grand_triple_pass")
            else "Go BGE or inspect — sentence grand_triple failed"
        ),
    }
    (args.out / "probe_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out / "README_PROBE.md").write_text(
        "\n".join(
            [
                "# unit_ctx_probe_v1",
                "",
                f"- mask_cities: {args.mask_cities}",
                f"- grand_triple unit: {checks.get('unit')}",
                f"- grand_triple sentence: {checks.get('sentence')}",
                f"- decision: {report['decision']}",
                "",
                "Files: `probe_pairwise.csv`, `probe_report.json`",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    print("decision:", report["decision"])
    print("saved", args.out)


if __name__ == "__main__":
    main()
