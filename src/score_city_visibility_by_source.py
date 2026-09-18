# -*- coding: utf-8 -*-
"""City Visibility'_c (online network effect) from page ranks and text length.

Writes city_visibility.csv. A later step (`run_three_models.py --visibility`)
reads that file: overall_adjusted = overall_S * Visibility'_c.

V_c,src = sum_p w_{c,p} * text_length_p  within one source
equal:            V = 0.5 V_en + 0.5 V_loc if both sources have pages, else the one that exists
effective_pages:  V = (n_en V_en + n_loc V_loc) / (n_en + n_loc)
                  n = pages in that source (all pages, including those later unused for TS)
Then V' = V / max V.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

EN_SRC = "en_crawl"
LOC_SRC = "local_language_crawl"


def rank_weight(rank: int) -> float:
    return 1.0 / math.log2(int(rank) + 1.0)


def normalize_source(raw: str | None) -> str:
    return LOC_SRC if (raw or "").strip() == LOC_SRC else EN_SRC


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="city_visibility.csv")
    ap.add_argument(
        "--source-blend",
        choices=["mixed", "equal", "effective_pages"],
        default="effective_pages",
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    raw: dict[str, dict[str, dict]] = defaultdict(
        lambda: {
            EN_SRC: {"sum_w_len": 0.0, "n_pages": 0, "city_name": ""},
            LOC_SRC: {"sum_w_len": 0.0, "n_pages": 0, "city_name": ""},
        }
    )
    for path in sorted(args.pages_dir.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                cid = str(o.get("city_id") or path.stem)
                src = normalize_source(o.get("corpus_source"))
                rank = int(o.get("rank") or 0)
                w = rank_weight(rank)
                text = o.get("text") or ""
                tl = int(o.get("text_length") or len(text))
                # after translation, prefer translated text length for V_loc
                if o.get("translated"):
                    tl = len(text)
                raw[cid][src]["sum_w_len"] += w * tl
                raw[cid][src]["n_pages"] += 1
                raw[cid][src]["city_name"] = o.get("city_name") or cid.replace("_", " ")

    rows = []
    for cid in sorted(raw):
        en, loc = raw[cid][EN_SRC], raw[cid][LOC_SRC]
        name = en["city_name"] or loc["city_name"] or cid
        ven, vloc = en["sum_w_len"], loc["sum_w_len"]
        nen, nloc = en["n_pages"], loc["n_pages"]
        if args.source_blend == "mixed":
            v = ven + vloc
            blend = "mixed"
            w_en, w_loc = (ven / v if v else 1.0), (vloc / v if v else 0.0)
        elif nloc <= 0:
            v, blend, w_en, w_loc = ven, "en_only", 1.0, 0.0
        elif nen <= 0:
            v, blend, w_en, w_loc = vloc, "loc_only", 0.0, 1.0
        elif args.source_blend == "equal":
            v, blend, w_en, w_loc = 0.5 * ven + 0.5 * vloc, "equal", 0.5, 0.5
        else:
            tot = nen + nloc
            w_en, w_loc = nen / tot, nloc / tot
            v, blend = w_en * ven + w_loc * vloc, "effective_pages"
        rows.append(
            {
                "city_id": cid,
                "city_name": name,
                "n_pages_en": nen,
                "n_pages_loc": nloc,
                "visibility_en": round(ven, 6),
                "visibility_loc": round(vloc, 6),
                "blend": blend,
                "w_en": round(w_en, 6),
                "w_loc": round(w_loc, 6),
                "visibility_raw": round(v, 6),
                "visibility_normalized": 0.0,
            }
        )
    vmax = max(r["visibility_raw"] for r in rows) or 1.0
    for r in rows:
        r["visibility_normalized"] = round(r["visibility_raw"] / vmax, 6)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out} cities={len(rows)} blend={args.source_blend} max={vmax:.2f}")


if __name__ == "__main__":
    main()
