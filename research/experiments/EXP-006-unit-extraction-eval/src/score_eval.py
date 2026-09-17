"""Score extraction eval CSVs after gold labels are filled.

From repo root:
  .\\.venv\\Scripts\\python.exe research\\experiments\\EXP-006-unit-extraction-eval\\src\\score_eval.py
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "impression_units" / "src"))

from match_units import match_sets, parse_pipe_list, span_in_text  # noqa: E402

GOLD = EXP_DIR / "gold"
OUT = EXP_DIR / "output"
VALID_LABELS = {"TP", "FP-form", "FP-span", "FP-boilerplate"}


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) else None
    r = tp / (tp + fn) if (tp + fn) else None
    if p is None or r is None or (p + r) == 0:
        f1 = None
    else:
        f1 = 2 * p * r / (p + r)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "P": None if p is None else round(p, 4),
        "R": None if r is None else round(r, 4),
        "F1": None if f1 is None else round(f1, 4),
    }


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score_units(rows: list[dict]) -> dict:
    labeled = [r for r in rows if (r.get("label") or "").strip() in VALID_LABELS]
    span_n = len(rows)
    span_ok = sum(int(r.get("span_ok_full") or 0) for r in rows)
    counts = Counter((r.get("label") or "").strip() for r in labeled)
    tp = counts["TP"]
    fp = sum(counts[k] for k in ("FP-form", "FP-span", "FP-boilerplate"))
    by_filter = {"kept": Counter(), "dropped": Counter()}
    for r in labeled:
        bucket = "kept" if str(r.get("kept_after_filter")) in {"1", "True", "true"} else "dropped"
        by_filter[bucket][(r.get("label") or "").strip()] += 1

    def p_from_counter(c: Counter) -> dict | None:
        n = sum(c.values())
        if not n:
            return None
        return {
            "n": n,
            "P_sem": round(c["TP"] / n, 4),
            "FP-form": c["FP-form"],
            "FP-span": c["FP-span"],
            "FP-boilerplate": c["FP-boilerplate"],
            "TP": c["TP"],
        }

    return {
        "n_sampled": span_n,
        "n_labeled": len(labeled),
        "P_span": round(span_ok / span_n, 4) if span_n else None,
        "label_counts": dict(counts),
        "P_sem_all_labeled": round(tp / (tp + fp), 4) if (tp + fp) else None,
        "P_sem_filtered_kept": p_from_counter(by_filter["kept"]),
        "P_sem_filter_dropped": p_from_counter(by_filter["dropped"]),
        "error_share_among_fp": {
            k: round(counts[k] / fp, 4) if fp else None
            for k in ("FP-form", "FP-span", "FP-boilerplate")
        },
    }


def score_sentences(rows: list[dict]) -> dict:
    labeled = [r for r in rows if (r.get("gold_status") or "").strip() == "labeled"]
    out: dict = {"n_sampled": len(rows), "n_labeled": len(labeled), "by_match": {}}
    for relaxed, name in ((False, "exact"), (True, "relaxed")):
        slices = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "n_sent": 0})
        for r in labeled:
            gold = parse_pipe_list(r.get("gold_units") or "")
            raw = parse_pipe_list(r.get("system_units_raw") or "")
            kept = parse_pipe_list(r.get("system_units_filtered") or "")
            keys = [
                ("raw", raw),
                ("filtered", kept),
            ]
            src = r.get("corpus_source") or "unknown"
            for stage, pred in keys:
                tp, fp, fn = match_sets(pred, gold, relaxed=relaxed)
                for sl in (f"{stage}|all", f"{stage}|{src}"):
                    slices[sl]["tp"] += tp
                    slices[sl]["fp"] += fp
                    slices[sl]["fn"] += fn
                    slices[sl]["n_sent"] += 1
        out["by_match"][name] = {k: {**v, **prf(v["tp"], v["fp"], v["fn"])} for k, v in slices.items()}
    return out


def span_audit(n: int, seed: int) -> dict:
    units_path = (
        ROOT / "impression_units" / "output" / "runs" / "en_plus_local_v1_translated" / "units.jsonl"
    )
    rng = random.Random(seed)
    reservoir: list[dict] = []
    total = 0
    with units_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            o = json.loads(line)
            if len(reservoir) < n:
                reservoir.append(o)
            else:
                j = rng.randint(0, total - 1)
                if j < n:
                    reservoir[j] = o
    ok = 0
    for o in reservoir:
        if span_in_text(str(o.get("unit_text") or ""), str(o.get("source_sentence") or "")):
            ok += 1
    return {
        "n_units_in_file_seen": total,
        "n_audit": len(reservoir),
        "P_span_vs_stored_sentence": round(ok / len(reservoir), 4) if reservoir else None,
        "note": "stored source_sentence is truncated at 240 chars; sample CSV uses recovered full sentence",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", type=Path, default=GOLD / "sentences_to_annotate.csv")
    ap.add_argument("--units", type=Path, default=GOLD / "units_to_annotate.csv")
    ap.add_argument("--span-audit", type=int, default=2000)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "units_precision": score_units(load_csv(args.units)) if args.units.exists() else None,
        "sentences": score_sentences(load_csv(args.sentences)) if args.sentences.exists() else None,
    }
    if args.span_audit:
        report["corpus_span_audit"] = span_audit(args.span_audit, seed=42)
    (OUT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
