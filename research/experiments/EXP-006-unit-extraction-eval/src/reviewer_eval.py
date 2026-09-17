"""Reviewer-facing table: CIs, baselines, recall only on impression-bearing sentences."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines import stopword_ngrams, urban_object_spans
from match_units import match_sets, parse_pipe_list
from score_eval import VALID_LABELS, load_csv, prf, score_units, span_audit

GOLD = EXP / "gold"
OUT = EXP / "output"


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = successes / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * math.sqrt((p * (1 - p) / n) + z * z / (4 * n * n)) / den
    return round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)


def add_ci(rec: dict, tp: int, n: int, key: str = "P") -> dict:
    lo, hi = wilson(tp, n)
    rec[f"{key}_ci95"] = [lo, hi]
    return rec


def score_method(rows: list[dict], pred_fn, impression_only: bool) -> dict:
    use = [r for r in rows if (r.get("gold_status") or "").strip() == "labeled"]
    if impression_only:
        use = [r for r in use if parse_pipe_list(r.get("gold_units") or "")]
    tp = fp = fn = 0
    for r in use:
        gold = parse_pipe_list(r.get("gold_units") or "")
        pred = pred_fn(r)
        a, b, c = match_sets(pred, gold, relaxed=True)
        tp += a
        fp += b
        fn += c
    out = {"n_sent": len(use), **prf(tp, fp, fn)}
    if tp + fp:
        add_ci(out, tp, tp + fp, "P")
    if tp + fn:
        add_ci(out, tp, tp + fn, "R")
    return out


def main() -> None:
    units = load_csv(GOLD / "units_to_annotate.csv")
    sents = load_csv(GOLD / "sentences_to_annotate.csv")
    unit_m = score_units(units)
    labeled_u = [r for r in units if (r.get("label") or "").strip() in VALID_LABELS]
    kept = [r for r in labeled_u if str(r.get("kept_after_filter")) in {"1", "True", "true"}]
    raw_tp = sum(1 for r in labeled_u if r["label"] == "TP")
    kept_tp = sum(1 for r in kept if r["label"] == "TP")
    unit_m["P_sem_all_ci95"] = list(wilson(raw_tp, len(labeled_u)))
    unit_m["P_sem_filtered_ci95"] = list(wilson(kept_tp, len(kept))) if kept else [None, None]
    span_ok = sum(int(r.get("span_ok_full") or 0) for r in units)
    unit_m["P_span_ci95"] = list(wilson(span_ok, len(units)))

    methods = {
        "rule_raw": lambda r: parse_pipe_list(r.get("system_units_raw") or ""),
        "rule_filtered": lambda r: parse_pipe_list(r.get("system_units_filtered") or ""),
        "urban_span": lambda r: urban_object_spans(r.get("sentence") or ""),
        "stop_ngram": lambda r: stopword_ngrams(r.get("sentence") or "", top_k=5),
    }
    sent_all = {name: score_method(sents, fn, False) for name, fn in methods.items()}
    sent_imp = {name: score_method(sents, fn, True) for name, fn in methods.items()}

    table_rows = []
    for name in methods:
        a, b = sent_all[name], sent_imp[name]
        table_rows.append(
            {
                "method": name,
                "n_labeled_sent": a["n_sent"],
                "n_impression_sent": b["n_sent"],
                "P_all": a["P"],
                "R_all": a["R"],
                "F1_all": a["F1"],
                "P_imp": b["P"],
                "P_imp_ci95": str(b.get("P_ci95")),
                "R_imp": b["R"],
                "R_imp_ci95": str(b.get("R_ci95")),
                "F1_imp": b["F1"],
                "tp_fp_fn_imp": f"{b['tp']}/{b['fp']}/{b['fn']}",
            }
        )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "reviewer_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        w.writerows(table_rows)

    err = Counter(r["label"] for r in labeled_u if r["label"] != "TP")
    report = {
        "annotator": "single-annotator pilot (annotator_a)",
        "unit_precision": unit_m,
        "sentence_all_labeled": sent_all,
        "sentence_impression_only": sent_imp,
        "corpus_span_audit": span_audit(2000, 42),
        "reviewer_primary": {
            "P_span": unit_m["P_span"],
            "P_span_ci95": unit_m["P_span_ci95"],
            "P_sem_filtered": None if not kept else round(kept_tp / len(kept), 4),
            "P_sem_filtered_ci95": unit_m["P_sem_filtered_ci95"],
            "P_sem_raw": round(raw_tp / len(labeled_u), 4),
            "P_sem_raw_ci95": unit_m["P_sem_all_ci95"],
            "error_share_fp": {k: round(err[k] / sum(err.values()), 4) for k in err},
            "best_sentence_method_by_F1_imp": max(sent_imp, key=lambda m: sent_imp[m]["F1"] or -1),
        },
    }
    (OUT / "reviewer_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"table": table_rows, "primary": report["reviewer_primary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
