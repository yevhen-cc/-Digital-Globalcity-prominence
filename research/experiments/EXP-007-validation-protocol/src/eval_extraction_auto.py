# -*- coding: utf-8 -*-
"""Layer A: automatic extraction metrics (P_span, lexicon baselines, funnel)."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "research" / "experiments" / "EXP-006-unit-extraction-eval" / "src"))
sys.path.insert(0, str(ROOT / "impression_units" / "src"))

from baselines import stopword_ngrams, urban_object_spans  # noqa: E402
from filter_units_modobj import is_boilerplate  # noqa: E402
from match_units import match_sets, span_in_text  # noqa: E402

from extract_units import (  # noqa: E402
    DEFAULT_CITY_CSV,
    DEFAULT_RULES,
    extract_units_from_text,
    load_city_names,
    load_rules,
)

RAW = ROOT / "impression_units/output/runs/en_plus_local_v1_translated/units.jsonl"
FILT = ROOT / "impression_units/output/runs/en_plus_local_v1_translated/units_filtered_modobj.jsonl"
REPORT = ROOT / "impression_units/output/runs/en_plus_local_v1_translated/report.json"
BEST = ROOT / "impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1/best_params.json"
UNIQUE = ROOT / "impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1/unique_unit_topics.jsonl"
OUT = Path(__file__).resolve().parents[1] / "output" / "A_extraction_auto"


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = successes / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * math.sqrt((p * (1 - p) / n) + z * z / (4 * n * n)) / den
    return round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) else None
    r = tp / (tp + fn) if (tp + fn) else None
    f1 = None if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)
    rec = {"tp": tp, "fp": fp, "fn": fn, "P": p, "R": r, "F1": f1, "n_pred": tp + fp, "n_gold": tp + fn}
    if tp + fp:
        rec["P_ci95"] = list(wilson(tp, tp + fp))
    if tp + fn:
        rec["R_ci95"] = list(wilson(tp, tp + fn))
    return rec


def p_span_file(path: Path) -> dict:
    n = ok = 0
    unique = set()
    pages = set()
    missing_sent = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            unit = str(o.get("unit_text") or o.get("unit") or "")
            sent = str(o.get("source_sentence") or "")
            pid = o.get("page_id")
            if pid:
                pages.add(pid)
            n += 1
            unique.add(unit.strip().lower())
            if not sent.strip():
                missing_sent += 1
                continue
            if span_in_text(unit, sent):
                ok += 1
    lo, hi = wilson(ok, n) if n else (None, None)
    return {
        "n": n,
        "n_unique_phrases": len(unique),
        "n_pages": len(pages),
        "n_span_ok": ok,
        "n_missing_sentence": missing_sent,
        "P_span": round(ok / n, 4) if n else None,
        "P_span_ci95": [lo, hi],
        "path": str(path),
    }


def load_extractor():
    rules = load_rules(DEFAULT_RULES)
    city_tokens = load_city_names(DEFAULT_CITY_CSV)
    return {
        "adj_set": {w.lower() for w in rules.get("impression_adjectives", [])},
        "noun_set": {w.lower() for w in rules.get("content_nouns", [])},
        "shell_adj": {w.lower() for w in rules.get("shell_adjectives", [])},
        "noise_phrases": {w.lower() for w in rules.get("noise_phrases", [])},
        "blocked": {w.lower() for w in rules.get("blocked_tokens", [])},
        "city_tokens": city_tokens,
        "city_parts": {t for t in city_tokens if len(t) >= 4} - {"new", "san", "los", "the"},
        "min_tokens": int(rules.get("min_tokens", 2)),
        "max_tokens": int(rules.get("max_tokens", 4)),
    }


def extract_raw(sent: str, cfg: dict) -> list[str]:
    pairs = extract_units_from_text(
        sent,
        adj_set=cfg["adj_set"],
        noun_set=cfg["noun_set"],
        city_tokens=cfg["city_tokens"],
        blocked=cfg["blocked"],
        shell_adj=cfg["shell_adj"],
        noise_phrases=cfg["noise_phrases"],
        min_tokens=cfg["min_tokens"],
        max_tokens=cfg["max_tokens"],
    )
    out, seen = [], set()
    for u, _ in pairs:
        k = u.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(u)
    return out


def extract_filtered(sent: str, cfg: dict) -> list[str]:
    return [u for u in extract_raw(sent, cfg) if not is_boilerplate(u, cfg["city_parts"])]


def collect_unique_sentences(path: Path, cap: int, seed: int = 42) -> list[str]:
    seen: set[str] = set()
    sents: list[str] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            s = str(o.get("source_sentence") or "").strip()
            if len(s) < 8:
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            sents.append(s)
    rng = random.Random(seed)
    if len(sents) > cap:
        sents = rng.sample(sents, cap)
    return sents


def score_methods(sents: list[str], cfg: dict) -> dict:
    methods = {
        "rule_raw": lambda s: extract_raw(s, cfg),
        "rule_filtered": lambda s: extract_filtered(s, cfg),
        "urban_span": urban_object_spans,
        "stop_ngram": lambda s: stopword_ngrams(s, top_k=5),
    }
    out = {}
    for name, fn in methods.items():
        tp = fp = fn_ = 0
        n_empty_gold = 0
        for s in sents:
            gold = urban_object_spans(s)
            pred = fn(s)
            if not gold:
                n_empty_gold += 1
            a, b, c = match_sets(pred, gold, relaxed=True)
            tp += a
            fp += b
            fn_ += c
        rec = prf(tp, fp, fn_)
        rec["n_sentences"] = len(sents)
        rec["n_sentences_gold_empty"] = n_empty_gold
        rec["note"] = "gold = Urban-object 2–4gram heuristic, not human labels"
        out[name] = rec
    return out


def funnel() -> tuple[list[dict], dict, dict]:
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    bp = json.loads(BEST.read_text(encoding="utf-8"))
    n_in = n_noise = 0
    with UNIQUE.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            tid = int(json.loads(line).get("topic_id", -1))
            if tid >= 0:
                n_in += 1
            else:
                n_noise += 1
    raw = p_span_file(RAW)  # also n / unique
    filt = p_span_file(FILT)
    return [
        {"stage": "pages_intent", "n": 8000, "note": "50 cities × (en 100 + local 100 on 30 cities)"},
        {"stage": "pages_after_url_dedup", "n": int(rep["stats"]["pages_seen"]), "note": "en+local merged"},
        {"stage": "pages_with_units", "n": int(rep["stats"]["pages_with_units"]), "note": ""},
        {
            "stage": "units_raw_occurrences",
            "n": int(rep["stats"]["units_total"]),
            "n_unique": raw["n_unique_phrases"],
            "en": int(rep["stats"]["units__en_crawl"]),
            "local": int(rep["stats"]["units__local_language_crawl"]),
        },
        {
            "stage": "units_filtered_modobj",
            "n": filt["n"],
            "n_unique": filt["n_unique_phrases"],
            "n_pages": filt["n_pages"],
            "keep_rate_occ": round(filt["n"] / raw["n"], 4) if raw["n"] else None,
        },
        {
            "stage": "clustering_fit_unique",
            "n": int(bp["metrics"]["n_documents"]),
            "note": "min_freq>=2",
        },
        {
            "stage": "non_noise_unique",
            "n": n_in,
            "n_topics": int(bp["metrics"]["n_topics"]),
        },
        {
            "stage": "noise_unique",
            "n": n_noise,
            "outlier_ratio": bp["metrics"]["outlier_ratio"],
        },
    ], raw, filt


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    funnel_rows, raw_span, filt_span = funnel()
    Path(OUT / "funnel.json").write_text(json.dumps(funnel_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    import pandas as pd

    pd.DataFrame(funnel_rows).to_csv(OUT / "funnel.csv", index=False, encoding="utf-8-sig")
    (OUT / "p_span_full.json").write_text(
        json.dumps({"raw": raw_span, "filtered": filt_span}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    cfg = load_extractor()
    sents = collect_unique_sentences(RAW, cap=4000)
    methods = score_methods(sents, cfg)
    rows = []
    for name, rec in methods.items():
        row = {"method": name}
        for k, v in rec.items():
            if isinstance(v, float):
                row[k] = round(v, 4)
            else:
                row[k] = v
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "vs_lexicon_baselines.csv", index=False, encoding="utf-8-sig")
    (OUT / "vs_lexicon_baselines.json").write_text(json.dumps(methods, indent=2), encoding="utf-8")
    print("P_span filtered", filt_span["P_span"], "n", filt_span["n"])
    print("P_span raw", raw_span["P_span"], "n", raw_span["n"])
    print("baseline sentences", len(sents))
    for r in rows:
        print(r["method"], "P", r.get("P"), "R", r.get("R"), "F1", r.get("F1"))


if __name__ == "__main__":
    main()
