"""Stratified sample for impression-unit extraction evaluation.

From repo root:
  .\\.venv\\Scripts\\python.exe research\\experiments\\EXP-006-unit-extraction-eval\\src\\sample_eval.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parents[2]
SRC = ROOT / "impression_units" / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_units import (  # noqa: E402
    SENT_SPLIT_RE,
    extract_units_from_text,
    is_noise_sentence,
    load_city_names,
    load_rules,
    normalize_space,
)
from filter_units_modobj import is_boilerplate, tokens as filt_tokens  # noqa: E402
from match_units import span_in_text  # noqa: E402

PAGES_DIR = ROOT / "data" / "corpus_en_plus_local_v1_translated" / "pages"
UNITS_PATH = ROOT / "impression_units" / "output" / "runs" / "en_plus_local_v1_translated" / "units.jsonl"
CITY_CSV = ROOT / "city_intersection_top150_plus_africa_sa.csv"
RULES = ROOT / "impression_units" / "configs" / "rules.yaml"
OUT_DIR = EXP_DIR / "gold"

PREFERRED_CITIES = [
    "Tokyo",
    "Seoul",
    "Paris",
    "Berlin",
    "Istanbul",
    "Dubai",
    "Cairo",
    "São_Paulo",
    "Santiago",
    "Barcelona",
]
SEED = 42
N_SENT_PER_STRATUM = 8
N_UNITS_PER_CITY_SOURCE = 5  # 10 cities × 2 sources × 5 = 100


def rank_band(rank: int) -> str:
    return "top10" if int(rank) <= 10 else "rest"


def city_parts_from_id(city_id: str, city_name: str) -> set[str]:
    parts = set(filt_tokens(city_id.replace("_", " ")))
    parts.update(filt_tokens(city_name))
    return parts - {"new", "san", "los", "la", "de", "the", "el"}


def load_extractor():
    rules = load_rules(RULES)
    return {
        "city_tokens": load_city_names(CITY_CSV),
        "adj_set": {w.lower() for w in rules.get("impression_adjectives", [])},
        "noun_set": {w.lower() for w in rules.get("content_nouns", [])},
        "shell_adj": {w.lower() for w in rules.get("shell_adjectives", [])},
        "noise_phrases": {w.lower() for w in rules.get("noise_phrases", [])},
        "blocked": {w.lower() for w in rules.get("blocked_tokens", [])},
        "blocked_units": {w.lower() for w in rules.get("blocked_units", [])},
        "min_tokens": int(rules.get("min_tokens", 2)),
        "max_tokens": int(rules.get("max_tokens", 4)),
        "min_chars_page": int(rules.get("min_chars_page", 300)),
    }


def extract_from_sentence(sent: str, ex: dict) -> list[str]:
    pairs = extract_units_from_text(
        sent,
        adj_set=ex["adj_set"],
        noun_set=ex["noun_set"],
        city_tokens=ex["city_tokens"],
        blocked=ex["blocked"],
        shell_adj=ex["shell_adj"],
        noise_phrases=ex["noise_phrases"],
        min_tokens=ex["min_tokens"],
        max_tokens=ex["max_tokens"],
    )
    return [u for u, _ in pairs if u.lower() not in ex["blocked_units"]]


def sent_id_of(city_id: str, url: str, sent: str) -> str:
    h = hashlib.md5(f"{city_id}\t{url}\t{sent}".encode("utf-8")).hexdigest()[:12]
    return f"{city_id}__{h}"


def recover_full_sentence(page_text: str, trunc: str, noise: set[str]) -> str:
    trunc_n = normalize_space(trunc)
    if not trunc_n:
        return ""
    for sent in SENT_SPLIT_RE.split(page_text or ""):
        sent_n = normalize_space(sent)
        if not sent_n or is_noise_sentence(sent_n, noise):
            continue
        if sent_n == trunc_n or sent_n.startswith(trunc_n) or trunc_n in sent_n:
            return sent_n
    return trunc_n


def sample_sentences(cities: list[str], ex: dict, rng: random.Random) -> list[dict]:
    strata: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for city_id in cities:
        path = PAGES_DIR / f"{city_id}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                page = json.loads(line)
                text = (page.get("text") or "").strip()
                if len(text) < ex["min_chars_page"]:
                    continue
                src = str(page.get("corpus_source") or "")
                if src not in {"en_crawl", "local_language_crawl"}:
                    continue
                rank = int(page.get("rank") or 0)
                band = rank_band(rank)
                url = str(page.get("url") or "")
                city_name = str(page.get("city_name") or city_id)
                for sent in SENT_SPLIT_RE.split(text):
                    sent = normalize_space(sent)
                    if len(sent) < 8 or is_noise_sentence(sent, ex["noise_phrases"]):
                        continue
                    if len(tokenize_alpha(sent)) < 5:
                        continue
                    rec = {
                        "city_id": city_id,
                        "city_name": city_name,
                        "corpus_source": src,
                        "rank": rank,
                        "rank_band": band,
                        "url": url,
                        "sentence": sent,
                    }
                    strata[(city_id, src, band)].append(rec)

    rows: list[dict] = []
    stratum_counts = []
    for city_id in cities:
        for src in ("en_crawl", "local_language_crawl"):
            for band in ("top10", "rest"):
                pool = strata.get((city_id, src, band), [])
                # unique sentences
                uniq = []
                seen = set()
                for r in pool:
                    k = r["sentence"].lower()
                    if k in seen:
                        continue
                    seen.add(k)
                    uniq.append(r)
                rng.shuffle(uniq)
                take = uniq[:N_SENT_PER_STRATUM]
                stratum_counts.append(
                    {
                        "city_id": city_id,
                        "corpus_source": src,
                        "rank_band": band,
                        "pool": len(uniq),
                        "sampled": len(take),
                    }
                )
                rows.extend(take)

    for r in rows:
        raw = extract_from_sentence(r["sentence"], ex)
        parts = city_parts_from_id(r["city_id"], r["city_name"])
        kept = [u for u in raw if not is_boilerplate(u, parts)]
        r["sent_id"] = sent_id_of(r["city_id"], r["url"], r["sentence"])
        r["system_units_raw"] = " | ".join(raw)
        r["system_units_filtered"] = " | ".join(kept)
        r["n_system_raw"] = len(raw)
        r["n_system_filtered"] = len(kept)
        r["gold_status"] = "unlabeled"
        r["gold_units"] = ""
        r["annotator"] = ""
        r["notes"] = ""
    return rows, stratum_counts


def tokenize_alpha(text: str) -> list[str]:
    return [t for t in text.split() if any(c.isalpha() for c in t)]


def load_page_index(cities: list[str]) -> dict[tuple[str, str], str]:
    """(city_id, url) -> page text. URLs can collide across sources; last wins is ok."""
    idx: dict[tuple[str, str], str] = {}
    for city_id in cities:
        path = PAGES_DIR / f"{city_id}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                page = json.loads(line)
                url = str(page.get("url") or "")
                idx[(city_id, url)] = page.get("text") or ""
    return idx


def sample_units(cities: list[str], ex: dict, rng: random.Random) -> list[dict]:
    pools: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    city_set = set(cities)
    with UNITS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            o = json.loads(line)
            city_id = str(o.get("city_id") or "")
            if city_id not in city_set:
                continue
            src = str(o.get("corpus_source") or "")
            if src not in {"en_crawl", "local_language_crawl"}:
                continue
            unit = str(o.get("unit_text") or "")
            if not unit:
                continue
            parts = city_parts_from_id(city_id, str(o.get("city_name") or city_id))
            kept = not is_boilerplate(unit, parts)
            key = (city_id, src, "kept" if kept else "dropped")
            pools[key].append(o)

    # 10×2×5: prefer 3 kept + 2 dropped per city×source (precision on both stages)
    rows: list[dict] = []
    page_idx = load_page_index(cities)
    for city_id in cities:
        for src in ("en_crawl", "local_language_crawl"):
            kept_pool = pools.get((city_id, src, "kept"), [])
            drop_pool = pools.get((city_id, src, "dropped"), [])
            rng.shuffle(kept_pool)
            rng.shuffle(drop_pool)
            n_drop = min(2, len(drop_pool), N_UNITS_PER_CITY_SOURCE)
            n_kept = min(N_UNITS_PER_CITY_SOURCE - n_drop, len(kept_pool))
            chosen = kept_pool[:n_kept] + drop_pool[:n_drop]
            if len(chosen) < N_UNITS_PER_CITY_SOURCE:
                extra = [x for x in (kept_pool + drop_pool) if x not in chosen]
                rng.shuffle(extra)
                chosen.extend(extra[: N_UNITS_PER_CITY_SOURCE - len(chosen)])
            for o in chosen:
                unit = str(o.get("unit_text") or "")
                trunc = str(o.get("source_sentence") or "")
                city_name = str(o.get("city_name") or city_id)
                url = str(o.get("url") or "")
                full = recover_full_sentence(
                    page_idx.get((city_id, url), ""), trunc, ex["noise_phrases"]
                )
                parts = city_parts_from_id(city_id, city_name)
                kept = not is_boilerplate(unit, parts)
                rows.append(
                    {
                        "unit_id": o.get("unit_id") or "",
                        "unit_text": unit,
                        "city_id": city_id,
                        "city_name": city_name,
                        "corpus_source": str(o.get("corpus_source") or ""),
                        "rank": int(o.get("rank") or 0),
                        "rank_band": rank_band(int(o.get("rank") or 0)),
                        "url": url,
                        "source_sentence_trunc": trunc,
                        "source_sentence_full": full,
                        "span_ok_trunc": int(span_in_text(unit, trunc)),
                        "span_ok_full": int(span_in_text(unit, full)),
                        "kept_after_filter": int(kept),
                        "label": "",
                        "annotator": "",
                        "notes": "",
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    from match_units import _self_check

    _self_check()
    rng = random.Random(SEED)
    ex = load_extractor()
    cities = list(PREFERRED_CITIES)
    sent_rows, stratum_counts = sample_sentences(cities, ex, rng)
    unit_rows = sample_units(cities, ex, rng)

    sent_fields = [
        "sent_id",
        "city_id",
        "city_name",
        "corpus_source",
        "rank",
        "rank_band",
        "url",
        "sentence",
        "system_units_raw",
        "system_units_filtered",
        "n_system_raw",
        "n_system_filtered",
        "gold_status",
        "gold_units",
        "annotator",
        "notes",
    ]
    unit_fields = [
        "unit_id",
        "unit_text",
        "city_id",
        "city_name",
        "corpus_source",
        "rank",
        "rank_band",
        "url",
        "source_sentence_trunc",
        "source_sentence_full",
        "span_ok_trunc",
        "span_ok_full",
        "kept_after_filter",
        "label",
        "annotator",
        "notes",
    ]
    write_csv(OUT_DIR / "sentences_to_annotate.csv", sent_rows, sent_fields)
    write_csv(OUT_DIR / "units_to_annotate.csv", unit_rows, unit_fields)
    write_csv(
        OUT_DIR / "stratum_counts.csv",
        stratum_counts,
        ["city_id", "corpus_source", "rank_band", "pool", "sampled"],
    )

    n_span = sum(int(r["span_ok_full"]) for r in unit_rows)
    print(
        json.dumps(
            {
                "n_sentences": len(sent_rows),
                "n_units": len(unit_rows),
                "n_cities": len(cities),
                "unit_span_ok_full": n_span,
                "unit_p_span_full": round(n_span / len(unit_rows), 4) if unit_rows else None,
                "sentences_csv": str(OUT_DIR / "sentences_to_annotate.csv"),
                "units_csv": str(OUT_DIR / "units_to_annotate.csv"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
