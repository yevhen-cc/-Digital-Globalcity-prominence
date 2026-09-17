# -*- coding: utf-8 -*-
"""Shared helpers for EXP-004 contextual unit / sentence clustering."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

import numpy as np

def load_city_mask_phrases() -> list[str]:
    from run_geo_ablation_bertopic import city_phrases_for_mask

    return city_phrases_for_mask()


def mask_cities_protect_unit(text: str, unit: str, city_phrases: list[str]) -> str:
    """Replace city names with [CITY]; keep the unit phrase itself intact."""
    from run_geo_ablation_bertopic import mask_geo_text

    sent = (text or "").strip()
    u = (unit or "").strip()
    if not sent:
        return ""
    prot = "<<<UNITPHRASE>>>"
    if u:
        sent = re.sub(re.escape(u), prot, sent, flags=re.IGNORECASE)
    sent = mask_geo_text(sent, city_phrases, [])
    if u:
        sent = sent.replace(prot, u)
    return sent


def modal_sentence_for_unit(rows: list[dict], unit_key: str) -> str:
    """Most frequent source_sentence for a unit_text (lower key)."""
    ctr: Counter[str] = Counter()
    for r in rows:
        key = (r.get("unit_text") or "").strip().lower()
        if key != unit_key:
            continue
        s = (r.get("source_sentence") or "").strip()
        if s:
            ctr[s] += 1
    if not ctr:
        return unit_key
    return ctr.most_common(1)[0][0]


def top_sentences_for_unit(rows: list[dict], unit_key: str, k: int = 5) -> list[str]:
    ctr: Counter[str] = Counter()
    for r in rows:
        key = (r.get("unit_text") or "").strip().lower()
        if key != unit_key:
            continue
        s = (r.get("source_sentence") or "").strip()
        if s:
            ctr[s] += 1
    return [s for s, _ in ctr.most_common(k)]


def build_embed_texts_for_units(
    docs: list[str],
    rows: list[dict],
    *,
    embed_field: str,
    mask_cities: bool,
    sentence_pool: str = "modal",
) -> tuple[list[str], dict]:
    """Return one embed string per unique unit in docs order + stats."""
    city_phrases = load_city_mask_phrases() if mask_cities else []
    texts: list[str] = []
    n_masked = 0
    for doc in docs:
        key = doc.strip().lower()
        if embed_field == "unit":
            raw = doc
        elif sentence_pool == "mean5":
            # placeholder: caller will mean-pool vectors; here return modal for single-vector path
            raw = modal_sentence_for_unit(rows, key)
        else:
            raw = modal_sentence_for_unit(rows, key)
        if mask_cities:
            masked = mask_cities_protect_unit(raw, doc, city_phrases)
            if "[CITY]" in masked:
                n_masked += 1
            texts.append(masked)
        else:
            texts.append(raw)
    stats = {
        "embed_field": embed_field,
        "mask_cities": mask_cities,
        "sentence_pool": sentence_pool,
        "n_docs": len(docs),
        "n_texts_with_city_mask": n_masked,
        "n_city_phrases": len(city_phrases),
    }
    return texts, stats


def encode_unit_mean_sentences(
    docs: list[str],
    rows: list[dict],
    encode_fn,
    *,
    mask_cities: bool,
    max_sents: int = 5,
    batch_size: int = 64,
) -> tuple[np.ndarray, dict]:
    """Mean-pool up to max_sents distinct source sentences per unit (L2 after mean)."""
    city_phrases = load_city_mask_phrases() if mask_cities else []
    all_sents: list[str] = []
    spans: list[tuple[int, int]] = []
    n_masked = 0
    for doc in docs:
        key = doc.strip().lower()
        sents = top_sentences_for_unit(rows, key, max_sents)
        if not sents:
            sents = [doc]
        start = len(all_sents)
        for s in sents:
            if mask_cities:
                m = mask_cities_protect_unit(s, doc, city_phrases)
                if "[CITY]" in m:
                    n_masked += 1
                all_sents.append(m)
            else:
                all_sents.append(s)
        spans.append((start, len(all_sents)))
    emb_all = encode_fn(all_sents, batch_size=batch_size)
    out = []
    for a, b in spans:
        block = emb_all[a:b]
        v = block.mean(axis=0)
        nrm = float(np.linalg.norm(v))
        out.append(v / nrm if nrm > 1e-9 else v)
    stats = {
        "embed_field": "sentence",
        "mask_cities": mask_cities,
        "sentence_pool": f"mean{max_sents}",
        "n_docs": len(docs),
        "n_sentence_vectors": len(all_sents),
        "n_texts_with_city_mask": n_masked,
        "n_city_phrases": len(city_phrases),
    }
    return np.asarray(out, dtype=np.float32), stats


def word_count(s: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", s or ""))


def build_unique_sentences(
    rows: list[dict],
    *,
    max_words: int = 40,
    min_sent_freq: int = 1,
    mask_cities: bool = True,
) -> tuple[list[str], dict[str, str], list[dict], dict]:
    """
    Unique source_sentence documents for control C.
    Returns: canon_sents, lower->canon, occurrence rows with sent_key, stats
    """
    city_phrases = load_city_mask_phrases() if mask_cities else []
    freq: Counter[str] = Counter()
    canon: dict[str, str] = {}
    unit_in_sent: dict[str, Counter[str]] = defaultdict(Counter)
    page_meta: dict[str, dict] = {}

    for r in rows:
        s = (r.get("source_sentence") or "").strip()
        if not s or word_count(s) > max_words or word_count(s) < 4:
            continue
        key = s.lower()
        freq[key] += 1
        if key not in canon:
            canon[key] = s
        u = (r.get("unit_text") or "").strip()
        if u:
            unit_in_sent[key][u] += 1
        page_meta.setdefault(
            key,
            {
                "page_ids": set(),
                "city_ids": Counter(),
            },
        )
        pid = r.get("page_id") or ""
        if pid:
            page_meta[key]["page_ids"].add(pid)
        cid = r.get("city_id") or r.get("city_name") or ""
        if cid:
            page_meta[key]["city_ids"][cid] += 1

    eligible = [k for k, c in freq.items() if c >= min_sent_freq]
    eligible.sort(key=lambda k: (-freq[k], k))
    docs = [canon[k] for k in eligible]
    embed_texts = []
    for d in docs:
        if mask_cities:
            # no single unit to protect; mask all cities
            from run_geo_ablation_bertopic import mask_geo_text

            embed_texts.append(mask_geo_text(d, city_phrases, []))
        else:
            embed_texts.append(d)

    # occurrence rows keyed by sentence
    occ_rows = []
    for r in rows:
        s = (r.get("source_sentence") or "").strip()
        if not s:
            continue
        key = s.lower()
        if key not in canon or freq[key] < min_sent_freq:
            continue
        if word_count(s) > max_words or word_count(s) < 4:
            continue
        occ_rows.append({**r, "sent_key": key})

    stats = {
        "n_unique_sentences": len(docs),
        "n_occurrence_rows": len(occ_rows),
        "max_words": max_words,
        "min_sent_freq": min_sent_freq,
        "mask_cities": mask_cities,
        "median_sent_freq": float(np.median([freq[k] for k in eligible])) if eligible else 0,
    }
    return docs, {k: canon[k] for k in eligible}, occ_rows, {
        **stats,
        "embed_texts": embed_texts,
        "freq": dict(freq),
        "unit_in_sent": {k: dict(unit_in_sent[k]) for k in eligible},
        "page_meta": {
            k: {
                "n_pages": len(page_meta[k]["page_ids"]),
                "top_city": page_meta[k]["city_ids"].most_common(1)[0][0]
                if page_meta[k]["city_ids"]
                else "",
            }
            for k in eligible
        },
    }
