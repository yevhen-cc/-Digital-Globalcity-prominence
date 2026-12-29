# -*- coding: utf-8 -*-
"""Shared helpers for contextual unit / sentence clustering."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from paths import CITIES_CSV
import numpy as np
import yaml


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_units(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def unique_corpus(
    rows: list[dict],
    min_unit_freq: int,
    max_unique: int | None,
) -> tuple[list[str], dict[str, int], list[dict]]:
    """Return unique texts for clustering, freq map, and all occurrence rows."""
    freq: Counter[str] = Counter()
    for r in rows:
        t = (r.get("unit_text") or "").strip()
        if t:
            freq[t.lower()] += 1

    canon: dict[str, str] = {}
    for r in rows:
        t = (r.get("unit_text") or "").strip()
        if not t:
            continue
        key = t.lower()
        if key not in canon:
            canon[key] = t

    eligible = [k for k, c in freq.items() if c >= min_unit_freq]
    eligible.sort(key=lambda k: (-freq[k], k))
    if max_unique is not None:
        eligible = eligible[:max_unique]

    docs = [canon[k] for k in eligible]
    return docs, dict(freq), rows


def city_phrases_for_mask() -> list[str]:
    phrases: list[str] = []
    if CITIES_CSV.exists():
        with CITIES_CSV.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                city = (row.get("City") or row.get("city_name") or "").strip()
                if not city:
                    continue
                phrases.append(city)
                phrases.append(city.replace(" ", "_"))
                phrases.append(city.replace(" ", ""))
                ascii_city = (
                    city.replace("ã", "a")
                    .replace("á", "a")
                    .replace("é", "e")
                    .replace("ó", "o")
                    .replace("ü", "u")
                    .replace("São", "Sao")
                )
                if ascii_city != city:
                    phrases.append(ascii_city)
                    phrases.append(ascii_city.replace(" ", "_"))
    aliases = [
        "new york city",
        "new york",
        "nyc",
        "manhattan",
        "brooklyn",
        "los angeles",
        "abu dhabi",
        "hong kong",
        "kuala lumpur",
        "tel aviv",
        "sao paulo",
        "são paulo",
        "cape town",
        "rio de janeiro",
        "parisian",
        "londoner",
        "singaporean",
        "emirati",
        "uae",
        "klcc",
    ]
    phrases.extend(aliases)
    uniq: list[str] = []
    seen: set[str] = set()
    for p in sorted(phrases, key=len, reverse=True):
        key = p.lower()
        if len(p) < 3 or key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    return uniq


def mask_geo_text(text: str, city_phrases: list[str], place_phrases: list[str]) -> str:
    out = text
    for p in sorted(place_phrases, key=len, reverse=True):
        out = re.sub(re.escape(p), "[PLACE]", out, flags=re.IGNORECASE)
    for p in city_phrases:
        if " " in p or "_" in p or len(p) >= 5:
            out = re.sub(re.escape(p), "[CITY]", out, flags=re.IGNORECASE)
        else:
            out = re.sub(rf"\b{re.escape(p)}\b", "[CITY]", out, flags=re.IGNORECASE)
    return out


class MiniLMEncoder:
    """Mean-pool MiniLM without SentenceTransformer AutoProcessor (HF offline)."""

    def __init__(self, model_path: str):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_seq_length = 256

    def encode(
        self,
        sentences,
        batch_size: int = 64,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        **kwargs,
    ):
        torch = self.torch
        texts = list(sentences)
        out = []
        rng = range(0, len(texts), batch_size)
        if show_progress_bar:
            try:
                from tqdm import tqdm

                rng = tqdm(rng, desc="SBERT")
            except Exception:
                pass
        for start in rng:
            batch = texts[start : start + batch_size]
            toks = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            toks = {k: v.to(self.device) for k, v in toks.items()}
            with torch.no_grad():
                hidden = self.model(**toks).last_hidden_state
                mask = toks["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                if normalize_embeddings:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            out.append(pooled.cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 384), dtype=np.float32)


def metrics_for_labels(
    labels: np.ndarray,
    emb_hi: np.ndarray,
    emb_lo: np.ndarray,
) -> dict[str, Any]:
    from sklearn.metrics import silhouette_score

    labels = np.asarray(labels)
    n = len(labels)
    n_out = int((labels == -1).sum())
    outlier_ratio = n_out / n if n else 1.0
    clustered = labels != -1
    uniq = sorted(set(labels[clustered].tolist())) if clustered.any() else []
    n_topics = len(uniq)

    sizes = np.array([(labels == t).sum() for t in uniq], dtype=float) if uniq else np.array([])
    if len(sizes):
        size_cv = float(sizes.std() / sizes.mean()) if sizes.mean() > 0 else None
        min_size = int(sizes.min())
        max_size = int(sizes.max())
        mega_ratio = float(sizes.max() / sizes.sum())
    else:
        size_cv, min_size, max_size, mega_ratio = None, 0, 0, 1.0

    sil_hi = None
    if clustered.sum() >= 20 and n_topics >= 2:
        idx = np.where(clustered)[0]
        if len(idx) > 4000:
            rng = np.random.default_rng(42)
            idx = rng.choice(idx, size=4000, replace=False)
        try:
            sil_hi = float(
                silhouette_score(
                    emb_hi[idx],
                    labels[idx],
                    metric="cosine",
                    sample_size=min(len(idx), 2500),
                )
            )
        except Exception:
            sil_hi = None

    sil_lo = None
    if clustered.sum() >= 20 and n_topics >= 2:
        idx = np.where(clustered)[0]
        if len(idx) > 4000:
            rng = np.random.default_rng(42)
            idx = rng.choice(idx, size=4000, replace=False)
        try:
            sil_lo = float(
                silhouette_score(
                    emb_lo[idx],
                    labels[idx],
                    metric="euclidean",
                    sample_size=min(len(idx), 2500),
                )
            )
        except Exception:
            sil_lo = None

    dbcv = None
    if clustered.sum() >= 20 and n_topics >= 2:
        try:
            from hdbscan.validity import validity_index

            dbcv = float(validity_index(emb_lo.astype(np.float64), labels, metric="euclidean"))
        except Exception as exc:
            dbcv = None
            dbcv_error = str(exc)
        else:
            dbcv_error = None
    else:
        dbcv_error = "too_few_clusters_or_points"

    sil = sil_hi if sil_hi is not None else (sil_lo if sil_lo is not None else 0.0)
    db = dbcv if dbcv is not None else 0.0
    cv_pen = min(size_cv if size_cv is not None else 3.0, 3.0)
    mega_pen = max(0.0, mega_ratio - 0.35)
    if n_topics < 5:
        extreme_pen = (5 - n_topics) * 0.15
    elif n_topics > 150:
        extreme_pen = (n_topics - 150) / 150 * 0.3
    else:
        extreme_pen = 0.0

    score = (
        2.0 * sil
        + 1.5 * (1.0 - outlier_ratio)
        + 1.0 * db
        - 0.5 * cv_pen
        - 1.0 * mega_pen
        - extreme_pen
    )

    return {
        "n_documents": n,
        "n_topics": n_topics,
        "n_outliers": n_out,
        "outlier_ratio": round(outlier_ratio, 4),
        "silhouette_sbert_cosine": round(sil_hi, 4) if sil_hi is not None else None,
        "silhouette_umap_euclidean": round(sil_lo, 4) if sil_lo is not None else None,
        "dbcv_umap": round(dbcv, 4) if dbcv is not None else None,
        "dbcv_error": dbcv_error,
        "min_topic_size": min_size,
        "max_topic_size": max_size,
        "topic_size_cv": round(size_cv, 4) if size_cv is not None else None,
        "mega_topic_ratio": round(mega_ratio, 4),
        "selection_score": round(float(score), 4),
        "score_formula": (
            "2*sil_sbert + 1.5*(1-outlier) + 1*DBCV "
            "- 0.5*min(size_cv,3) - mega(>35%) - extreme_n_topics; "
            "NO target topic count"
        ),
    }


def load_city_mask_phrases() -> list[str]:
    return city_phrases_for_mask()


def mask_cities_protect_unit(text: str, unit: str, city_phrases: list[str]) -> str:
    """Replace city names with [CITY]; keep the unit phrase itself intact."""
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
