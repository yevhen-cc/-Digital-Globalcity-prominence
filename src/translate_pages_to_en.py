# -*- coding: utf-8 -*-
"""Translate non-English pages in a merged city corpus to English.

Reads per-city jsonl (e.g. data/corpus_en_plus_local_v1/pages),
writes a new directory. English pages are copied as-is.
Successful translations are cached per source text and model settings.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from paths import CONFIGS_DIR, REPO_ROOT as ROOT
from pipeline.llm_settings import load_cfg, resolve_openai_settings

SYSTEM = """You translate city-related web page text into English.

Rules:
1. Output ONLY the English translation. No preface, no markdown fences.
2. Keep the TITLE: / TEXT: markers if they appear in the input.
3. Preserve named places, organizations, and numbers.
4. If a span is already English, copy it unchanged.
5. Do not summarize or omit paragraphs.
6. The crawl language tag is often wrong. Hindi, Thai, Bengali, Arabic, Chinese,
   Spanish, Portuguese, French, German, Italian, or mixed pages may be labeled
   "en". Detect the real language and translate every non-English sentence.
   Do not leave source-language paragraphs.
"""

RETRY_SYSTEM = """The previous output was still not English enough.

Translate the source again into fluent English. Do not keep Hindi, Thai,
Bengali, Arabic, Chinese, or other non-English body text. Output ONLY the
English translation. Keep TITLE: / TEXT: markers. Do not summarize.
"""

MIN_LATIN_DEFAULT = 0.85
TOKEN_RE = re.compile(r"[A-Za-zÀ-ÿ]+")
EN_FUNC = {
    "the", "and", "of", "to", "in", "is", "for", "that", "with", "on", "as",
    "are", "this", "was", "be", "from", "by", "or", "an", "it",
}
# Distinctive function words; avoid tokens that are also common in English.
ES_FUNC = {
    "una", "los", "las", "también", "ciudad", "está", "están", "porque",
    "más", "pero", "sobre", "entre", "cuando", "tiene", "hay",
}
PT_FUNC = {
    "não", "uma", "são", "também", "cidade", "está", "estão", "pela",
    "pelo", "você", "após", "isso", "mais", "sobre",
}
FR_FUNC = {
    "les", "des", "une", "dans", "pour", "avec", "cette", "aussi",
    "vous", "nous", "sont", "pas",
}
DE_FUNC = {"und", "nicht", "von", "den", "ist", "auf", "das", "der", "die", "mit"}
IT_FUNC = {"una", "non", "della", "sono", "città", "anche", "delle", "nel", "più"}
NON_EN_FUNC = ES_FUNC | PT_FUNC | FR_FUNC | DE_FUNC | IT_FUNC


def page_key(city_id: str, url: str, language: str, text: str, model: str, base_url: str) -> str:
    raw = json.dumps([city_id, url, language, text, model, base_url, SYSTEM, RETRY_SYSTEM])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def latin_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    latin = sum(1 for c in letters if ("A" <= c <= "Z") or ("a" <= c <= "z"))
    return latin / len(letters)


def chunk_text(text: str, max_chars: int = 3500) -> list[str]:
    text = text or ""
    if len(text) <= max_chars:
        return [text] if text else [""]
    parts: list[str] = []
    buf: list[str] = []
    n = 0
    for para in text.split("\n"):
        if len(para) > max_chars:
            if buf:
                parts.append("\n".join(buf))
                buf, n = [], 0
            while len(para) > max_chars:
                cut = para.rfind(" ", 0, max_chars + 1)
                cut = cut if cut > 0 else max_chars
                parts.append(para[:cut])
                para = para[cut:]
        add = len(para) + 1
        if buf and n + add > max_chars:
            parts.append("\n".join(buf))
            buf = [para]
            n = len(para)
        else:
            buf.append(para)
            n += add if len(buf) > 1 else len(para)
    if buf:
        parts.append("\n".join(buf))
    return parts


def chat_text(messages: list[dict], model: str, base_url: str, api_key: str, timeout: int = 180) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def language_hint(lang: str, text: str) -> str:
    ratio = latin_ratio(text)
    tag = lang or "unknown"
    if ratio < MIN_LATIN_DEFAULT or looks_non_english_latin(text):
        return (
            f"{tag} (unreliable tag; page latin_ratio={ratio:.2f}; "
            "treat as non-English and translate fully)"
        )
    return tag


def is_english_enough(text: str, min_latin: float) -> bool:
    t = (text or "").strip()
    if len(t) < 40:
        return latin_ratio(t) >= min_latin or not any(ch.isalpha() for ch in t)
    return latin_ratio(t) >= min_latin


def looks_non_english_latin(text: str) -> bool:
    """True when the page is Latin-script but not English (es/pt/fr/de/it, mojibake)."""
    t = text or ""
    if latin_ratio(t) < 0.70:
        return False
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return False
    accent = sum(1 for c in letters if ord(c) > 127)
    if accent / len(letters) >= 0.025:
        return True
    if "Ã" in t or "Â" in t:
        return True
    toks = [w.lower() for w in TOKEN_RE.findall(t)]
    if len(toks) < 40:
        return False
    en = sum(1 for w in toks if w in EN_FUNC)
    other = sum(1 for w in toks if w in NON_EN_FUNC)
    return other >= 12 and other > en * 0.8


def needs_translation(text: str, lang: str, min_latin: float) -> bool:
    del lang  # crawl tags are unreliable; detect from text
    if not is_english_enough(text, min_latin):
        return True
    return looks_non_english_latin(text)


def translation_passed(src: str, en: str, min_latin: float) -> bool:
    if not any(ch.isalpha() for ch in en) or not is_english_enough(en, min_latin):
        return False
    if any(marker in src.upper() and marker not in en.upper() for marker in ("TITLE:", "TEXT:")):
        return False
    if looks_non_english_latin(src):
        return not looks_non_english_latin(en)
    return True


def translate_text(
    text: str,
    language: str,
    model: str,
    base_url: str,
    api_key: str,
    sleep_s: float,
    *,
    system: str = SYSTEM,
) -> str:
    chunks = chunk_text(text)
    out: list[str] = []
    hint = language_hint(language, text)
    for i, chunk in enumerate(chunks, 1):
        user = (
            f"Source language hint: {hint}. "
            f"Chunk {i}/{len(chunks)}.\n\n{chunk}"
        )
        for attempt in range(12):
            try:
                out.append(
                    chat_text(
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        model,
                        base_url,
                        api_key,
                    )
                )
                break
            except (OSError, http.client.IncompleteRead, json.JSONDecodeError) as exc:
                if isinstance(exc, urllib.error.HTTPError) and exc.code not in {408, 429} and exc.code < 500:
                    raise
                if attempt == 11:
                    raise
                print(f"retry {attempt + 1}/12 {type(exc).__name__}: {exc}", flush=True)
                time.sleep(3 * (attempt + 1))
        if sleep_s:
            time.sleep(sleep_s)
    return "\n".join(out)


def translate_until_ok(
    text: str,
    language: str,
    model: str,
    base_url: str,
    api_key: str,
    sleep_s: float,
    min_latin: float,
) -> tuple[str, bool, int]:
    """Return (english, passed_gate, n_attempts)."""
    en = translate_text(text, language, model, base_url, api_key, sleep_s, system=SYSTEM)
    attempts = 1
    if translation_passed(text, en, min_latin):
        return en, True, attempts
    en = translate_text(text, language, model, base_url, api_key, sleep_s, system=RETRY_SYSTEM)
    attempts = 2
    return en, translation_passed(text, en, min_latin), attempts


def load_cache(path: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    if not path.exists():
        return cache
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                # An interrupted append may leave one partial final record.
                if not line.endswith("\n"):
                    continue
                raise ValueError(f"Invalid translation cache: {path}") from exc
            cache[row["key"]] = row["text_en"]
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, default=ROOT / "data" / "corpus_en_plus_local_v1" / "pages")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "corpus_en_plus_local_v1_translated")
    ap.add_argument("--config", type=Path, default=CONFIGS_DIR / "downstream.yaml")
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0, help="Max pages to newly translate (0=all).")
    ap.add_argument("--min-latin", type=float, default=MIN_LATIN_DEFAULT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not 0 < args.min_latin <= 1 or args.limit < 0 or args.sleep < 0:
        ap.error("require 0 < --min-latin <= 1, nonnegative --limit and --sleep")
    files = sorted(args.src_dir.glob("*.jsonl"))
    if not files:
        ap.error(f"No .jsonl files under {args.src_dir}")

    cfg = load_cfg(args.config)
    api_key, base_url, model = resolve_openai_settings(cfg.get("merge") or {})
    if not api_key and not args.dry_run:
        raise SystemExit(
            "Missing OPENAI_API_KEY. Copy .env.example to .env in the repository "
            "root and set your own key (or export OPENAI_API_KEY)."
        )

    pages_out = args.out_dir / "pages"
    if pages_out.resolve() == args.src_dir.resolve():
        ap.error("Input pages and translated output must use different directories")
    unexpected = {p.name for p in pages_out.glob("*.jsonl")} - {p.name for p in files}
    if unexpected:
        ap.error(f"Output contains files not in the source: {sorted(unexpected)}; choose a fresh --out-dir")
    cache_path = args.out_dir / "translation_cache.jsonl"
    cache = load_cache(cache_path)
    report_path = args.out_dir / "translate_report.json"
    if not args.dry_run:
        pages_out.mkdir(parents=True, exist_ok=True)
        report_path.unlink(missing_ok=True)
        # Remove a partial append before writing the next cache record.
        if cache_path.is_file():
            with cache_path.open("r+b") as f:
                f.seek(0, 2)
                end = f.tell()
                while end:
                    start = max(0, end - 8192)
                    f.seek(start)
                    chunk = f.read(end - start)
                    cut = chunk.rfind(b"\n")
                    if cut >= 0:
                        f.truncate(start + cut + 1)
                        break
                    end = start
                else:
                    f.truncate(0)

    stats = Counter()
    newly = 0
    cache_f = None if args.dry_run else cache_path.open("a", encoding="utf-8")

    try:
        for src in files:
            rows_out = []
            with src.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    o = json.loads(line)
                    stats["pages"] += 1
                    lang = str(o.get("language") or "unknown")
                    text = o.get("text") or ""
                    # Do not trust language==en: many Indic/Thai crawls are tagged en
                    # but still non-Latin. Extract is ASCII-only, so low-latin pages
                    # must be translated regardless of the language tag.
                    need = needs_translation(text, lang, args.min_latin)
                    rec = dict(o)
                    if not str(rec.get("corpus_source") or "").strip():
                        rec["corpus_source"] = (
                            "en_crawl" if lang == "en" else "local_language_crawl"
                        )
                    rec["text_original"] = text
                    rec["translated"] = False
                    if not need:
                        rec["text"] = text
                        rec["latin_ratio"] = round(latin_ratio(text), 4)
                        stats["copied_english_or_latin"] += 1
                        rows_out.append(rec)
                        continue
                    key = page_key(
                        str(o.get("city_id") or src.stem), str(o.get("url") or ""),
                        lang, text, model, base_url,
                    )
                    cached = cache.get(key)
                    if cached and translation_passed(text, cached, args.min_latin):
                        rec["text"] = cached
                        rec["translated"] = True
                        rec["language_original"] = lang
                        rec["language"] = "en"
                        rec["latin_ratio"] = round(latin_ratio(cached), 4)
                        stats["from_cache"] += 1
                        rows_out.append(rec)
                        continue
                    if cached:
                        stats["cache_rejected_low_latin"] += 1
                    if args.limit and newly >= args.limit:
                        rec["text"] = text
                        rec["translation_pending"] = True
                        stats["pending_limit"] += 1
                        rows_out.append(rec)
                        continue
                    if args.dry_run:
                        stats["would_translate"] += 1
                        rec["translation_pending"] = True
                        rows_out.append(rec)
                        continue
                    print(
                        f"translate {o.get('city_id')} {lang} chars={len(text)} "
                        f"src_latin={latin_ratio(text):.2f}",
                        flush=True,
                    )
                    en, ok, n_try = translate_until_ok(
                        text, lang, model, base_url, api_key, args.sleep, args.min_latin
                    )
                    if ok:
                        cache[key] = en
                        cache_f.write(
                            json.dumps(
                                {
                                    "key": key,
                                    "city_id": o.get("city_id"),
                                    "language": lang,
                                    "text_en": en,
                                    "latin_ratio": round(latin_ratio(en), 4),
                                    "passed_gate": ok,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        cache_f.flush()
                    rec["text"] = en if ok else text
                    rec["translated"] = ok
                    rec["language_original"] = lang
                    rec["language"] = "en" if ok else lang
                    rec["latin_ratio"] = round(latin_ratio(rec["text"]), 4)
                    rec["translation_ok"] = ok
                    newly += 1
                    stats["translated_new"] += 1
                    if n_try > 1:
                        stats["retried"] += 1
                    if not ok:
                        rec["translation_failed"] = True
                        stats["translation_failed"] += 1
                    rows_out.append(rec)
            if not args.dry_run:
                outp = pages_out / src.name
                tmp = outp.with_suffix(".jsonl.tmp")
                with tmp.open("w", encoding="utf-8") as wf:
                    for rec in rows_out:
                        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                tmp.replace(outp)
    finally:
        if cache_f:
            cache_f.close()

    report = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "src_dir": str(args.src_dir),
        "out_dir": str(args.out_dir),
        "model": model,
        "min_latin": args.min_latin,
        "stats": dict(stats),
        "n_cache": len(cache),
    }
    if not args.dry_run:
        tmp = report_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(report_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
