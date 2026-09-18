# -*- coding: utf-8 -*-
"""Translate non-English pages in a merged city corpus to English.

Reads per-city jsonl (e.g. data/corpus_en_plus_local_v1/pages),
writes a new directory. English pages are copied as-is.
Resumable via cache.jsonl keyed by city_id + url.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

sys.path.insert(0, str(SRC_DIR / "pipeline"))
from llm_settings import load_cfg, resolve_openai_settings  # noqa: E402

SYSTEM = """You translate city-related web page text into English.

Rules:
1. Output ONLY the English translation. No preface, no markdown fences.
2. Keep the TITLE: / TEXT: markers if they appear in the input.
3. Preserve named places, organizations, and numbers.
4. If a span is already English, copy it unchanged.
5. Do not summarize or omit paragraphs.
"""


def page_key(city_id: str, url: str, language: str) -> str:
    raw = f"{city_id}\t{url}\t{language}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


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
        add = len(para) + 1
        if buf and n + add > max_chars:
            parts.append("\n".join(buf))
            buf = [para]
            n = len(para)
        else:
            buf.append(para)
            n += add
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


def translate_text(text: str, language: str, model: str, base_url: str, api_key: str, sleep_s: float) -> str:
    chunks = chunk_text(text)
    out: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        user = (
            f"Source language hint: {language or 'unknown'}. "
            f"Chunk {i}/{len(chunks)}.\n\n{chunk}"
        )
        last_err = None
        for attempt in range(4):
            try:
                out.append(
                    chat_text(
                        [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": user},
                        ],
                        model,
                        base_url,
                        api_key,
                    )
                )
                last_err = None
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(2 * (attempt + 1))
        if last_err is not None:
            raise last_err
        if sleep_s:
            time.sleep(sleep_s)
    return "\n".join(out)


def load_cache(path: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    if not path.exists():
        return cache
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cache[row["key"]] = row["text_en"]
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", type=Path, default=ROOT / "data" / "corpus_en_plus_local_v1" / "pages")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "corpus_en_plus_local_v1_translated")
    ap.add_argument("--config", type=Path, default=CONFIGS_DIR / "downstream.yaml")
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0, help="Max pages to newly translate (0=all).")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_cfg(args.config)
    api_key, base_url, model = resolve_openai_settings(cfg.get("merge") or {})
    if not api_key and not args.dry_run:
        raise SystemExit(
            "Missing OPENAI_API_KEY. Copy .env.example to .env in the repository "
            "root and set your own key (or export OPENAI_API_KEY)."
        )

    pages_out = args.out_dir / "pages"
    pages_out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "translation_cache.jsonl"
    cache = load_cache(cache_path)

    stats = Counter()
    newly = 0
    files = sorted(args.src_dir.glob("*.jsonl"))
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
                    need = lang != "en" and latin_ratio(text) < 0.85
                    rec = dict(o)
                    rec["text_original"] = text
                    rec["translated"] = False
                    if not need:
                        rec["text"] = text
                        stats["copied_english_or_latin"] += 1
                        rows_out.append(rec)
                        continue
                    key = page_key(str(o.get("city_id") or src.stem), str(o.get("url") or ""), lang)
                    if key in cache:
                        rec["text"] = cache[key]
                        rec["translated"] = True
                        rec["language_original"] = lang
                        rec["language"] = "en"
                        stats["from_cache"] += 1
                        rows_out.append(rec)
                        continue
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
                        f"translate {o.get('city_id')} {lang} chars={len(text)}",
                        flush=True,
                    )
                    en = translate_text(text, lang, model, base_url, api_key, args.sleep)
                    cache[key] = en
                    if cache_f:
                        cache_f.write(
                            json.dumps({"key": key, "city_id": o.get("city_id"), "language": lang, "text_en": en}, ensure_ascii=False)
                            + "\n"
                        )
                        cache_f.flush()
                    rec["text"] = en
                    rec["translated"] = True
                    rec["language_original"] = lang
                    rec["language"] = "en"
                    newly += 1
                    stats["translated_new"] += 1
                    rows_out.append(rec)
            if not args.dry_run:
                outp = pages_out / src.name
                with outp.open("w", encoding="utf-8") as wf:
                    for rec in rows_out:
                        wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if cache_f:
            cache_f.close()

    report = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "src_dir": str(args.src_dir),
        "out_dir": str(args.out_dir),
        "model": model,
        "stats": dict(stats),
        "n_cache": len(cache),
    }
    (args.out_dir / "translate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
