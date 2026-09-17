"""E1: preprocess Google city webpages into BERTopic documents."""

from __future__ import annotations

import csv
import json
import re
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator


WORD_RE = re.compile(r"\S+")


@dataclass
class Document:
    doc_id: str
    page_id: str
    city_id: str
    city_name: str
    rank: int
    url: str
    language: str
    text: str
    n_words: int
    chunk_index: int
    n_chunks: int


def norm_city(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def load_city_list(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def iter_jsonl_records(zip_path: Path) -> Iterator[tuple[str, dict]]:
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".jsonl"):
                continue
            with zf.open(name) as fh:
                for line_no, raw in enumerate(fh, start=1):
                    line = raw.decode("utf-8").strip()
                    if not line:
                        continue
                    yield f"{name}#{line_no}", json.loads(line)


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text or ""))


def chunk_words(words: list[str], size: int = 650, overlap: int = 50) -> list[list[str]]:
    """Chunk by words; default mid of 500–800 as in the scheme."""
    if len(words) <= size:
        return [words]
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start : start + size]
        if not piece:
            break
        chunks.append(piece)
        if start + size >= len(words):
            break
    return chunks


def preprocess_record(rec: dict, page_key: str, min_chars: int = 300) -> list[Document]:
    text = (rec.get("text") or "").strip()
    if len(text) < min_chars:
        return []

    city_id = str(rec.get("city_id") or "")
    city_name = str(rec.get("city_name") or city_id)
    rank = int(rec.get("rank"))
    url = str(rec.get("url") or "")
    language = str(rec.get("language") or "")
    page_id = f"{norm_city(city_id)}__rank{rank:03d}"

    words = WORD_RE.findall(text)
    n_words = len(words)

    if n_words <= 5000:
        parts = [words]
    else:
        parts = chunk_words(words, size=650, overlap=50)

    docs = []
    n_chunks = len(parts)
    for i, part in enumerate(parts):
        docs.append(
            Document(
                doc_id=f"{page_id}__c{i:02d}",
                page_id=page_id,
                city_id=city_id,
                city_name=city_name,
                rank=rank,
                url=url,
                language=language,
                text=" ".join(part),
                n_words=len(part),
                chunk_index=i,
                n_chunks=n_chunks,
            )
        )
    return docs


def run_preprocess(
    zip_path: Path,
    city_csv: Path,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cities = load_city_list(city_csv)
    city_norms = {norm_city(r["City"]) for r in cities}

    docs_path = out_dir / "documents.jsonl"
    pages_path = out_dir / "pages_index.jsonl"
    report_path = out_dir / "preprocess_report.json"

    stats = Counter()
    city_doc_counts: Counter[str] = Counter()
    city_page_counts: Counter[str] = Counter()
    kept_cities = set()

    with docs_path.open("w", encoding="utf-8") as docs_f, pages_path.open(
        "w", encoding="utf-8"
    ) as pages_f:
        seen_pages = set()
        for page_key, rec in iter_jsonl_records(zip_path):
            stats["pages_raw"] += 1
            cid_norm = norm_city(str(rec.get("city_id") or rec.get("city_name") or ""))
            if cid_norm not in city_norms:
                stats["pages_outside_city_list"] += 1
                continue

            text = (rec.get("text") or "").strip()
            if len(text) < 300:
                stats["pages_dropped_short"] += 1
                continue

            docs = preprocess_record(rec, page_key)
            if not docs:
                stats["pages_dropped_empty"] += 1
                continue

            stats["pages_kept"] += 1
            if docs[0].n_chunks > 1:
                stats["pages_chunked"] += 1
            else:
                stats["pages_single_doc"] += 1

            city_page_counts[docs[0].city_id] += 1
            kept_cities.add(docs[0].city_id)

            page_meta = {
                "page_id": docs[0].page_id,
                "city_id": docs[0].city_id,
                "city_name": docs[0].city_name,
                "rank": docs[0].rank,
                "url": docs[0].url,
                "language": docs[0].language,
                "n_words_page": word_count(text),
                "n_chunks": docs[0].n_chunks,
                "source_key": page_key,
            }
            if docs[0].page_id not in seen_pages:
                pages_f.write(json.dumps(page_meta, ensure_ascii=False) + "\n")
                seen_pages.add(docs[0].page_id)

            for d in docs:
                docs_f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
                stats["documents"] += 1
                city_doc_counts[d.city_id] += 1

    missing_cities = sorted(city_norms - {norm_city(c) for c in kept_cities})
    report = {
        "n_cities_list": len(cities),
        "n_cities_with_pages": len(kept_cities),
        "missing_cities": missing_cities,
        "stats": dict(stats),
        "city_page_counts": dict(city_page_counts),
        "city_doc_counts": dict(city_doc_counts),
        "outputs": {
            "documents": str(docs_path),
            "pages_index": str(pages_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    report = run_preprocess(
        zip_path=root / "1last_data.zip",
        city_csv=root / "city_intersection_top150_plus_africa_sa.csv",
        out_dir=root / "data" / "processed" / "E1",
    )
    print(json.dumps(report["stats"], ensure_ascii=False, indent=2))
    print("cities", report["n_cities_with_pages"], "/", report["n_cities_list"])
    print("documents", report["stats"].get("documents"))
    print("chunked_pages", report["stats"].get("pages_chunked"))
