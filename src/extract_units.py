"""
Document → Candidate Impression Units

Usage (from OnlineCityWorld root):
  .\\.venv\\Scripts\\python.exe impression_units\\src\\extract_units.py
  .\\.venv\\Scripts\\python.exe impression_units\\src\\extract_units.py --max-pages-per-city 5 --run-id pilot
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from paths import CITIES_CSV, CONFIGS_DIR, PIPE_DIR as PIPE, REPO_ROOT as ROOT

import yaml

DEFAULT_ZIP = ROOT / "1last_data.zip"
DEFAULT_CITY_CSV = CITIES_CSV
DEFAULT_RULES = CONFIGS_DIR / "rules.yaml"
OUTPUT_ROOT = PIPE / "output"

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
BAD_ENDINGS = {
    "and",
    "or",
    "of",
    "for",
    "to",
    "in",
    "on",
    "at",
    "by",
    "with",
    "from",
    "its",
    "the",
    "a",
    "an",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "that",
    "this",
    "these",
    "those",
    "which",
    "who",
    "whom",
    "than",
    "then",
    "also",
    "such",
    "into",
    "over",
    "under",
    "about",
    "after",
    "before",
    "between",
    "through",
    "their",
    "they",
    "them",
    "more",
    "most",
    "very",
    "when",
    "where",
    "limited",
    "among",
}
# City-name parts that are also ordinary English place nouns / articles.
# Blocking them globally (Mexico City, Cape Town, New York, …) drops "old town"
# and "city wall" everywhere.
GENERIC_CITY_PARTS = {
    "city",
    "town",
    "new",
    "san",
    "los",
    "las",
    "la",
    "el",
    "de",
    "del",
    "da",
    "do",
    "st",
    "saint",
    "santa",
    "cape",
    "fort",
    "mount",
    "port",
}

# Fold last-token variants so clustering does not split the same object.
LAST_TOKEN_FOLD = {
    "transportation": "transport",
    "centres": "center",
    "centre": "center",
    "centers": "center",
    "galleries": "gallery",
    "museums": "museum",
    "spaces": "space",
    "views": "view",
    "buildings": "building",
    "parks": "park",
    "markets": "market",
    "streets": "street",
    "districts": "district",
    "landmarks": "landmark",
    "palaces": "palace",
    "services": "service",
    "areas": "area",
    "stations": "station",
    "towns": "town",
    "walls": "wall",
    "hubs": "hub",
}


def load_rules(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_city_names(csv_path: Path) -> set[str]:
    names: set[str] = set()
    if not csv_path.exists():
        return names
    import csv as _csv

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        for row in _csv.DictReader(f):
            city = (row.get("City") or row.get("city_name") or "").strip()
            if not city:
                continue
            parts = re.split(r"[\s_\-]+", city.lower())
            names.update(p for p in parts if len(p) >= 2)
            names.add(city.lower().replace(" ", ""))
            names.add("_".join(parts))
    # common demonyms / aliases seen in crawl
    names.update(
        {
            "parisian",
            "london",
            "nyc",
            "la",
            "singaporean",
            "tokyo",
            "dubai",
            "emirati",
            "uae",
            "hong",
            "kong",
            "newyork",
            "losangeles",
        }
    )
    names -= GENERIC_CITY_PARTS
    return names


def iter_pages(zip_path: Path, max_pages_per_city: int | None = None):
    per_city: Counter[str] = Counter()
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".jsonl"))
        for name in names:
            with zf.open(name) as fh:
                for line_no, raw in enumerate(fh, 1):
                    line = raw.decode("utf-8").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    city_id = str(obj.get("city_id") or "")
                    if max_pages_per_city is not None and per_city[city_id] >= max_pages_per_city:
                        continue
                    per_city[city_id] += 1
                    obj["_source_file"] = Path(name).name
                    obj["_line_no"] = line_no
                    yield obj


def iter_pages_dir(pages_dir: Path, max_pages_per_city: int | None = None):
    """Yield pages from a directory of per-city .jsonl files (merged corpora)."""
    per_city: Counter[str] = Counter()
    files = sorted(pages_dir.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl under {pages_dir}")
    for path in files:
        with path.open(encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                city_id = str(obj.get("city_id") or path.stem)
                if max_pages_per_city is not None and per_city[city_id] >= max_pages_per_city:
                    continue
                per_city[city_id] += 1
                obj.setdefault("city_id", city_id)
                obj["_source_file"] = path.name
                obj["_line_no"] = line_no
                yield obj


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def page_id_of(city_id: str, rank: int, url: str) -> str:
    h = hashlib.md5((url or "").encode("utf-8")).hexdigest()[:8]
    return f"{city_id}__rank{int(rank):03d}__{h}"


def is_noise_sentence(sent: str, noise_phrases: set[str]) -> bool:
    s = sent.lower()
    return any(p in s for p in noise_phrases)


def extract_units_from_text(
    text: str,
    adj_set: set[str],
    noun_set: set[str],
    city_tokens: set[str],
    blocked: set[str],
    shell_adj: set[str],
    noise_phrases: set[str],
    min_tokens: int,
    max_tokens: int,
) -> list[tuple[str, str]]:
    """Return list of (unit_text, source_sentence)."""
    if not min_tokens <= 2 <= max_tokens:
        raise ValueError("The extraction token range must include bigrams (2 tokens).")
    invalid_tails = BAD_ENDINGS | city_tokens | blocked | shell_adj
    found: list[tuple[str, str]] = []
    seen_in_page: set[str] = set()

    for sent in SENT_SPLIT_RE.split(text):
        sent = normalize_space(sent)
        if len(sent) < 8 or is_noise_sentence(sent, noise_phrases):
            continue
        tokens = [t.lower() for t in TOKEN_RE.findall(sent)]
        if not tokens:
            continue
        n = len(tokens)
        i = 0
        while i + 1 < n:
            modifier, head = tokens[i], tokens[i + 1]
            adj_noun = (
                modifier in adj_set and modifier not in shell_adj
                and head not in adj_set
                and (head in noun_set or (head.isalpha() and len(head) >= 3))
            )
            noun_noun = modifier in noun_set and head in noun_set
            if (
                modifier in city_tokens or modifier in blocked or head in invalid_tails
                or not (adj_noun or noun_noun)
            ):
                i += 1
                continue
            unit = fold_unit_text(f"{modifier} {head}")
            if unit not in seen_in_page and not city_tokens.intersection(unit.split()):
                seen_in_page.add(unit)
                found.append((unit, sent[:240]))
            i += 2
    return found


def fold_unit_text(unit: str) -> str:
    parts = (unit or "").split()
    if not parts:
        return unit
    last = LAST_TOKEN_FOLD.get(parts[-1], parts[-1])
    if last != parts[-1]:
        parts[-1] = last
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser(description="Extract Candidate Impression Units")
    ap.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    ap.add_argument(
        "--pages-dir",
        type=Path,
        default=None,
        help="Optional directory of per-city .jsonl (e.g. data/corpus_en_plus_local_v1/pages). "
        "If set, used instead of --zip.",
    )
    ap.add_argument("--cities", type=Path, default=DEFAULT_CITY_CSV)
    ap.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    ap.add_argument("--max-pages-per-city", type=int, default=None)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument(
        "--no-update-latest",
        action="store_true",
        help="Do not overwrite impression_units/output/latest (safer for parallel runs).",
    )
    args = ap.parse_args()

    rules = load_rules(args.rules)
    city_tokens = load_city_names(args.cities)
    adj_set = {w.lower() for w in rules.get("impression_adjectives", [])}
    noun_set = {w.lower() for w in rules.get("content_nouns", [])}
    shell_adj = {w.lower() for w in rules.get("shell_adjectives", [])}
    noise_phrases = {w.lower() for w in rules.get("noise_phrases", [])}
    blocked = {w.lower() for w in rules.get("blocked_tokens", [])}
    blocked_units = {w.lower() for w in rules.get("blocked_units", [])}
    min_chars = int(rules.get("min_chars_page", 300))
    min_tokens = int(rules.get("min_tokens", 2))
    max_tokens = int(rules.get("max_tokens", 4))

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_ROOT / "runs" / run_id
    latest_dir = OUTPUT_ROOT / "latest"
    by_city_dir = run_dir / "by_city"
    by_city_dir.mkdir(parents=True, exist_ok=True)
    latest_dir.mkdir(parents=True, exist_ok=True)

    units_path = run_dir / "units.jsonl"
    csv_path = run_dir / "units.csv"
    report_path = run_dir / "report.json"

    stats = Counter()
    city_unit_counts: Counter[str] = Counter()
    unit_freq: Counter[str] = Counter()
    city_files = {}

    page_iter = (
        iter_pages_dir(args.pages_dir, args.max_pages_per_city)
        if args.pages_dir is not None
        else iter_pages(args.zip, args.max_pages_per_city)
    )

    with units_path.open("w", encoding="utf-8") as out_f:
        for page in page_iter:
            stats["pages_seen"] += 1
            text = (page.get("text") or "").strip()
            if len(text) < min_chars:
                stats["pages_skipped_short"] += 1
                continue

            city_id = str(page.get("city_id") or "")
            city_name = str(page.get("city_name") or city_id)
            rank = int(page.get("rank") or 0)
            url = str(page.get("url") or "")
            pid = page_id_of(city_id, rank, url)
            corpus_source = str(page.get("corpus_source") or "")
            page_lang = str(page.get("language") or "")

            pairs = extract_units_from_text(
                text,
                adj_set=adj_set,
                noun_set=noun_set,
                city_tokens=city_tokens,
                blocked=blocked,
                shell_adj=shell_adj,
                noise_phrases=noise_phrases,
                min_tokens=min_tokens,
                max_tokens=max_tokens,
            )
            pairs = [(u, s) for u, s in pairs if u.lower() not in blocked_units]
            if not pairs:
                stats["pages_no_units"] += 1
                if corpus_source:
                    stats[f"pages_no_units__{corpus_source}"] += 1
                continue

            stats["pages_with_units"] += 1
            if corpus_source:
                stats[f"pages_with_units__{corpus_source}"] += 1
            if city_id not in city_files:
                city_files[city_id] = (by_city_dir / f"{city_id}.jsonl").open(
                    "w", encoding="utf-8"
                )

            for idx, (unit, sent) in enumerate(pairs):
                stats["units_total"] += 1
                city_unit_counts[city_id] += 1
                unit_freq[unit] += 1
                if corpus_source:
                    stats[f"units__{corpus_source}"] += 1
                rec = {
                    "unit_id": f"{pid}__u{idx:03d}",
                    "unit_text": unit,
                    "page_id": pid,
                    "city_id": city_id,
                    "city_name": city_name,
                    "rank": rank,
                    "url": url,
                    "source_sentence": sent,
                    "source_file": page.get("_source_file"),
                    "corpus_source": corpus_source,
                    "page_language": page_lang,
                }
                line = json.dumps(rec, ensure_ascii=False)
                out_f.write(line + "\n")
                city_files[city_id].write(line + "\n")

    for fh in city_files.values():
        fh.close()

    # CSV
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "unit_id",
                "unit_text",
                "city_id",
                "city_name",
                "rank",
                "page_id",
                "url",
                "source_sentence",
            ],
        )
        w.writeheader()
        with units_path.open(encoding="utf-8") as rf:
            for line in rf:
                obj = json.loads(line)
                w.writerow({k: obj.get(k, "") for k in w.fieldnames})

    report = {
        "run_id": run_id,
        "zip": str(args.zip) if args.pages_dir is None else None,
        "pages_dir": str(args.pages_dir) if args.pages_dir is not None else None,
        "max_pages_per_city": args.max_pages_per_city,
        "stats": dict(stats),
        "n_cities_with_units": len(city_unit_counts),
        "units_per_city_min": min(city_unit_counts.values()) if city_unit_counts else 0,
        "units_per_city_max": max(city_unit_counts.values()) if city_unit_counts else 0,
        "top_units": unit_freq.most_common(30),
        "outputs": {
            "units_jsonl": str(units_path),
            "units_csv": str(csv_path),
            "by_city_dir": str(by_city_dir),
            "report": str(report_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # mirror to latest/ (optional; keep locked English-only latest by default for new corpora)
    if not args.no_update_latest:
        latest_by_city = latest_dir / "by_city"
        if latest_by_city.exists():
            import shutil

            shutil.rmtree(latest_by_city)
        import shutil

        for name in ["units.jsonl", "units.csv", "report.json"]:
            shutil.copy2(run_dir / name, latest_dir / name)
        shutil.copytree(by_city_dir, latest_by_city)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
