"""
Fetch webpage body for search result URLs (step 2 after agent_search.py).

Reads search JSON/CSV, downloads each URL, saves raw_html + clean_text per requestment.txt.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).parent
DEFAULT_INPUT_DIR = ROOT / "output" / "agent_search_results"
DEFAULT_OUTPUT_DIR = ROOT / "output" / "page_content"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass


def load_search_results(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "results" in payload:
            return payload["results"]
        if isinstance(payload, list):
            return payload
        raise ValueError(f"Unsupported JSON structure: {path}")

    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = {k.strip(): (v.strip() if v else "") for k, v in raw.items() if k}
            if row.get("url"):
                rows.append(row)
    return rows


def detect_language_hint(text: str) -> str:
    if not text:
        return "unknown"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if re.search(r"[\u0600-\u06ff]", text):
        return "ar"
    if re.search(r"[a-zA-Z]", text):
        return "en"
    return "unknown"


def extract_clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def fetch_page(url: str, timeout: int, max_retries: int) -> dict[str, Any]:
    headers = {"User-Agent": USER_AGENT}
    last_status = "error"

    for attempt in range(max_retries):
        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=timeout,
                allow_redirects=True,
            )
            last_status = str(response.status_code)
            if response.status_code != 200:
                if attempt < max_retries - 1:
                    time.sleep(1.5)
                    continue
                return {
                    "html_status": last_status,
                    "raw_html": "",
                    "clean_text": "",
                    "language": "unknown",
                    "text_length": 0,
                }

            raw_html = response.text
            clean_text = extract_clean_text(raw_html)
            return {
                "html_status": "200",
                "raw_html": raw_html,
                "clean_text": clean_text,
                "language": detect_language_hint(clean_text),
                "text_length": len(clean_text),
            }
        except requests.RequestException:
            last_status = "request_error"
            if attempt < max_retries - 1:
                time.sleep(1.5)
                continue

    return {
        "html_status": last_status,
        "raw_html": "",
        "clean_text": "",
        "language": "unknown",
        "text_length": 0,
    }


def save_row_content(
    output_dir: Path,
    row: dict[str, Any],
    fetched: dict[str, Any],
    *,
    save_raw_html: bool,
) -> Path:
    city_id = row.get("city_id", "unknown")
    rank = row.get("rank", 0)
    search_date = row.get("search_date", "unknown").replace("-", "")
    out_dir = output_dir / city_id / search_date
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {**row, **fetched}
    if not save_raw_html:
        payload.pop("raw_html", None)

    out_path = out_dir / f"rank_{rank:03d}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def enrich_and_save_summary(
    rows: list[dict[str, Any]],
    output_path: Path,
    *,
    save_raw_html: bool,
) -> None:
    fieldnames = [
        "city_id",
        "city_name",
        "query",
        "search_date",
        "rank",
        "url",
        "domain",
        "title",
        "snippet",
        "html_status",
        "language",
        "text_length",
        "clean_text",
    ]
    if save_raw_html:
        fieldnames.append("raw_html")

    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch page content for search results")
    parser.add_argument(
        "--input",
        type=Path,
        help="Search result JSON/CSV file. Default: latest in agent_search_results/",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between requests")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument(
        "--save-raw-html",
        action="store_true",
        help="Include raw_html in per-page JSON and summary CSV",
    )
    parser.add_argument("--limit", type=int, default=0, help="Max URLs to fetch (0=all)")
    return parser.parse_args()


def resolve_input(path: Path | None) -> Path:
    if path:
        return path
    candidates = sorted(
        DEFAULT_INPUT_DIR.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No search result JSON in {DEFAULT_INPUT_DIR}")
    return candidates[0]


def main() -> int:
    configure_stdio()
    args = parse_args()

    input_path = resolve_input(args.input)
    rows = load_search_results(input_path)
    if args.limit > 0:
        rows = rows[: args.limit]

    print(f"Input : {input_path}")
    print(f"URLs  : {len(rows)}")
    print(f"Output: {args.output_dir}")
    print()

    enriched: list[dict[str, Any]] = []
    for i, row in enumerate(rows, start=1):
        url = row["url"]
        print(f"[{i}/{len(rows)}] rank={row.get('rank')} {url}")
        fetched = fetch_page(url, timeout=args.timeout, max_retries=args.max_retries)
        merged = {**row, **fetched}
        enriched.append(merged)

        out_path = save_row_content(
            args.output_dir,
            row,
            fetched,
            save_raw_html=args.save_raw_html,
        )
        print(
            f"  -> html_status={fetched['html_status']}, "
            f"text_length={fetched['text_length']}, file={out_path.name}"
        )

        if i < len(rows) and args.delay > 0:
            time.sleep(args.delay)

    stem = input_path.stem
    summary_csv = args.output_dir / f"{stem}_with_content.csv"
    summary_json = args.output_dir / f"{stem}_with_content.json"
    enrich_and_save_summary(enriched, summary_csv, save_raw_html=args.save_raw_html)
    summary_json.write_text(
        json.dumps(
            {"source": str(input_path), "result_count": len(enriched), "results": enriched},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print(f"Summary CSV : {summary_csv}")
    print(f"Summary JSON: {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
