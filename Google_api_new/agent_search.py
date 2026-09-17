"""
Agent Search (Vertex AI Search) city web search via searchLite + API key.

Step 1 only: returns url / title / snippet (search metadata).
Step 2: run fetch_page_content.py to download raw_html and clean_text.

Replaces deprecated Custom Search JSON API for new Google Cloud projects.
Docs: https://cloud.google.com/generative-ai-app-builder/docs/preview-search-results
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import uuid
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).parent
DEFAULT_CONFIG = ROOT / "city_query_config.csv"
DEFAULT_OUTPUT = ROOT / "output" / "agent_search_results"
SEARCH_LITE_ENDPOINT = (
    "https://discoveryengine.googleapis.com/v1/"
    "projects/{project}/locations/global/collections/default_collection/"
    "engines/{engine_id}/servingConfigs/default_search:searchLite"
)

AGENT_SEARCH_SETUP_HELP = """
【Agent Search 配置检查】

1. 在 GCP 启用 Discovery Engine API
   https://console.cloud.google.com/apis/library/discoveryengine.googleapis.com

2. 创建 Agent Search 应用（AI Applications → Site search）
   https://console.cloud.google.com/gen-app-builder/engines

3. 在 Apps 列表复制 Engine ID → 写入 .env 的 AGENT_SEARCH_ENGINE_ID

4. 创建 API Key（凭据页），建议限制为 discoveryengine.googleapis.com
   https://console.cloud.google.com/apis/credentials

5. .env 示例：
   GOOGLE_CLOUD_PROJECT=your-project-id
   AGENT_SEARCH_ENGINE_ID=your-engine-id
   GOOGLE_AGENT_SEARCH_API_KEY=your-api-key

注意：Agent Search 网站搜索需在控制台配置「要索引的站点」，
      并非旧版 Custom Search 的全网任意搜索。详见 migrate-from-cse 文档。
""".strip()


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass


def load_city_config(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row: dict[str, str] = {}
            for key, value in raw.items():
                if key is None:
                    continue
                row[key.strip()] = value.strip() if value else ""
            if row.get("canonical_city"):
                rows.append(row)
    return rows


def build_query(row: dict[str, str], query_field: str = "main_query") -> str:
    base = row.get(query_field, "").strip()
    if not base:
        raise ValueError(f"Missing {query_field} for {row.get('canonical_city')}")

    negatives: list[str] = []
    for raw_term in row.get("exclusion_terms", "").split(";"):
        term = raw_term.strip()
        if not term:
            continue
        if term.lower().endswith(" only"):
            term = term[:-5].strip()
        if not term:
            continue
        negatives.append(f'-"{term}"' if " " in term else f"-{term}")

    if negatives:
        return f"{base} {' '.join(negatives)}"
    return base


def extract_domain(url: str) -> str:
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def slugify_city(name: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", name, flags=re.UNICODE)
    return re.sub(r"[-\s]+", "_", slug.strip()).strip("_")


def serving_config_path(project: str, engine_id: str) -> str:
    return (
        f"projects/{project}/locations/global/collections/default_collection/"
        f"engines/{engine_id}/servingConfigs/default_search"
    )


def format_agent_error(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text}"

    err = payload.get("error", {})
    message = err.get("message", response.text)
    lines = [f"Agent Search API error {response.status_code}: {message}"]
    if response.status_code in {401, 403, 404}:
        lines.append("")
        lines.append(AGENT_SEARCH_SETUP_HELP)
    return "\n".join(lines)


def parse_search_result(item: dict[str, Any]) -> dict[str, str]:
    doc = item.get("document") or {}
    meta = doc.get("derivedStructData") or doc.get("structData") or {}

    url = str(meta.get("link") or meta.get("uri") or doc.get("uri") or "")
    title = str(meta.get("title") or doc.get("title") or "")

    snippet = ""
    snippets = meta.get("snippets") or []
    if snippets and isinstance(snippets[0], dict):
        snippet = str(snippets[0].get("snippet") or "")
    if not snippet:
        snippet = str(meta.get("snippet") or doc.get("content") or "")

    return {
        "url": url,
        "title": title,
        "snippet": snippet,
        "display_link": extract_domain(url),
        "formatted_url": url,
    }


def search_agent_lite(
    *,
    project: str,
    engine_id: str,
    api_key: str,
    query: str,
    page_size: int,
    user_pseudo_id: str,
) -> list[dict[str, Any]]:
    url = SEARCH_LITE_ENDPOINT.format(project=project, engine_id=engine_id)
    body = {
        "servingConfig": serving_config_path(project, engine_id),
        "query": query,
        "userPseudoId": user_pseudo_id,
        "pageSize": max(1, min(100, page_size)),
        "contentSearchSpec": {
            "snippetSpec": {"returnSnippet": True},
        },
    }

    response = requests.post(
        url,
        params={"key": api_key},
        json=body,
        timeout=60,
    )
    if response.status_code != 200:
        raise RuntimeError(format_agent_error(response))

    payload = response.json()
    return payload.get("results") or []


def normalize_results(
    *,
    city_row: dict[str, str],
    query: str,
    search_date: str,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    city_name = city_row["canonical_city"]
    city_id = slugify_city(city_name)
    rows: list[dict[str, Any]] = []

    for idx, item in enumerate(items, start=1):
        parsed = parse_search_result(item)
        rows.append(
            {
                "city_id": city_id,
                "city_name": city_name,
                "country_or_region": city_row.get("country_or_region", ""),
                "query": query,
                "search_date": search_date,
                "rank": idx,
                "url": parsed["url"],
                "domain": extract_domain(parsed["url"]),
                "title": parsed["title"],
                "snippet": parsed["snippet"],
                "display_link": parsed["display_link"],
                "formatted_url": parsed["formatted_url"],
                "search_backend": "agent_search_searchLite",
            }
        )
    return rows


def save_results(
    output_dir: Path,
    city_name: str,
    search_date: str,
    query: str,
    rows: list[dict[str, Any]],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    slug = slugify_city(city_name)
    stamp = search_date.replace("-", "")

    json_path = output_dir / f"{slug}_{stamp}.json"
    csv_path = output_dir / f"{slug}_{stamp}.csv"

    payload = {
        "city_name": city_name,
        "query": query,
        "search_date": search_date,
        "search_backend": "agent_search_searchLite",
        "result_count": len(rows),
        "results": rows,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fieldnames = list(rows[0].keys()) if rows else [
        "city_id", "city_name", "query", "search_date", "rank", "url", "title", "snippet"
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path


def load_credentials() -> tuple[str, str, str, str]:
    project = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    engine_id = os.getenv("AGENT_SEARCH_ENGINE_ID", "").strip()
    api_key = os.getenv("GOOGLE_AGENT_SEARCH_API_KEY", "").strip()
    if not api_key:
        api_key = os.getenv("GOOGLE_CSE_API_KEY", "").strip()
    user_pseudo_id = os.getenv("AGENT_SEARCH_USER_PSEUDO_ID", "city_research_bot").strip()
    return project, engine_id, api_key, user_pseudo_id


def check_credentials() -> int:
    project, engine_id, api_key, user_pseudo_id = load_credentials()
    print("正在检查 Agent Search (searchLite) 凭证...", flush=True)
    print(f"  project   : {project or '(missing)'}", flush=True)
    print(f"  engine_id : {engine_id or '(missing)'}", flush=True)
    print(f"  api_key   : {'*' * 8 + api_key[-4:] if api_key else '(missing)'}", flush=True)
    print(flush=True)

    if not project or not engine_id or not api_key:
        print("ERROR: .env 缺少 GOOGLE_CLOUD_PROJECT / AGENT_SEARCH_ENGINE_ID / GOOGLE_AGENT_SEARCH_API_KEY", file=sys.stderr)
        print(AGENT_SEARCH_SETUP_HELP, file=sys.stderr)
        return 1

    items = search_agent_lite(
        project=project,
        engine_id=engine_id,
        api_key=api_key,
        query="Abu Dhabi United Arab Emirates city",
        page_size=3,
        user_pseudo_id=user_pseudo_id,
    )
    print(f"OK — 返回 {len(items)} 条结果")
    for i, item in enumerate(items, start=1):
        parsed = parse_search_result(item)
        print(f"[{i}] {parsed['title'] or '(no title)'}")
        print(f"     {parsed['url']}")
    return 0


def run_city_search(
    city_row: dict[str, str],
    *,
    project: str,
    engine_id: str,
    api_key: str,
    user_pseudo_id: str,
    max_results: int,
    query_field: str,
    output_dir: Path,
    search_date: str,
) -> list[dict[str, Any]]:
    query = build_query(city_row, query_field=query_field)
    print(f"[{city_row['canonical_city']}] query: {query}")

    items = search_agent_lite(
        project=project,
        engine_id=engine_id,
        api_key=api_key,
        query=query,
        page_size=max_results,
        user_pseudo_id=user_pseudo_id,
    )
    rows = normalize_results(
        city_row=city_row,
        query=query,
        search_date=search_date,
        items=items,
    )
    json_path, csv_path = save_results(
        output_dir,
        city_row["canonical_city"],
        search_date,
        query,
        rows,
    )
    print(f"  -> {len(rows)} results")
    print(f"  -> {csv_path}")
    print(f"  -> {json_path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agent Search city web search")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--city", type=str, default=None)
    parser.add_argument("--max-results", type=int, default=10)
    parser.add_argument(
        "--query-field",
        choices=["main_query", "alternative_query_1"],
        default="main_query",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--search-date", type=str, default=date.today().isoformat())
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    configure_stdio()
    load_dotenv(ROOT / ".env")
    args = parse_args()

    if args.check:
        try:
            return check_credentials()
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1

    cities = load_city_config(args.config)
    if args.city:
        cities = [r for r in cities if r["canonical_city"] == args.city]
        if not cities:
            print(f'City not found: "{args.city}"', file=sys.stderr)
            return 1

    if args.dry_run:
        for city_row in cities:
            query = build_query(city_row, query_field=args.query_field)
            print(f"[dry-run] {city_row['canonical_city']}: {query}")
        return 0

    project, engine_id, api_key, user_pseudo_id = load_credentials()
    if not project or not engine_id or not api_key:
        print("Missing Agent Search credentials in .env", file=sys.stderr)
        print(AGENT_SEARCH_SETUP_HELP, file=sys.stderr)
        return 1

    for city_row in cities:
        try:
            run_city_search(
                city_row,
                project=project,
                engine_id=engine_id,
                api_key=api_key,
                user_pseudo_id=user_pseudo_id,
                max_results=args.max_results,
                query_field=args.query_field,
                output_dir=args.output_dir,
                search_date=args.search_date,
            )
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
