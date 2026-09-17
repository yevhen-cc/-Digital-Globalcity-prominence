"""
Google Custom Search JSON API — city organic search.

Reads city_query_config.csv, runs standardized queries, saves ranked results.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).parent
DEFAULT_CONFIG = ROOT / "city_query_config.csv"
DEFAULT_OUTPUT = ROOT / "output" / "search_results"
CSE_ENDPOINT = "https://www.googleapis.com/customsearch/v1"
MAX_PER_REQUEST = 10

CSE_SETUP_HELP = """
【403 项目无权使用 Custom Search API】请在 Google Cloud 控制台检查：

1. 启用 API
   https://console.cloud.google.com/apis/library/customsearch.googleapis.com
   → 选择与 API Key 相同的项目 → 点击「启用 / Enable」

2. 检查 API Key 限制
   https://console.cloud.google.com/apis/credentials
   → 打开你正在使用的 API Key
   →「API 限制」选「不限制密钥」，或「限制密钥」且勾选「Custom Search API」
   →「应用限制」若设为 HTTP 引荐来源，命令行脚本会失败，请改为「无」

3. 绑定结算账号（新项目常需要，仍有免费 100 次/天）
   https://console.cloud.google.com/billing

4. 若提示项目无访问权限：确认不是误用了别的产品的 Key；
   Custom Search 需要单独在 programmablesearchengine.google.com 创建 cx。
""".strip()

CSE_EXPIRED_KEY_HELP = """
【400 API Key 已过期或无效】请重新生成密钥：

1. 打开 https://console.cloud.google.com/apis/credentials
2. 点击「创建凭据」→「API 密钥」，或删除旧 Key 后新建
3. 将新 Key 写入 .env 的 GOOGLE_CSE_API_KEY=
4. 确认该 Key 所在项目已启用 Custom Search API（见上一步 403 说明）
5. 重新运行: python google_cse_search.py --check
""".strip()


def format_cse_error(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return f"HTTP {response.status_code}: {response.text}"

    err = payload.get("error", {})
    message = err.get("message", response.text)
    lines = [f"Google CSE API error {response.status_code}: {message}"]

    msg_lower = message.lower()
    details = err.get("details") or []
    reasons = [
        d.get("reason", "")
        for d in details
        if isinstance(d, dict) and d.get("@type", "").endswith("ErrorInfo")
    ]

    if "expired" in msg_lower or "api key not valid" in msg_lower:
        lines.append("")
        lines.append(CSE_EXPIRED_KEY_HELP)
    elif "API_KEY_SERVICE_BLOCKED" in reasons or response.status_code == 403:
        lines.append("")
        lines.append(CSE_SETUP_HELP)
    elif err.get("errors"):
        reason = err["errors"][0].get("reason", "")
        if reason in {"dailyLimitExceeded", "userRateLimitExceeded"}:
            lines.append("")
            lines.append("今日 Custom Search API 配额已用尽（免费约 100 次/天）。")

    return "\n".join(lines)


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


def search_google_cse(
    *,
    api_key: str,
    cx: str,
    query: str,
    max_results: int,
    gl: str | None,
    lr: str | None,
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    start = 1

    while len(collected) < max_results:
        batch_size = min(MAX_PER_REQUEST, max_results - len(collected))
        params: dict[str, Any] = {
            "key": api_key,
            "cx": cx,
            "q": query,
            "num": batch_size,
            "start": start,
            "safe": "off",
        }
        if gl:
            params["gl"] = gl
        if lr:
            params["lr"] = lr

        response = requests.get(CSE_ENDPOINT, params=params, timeout=30)
        if response.status_code != 200:
            raise RuntimeError(format_cse_error(response))

        payload = response.json()
        items = payload.get("items") or []
        if not items:
            break

        collected.extend(items)
        if len(items) < batch_size:
            break

        start += len(items)
        if start > 91:
            break

    return collected[:max_results]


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
        url = item.get("link", "")
        rows.append(
            {
                "city_id": city_id,
                "city_name": city_name,
                "country_or_region": city_row.get("country_or_region", ""),
                "query": query,
                "search_date": search_date,
                "rank": idx,
                "url": url,
                "domain": extract_domain(url),
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "display_link": item.get("displayLink", ""),
                "formatted_url": item.get("formattedUrl", ""),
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
        "result_count": len(rows),
        "results": rows,
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    fieldnames = [
        "city_id",
        "city_name",
        "country_or_region",
        "query",
        "search_date",
        "rank",
        "url",
        "domain",
        "title",
        "snippet",
        "display_link",
        "formatted_url",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return json_path, csv_path


def run_city_search(
    city_row: dict[str, str],
    *,
    api_key: str,
    cx: str,
    max_results: int,
    gl: str | None,
    lr: str | None,
    query_field: str,
    output_dir: Path,
    search_date: str,
) -> list[dict[str, Any]]:
    query = build_query(city_row, query_field=query_field)
    print(f"[{city_row['canonical_city']}] query: {query}")

    items = search_google_cse(
        api_key=api_key,
        cx=cx,
        query=query,
        max_results=max_results,
        gl=gl,
        lr=lr,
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
    parser = argparse.ArgumentParser(description="Google CSE city search")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="City query config CSV",
    )
    parser.add_argument(
        "--city",
        type=str,
        default=None,
        help='Run a single city, e.g. "Abu Dhabi"',
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=10,
        help="Max organic results per city (API allows up to 100 via pagination)",
    )
    parser.add_argument(
        "--query-field",
        choices=["main_query", "alternative_query_1"],
        default="main_query",
        help="Which query column to use from config",
    )
    parser.add_argument(
        "--gl",
        type=str,
        default="us",
        help='Geolocation hint, e.g. "us". Use "global" to omit.',
    )
    parser.add_argument(
        "--lr",
        type=str,
        default="lang_en",
        help='Language restrict, e.g. "lang_en". Use "none" to omit.',
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for JSON/CSV output",
    )
    parser.add_argument(
        "--search-date",
        type=str,
        default=date.today().isoformat(),
        help="Search date recorded in output (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print query plan without calling the API",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify API key + cx with a minimal test query",
    )
    return parser.parse_args()


def check_credentials(api_key: str, cx: str) -> int:
    print("正在检查 Google Custom Search API 凭证...", flush=True)
    print(f"  API key: {'*' * 8}{api_key[-4:] if len(api_key) >= 4 else '****'}", flush=True)
    print(f"  cx:      {cx}", flush=True)
    print(flush=True)

    response = requests.get(
        CSE_ENDPOINT,
        params={"key": api_key, "cx": cx, "q": "test", "num": 1},
        timeout=30,
    )
    if response.status_code == 200:
        total = response.json().get("searchInformation", {}).get("totalResults", "?")
        print("OK: API 可用，测试查询成功。")
        print(f"  totalResults (test): {total}")
        return 0

    print(format_cse_error(response), file=sys.stderr)
    return 1


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (OSError, ValueError):
                pass


def main() -> int:
    configure_stdio()
    load_dotenv(ROOT / ".env")
    args = parse_args()

    cities = load_city_config(args.config)
    if args.city:
        cities = [r for r in cities if r["canonical_city"] == args.city]
        if not cities:
            print(f'City not found in config: "{args.city}"', file=sys.stderr)
            return 1

    gl = None if args.gl.lower() == "global" else args.gl
    lr = None if args.lr.lower() == "none" else args.lr

    if args.dry_run:
        for city_row in cities:
            query = build_query(city_row, query_field=args.query_field)
            print(f"[dry-run] city={city_row['canonical_city']}")
            print(f"  query_field={args.query_field}")
            print(f"  query={query}")
            print(f"  max_results={args.max_results}, gl={gl}, lr={lr}")
            print(f"  search_date={args.search_date}")
            print(f"  output_dir={args.output_dir}")
        return 0

    api_key = os.getenv("GOOGLE_CSE_API_KEY", "").strip()
    cx = os.getenv("GOOGLE_CSE_CX", "").strip()
    if not api_key or not cx:
        print(
            "Missing GOOGLE_CSE_API_KEY or GOOGLE_CSE_CX.\n"
            f"Copy {ROOT / '.env.example'} to {ROOT / '.env'} and fill in credentials.",
            file=sys.stderr,
        )
        return 1

    if args.check:
        return check_credentials(api_key, cx)

    for city_row in cities:
        run_city_search(
            city_row,
            api_key=api_key,
            cx=cx,
            max_results=args.max_results,
            gl=gl,
            lr=lr,
            query_field=args.query_field,
            output_dir=args.output_dir,
            search_date=args.search_date,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
