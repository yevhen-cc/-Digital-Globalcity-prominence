# -*- coding: utf-8 -*-
"""Build three (plus OEGCI extra) city-model CSVs for the 50-city roster."""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(r"e:\code\cyy\OnlineCityWorld")
CITIES_PATH = ROOT / "research" / "survey" / "cities50.csv"
OEGCI_TXT = ROOT / "research" / "survey" / "raw" / "OEGCI2025.txt"
KEARNEY_TXT = ROOT / "research" / "survey" / "raw" / "kearney_2024_report.txt"
KEARNEY_2025_TXT = ROOT / "research" / "survey" / "raw" / "kearney_2025_report.txt"
OUT = ROOT / "research" / "survey" / "model_scores_50cities"
OUT.mkdir(parents=True, exist_ok=True)

CITIES = [
    "Abu Dhabi", "Atlanta", "Barcelona", "Berlin", "Boston", "Brussels",
    "Budapest", "Charlotte", "Chicago", "Copenhagen", "Dubai", "Dublin",
    "Geneva", "Helsinki", "Hong Kong", "Houston", "Istanbul", "Kuala Lumpur",
    "Lisbon", "London", "Los Angeles", "Madrid", "Melbourne", "Miami",
    "Milan", "Munich", "New York", "Oslo", "Paris", "Philadelphia",
    "Phoenix", "Prague", "Riyadh", "Rome", "Seattle", "Seoul", "Singapore",
    "Stockholm", "Sydney", "Taipei", "Tel Aviv", "Tokyo", "Toronto",
    "Vancouver", "Vienna", "Cairo", "Lagos", "São Paulo", "Santiago", "Lima",
]

# ---------------------------------------------------------------------------
# GaWC 2024 — official classification list (connectivity-ordered)
# https://gawc.lboro.ac.uk/gawc-worlds/the-world-according-to-gawc/world-cities-2024/
# ---------------------------------------------------------------------------
GAWC_ORDERED = [
    ("Alpha++", ["London", "New York"]),
    ("Alpha+", ["Hong Kong", "Beijing", "Singapore", "Shanghai", "Paris", "Dubai", "Tokyo", "Sydney"]),
    ("Alpha", [
        "Seoul", "Milan", "Toronto", "Frankfurt", "Chicago", "Jakarta", "Sao Paulo",
        "Mexico City", "Mumbai", "Madrid", "Warsaw", "Guangzhou", "Istanbul",
        "Amsterdam", "Bangkok", "Los Angeles", "Kuala Lumpur",
    ]),
    ("Alpha-", [
        "Luxembourg", "Taipei", "Shenzhen", "Brussels", "Zurich", "Buenos Aires",
        "Melbourne", "San Francisco", "Riyadh", "Santiago", "Düsseldorf", "Stockholm",
        "Washington DC", "Vienna", "Lisbon", "Munich", "Dublin", "Houston", "Berlin",
        "Johannesburg", "Boston", "New Delhi",
    ]),
    ("Beta+", [
        "Bogota", "Ho Chi Minh City", "Rome", "Bangalore", "Budapest", "Athens",
        "Hamburg", "Doha", "Chengdu", "Miami", "Tianjin", "Dallas", "Atlanta",
        "Auckland", "Barcelona", "Hangzhou", "Bucharest", "Lima", "Montreal", "Prague",
    ]),
    ("Beta", [
        "Chongqing", "Tel Aviv", "Brisbane", "Cairo", "Hanoi", "Nanjing", "Oslo",
        "Perth", "Abu Dhabi", "Copenhagen", "Manama", "Wuhan", "Manila", "Xiamen",
        "Nairobi", "Kiev", "Geneva", "Jinan", "Calgary", "Zhengzhou", "Shenyang",
        "Dalian", "Suzhou",
    ]),
    ("Beta-", [
        "Qingdao", "Casablanca", "Changsha", "Beirut", "Port Louis", "Denver",
        "Lagos", "Belgrade", "Montevideo", "Vancouver", "Seattle", "Manchester",
        "Sofia", "Bratislava", "Rio de Janeiro", "Lyon", "Xi’an", "Helsinki",
        "Kunming", "Zagreb", "Nicosia", "Karachi", "Caracas", "Hefei", "Stuttgart",
        "Panama City", "Chennai", "Philadelphia",
    ]),
    ("Gamma+", [
        "Tunis", "Fuzhou", "Guatemala City", "Hyderabad", "Cape Town", "Dhaka",
        "Porto", "Austin", "San Diego", "Minneapolis", "Antwerp", "Almaty",
        "Amman", "Santo Domingo", "Rotterdam", "Adelaide", "Lahore", "Colombo",
        "Taiyuan", "Kuwait City",
    ]),
    ("Gamma", [
        "Monterrey", "Osaka", "Haikou", "Tbilisi", "Tampa", "Tirana", "Quito",
        "Nashville", "Islamabad", "Kampala", "San Salvador", "Muscat", "Phnom Penh",
        "Birmingham (UK)", "Pune", "Ningbo", "Harbin", "San Jose (CA)", "Bologna",
        "San José (Costa Rica)", "Ahmedabad", "Bristol", "Tegucigalpa", "Riga",
        "Detroit",
    ]),
    ("Gamma-", [
        "Poznan", "Labuan", "Charlotte", "Pittsburgh", "Valencia (Spain)",
        "Edinburgh", "Jeddah", "Turin", "Katowice", "Baku", "Penang",
        "Dar es Salaam", "Wellington", "Managua", "Cleveland", "Nanchang",
        "Changchun", "Cali", "St Louis", "Ljubljana", "Baltimore", "Bilbao",
        "Marseille", "Surabaya", "Accra",
    ]),
    ("High Sufficiency", [
        "Izmir", "Harare", "Maputo", "Vilnius", "Macao", "Gothenburg", "Raleigh",
        "Queretaro", "Glasgow", "Zhuhai", "Phoenix", "Dakar", "Cincinnati",
        "Skopje", "Kansas City", "Limassol", "La Paz", "Leeds", "Guayaquil",
        "Hartford", "Belfast", "Indianapolis", "Algiers", "Shijiazhuang",
        "Lusaka", "Guadalajara",
    ]),
]

GAWC_CLASS_ZH = {
    "Alpha++": "超阿尔法（与伦敦/纽约为同一最高一体化层级）",
    "Alpha+": "阿尔法+（高度一体化，补充伦敦/纽约）",
    "Alpha": "阿尔法（连接主要经济区域与国家进入世界经济）",
    "Alpha-": "阿尔法-（非常重要的世界城市）",
    "Beta+": "贝塔+（重要世界城市，连接所在地区/国家进入世界经济）",
    "Beta": "贝塔",
    "Beta-": "贝塔-",
    "Gamma+": "伽马+",
    "Gamma": "伽马（连接较小地区，或全球产能不在高级生产性服务）",
    "Gamma-": "伽马-",
    "High Sufficiency": "高服务充足（尚非GaWC定义的世界城市，但服务充足）",
    "Sufficiency": "服务充足",
}

gawc_lookup = {}
ordinal = 0
for cls, cities in GAWC_ORDERED:
    for i, name in enumerate(cities, start=1):
        ordinal += 1
        gawc_lookup[name] = {
            "class": cls,
            "rank_in_class": i,
            "n_in_class": len(cities),
            "list_ordinal": ordinal,
        }

GAWC_ALIAS = {"São Paulo": "Sao Paulo"}

# ---------------------------------------------------------------------------
# Kearney GCI / GCO 2024
# Source: Kearney, Resurgent in a world at risk: 2024 Global Cities Report, Appendix C/D
# Parsed from the extracted appendix text (do not hand-align year columns).
# ---------------------------------------------------------------------------
def _kearney_token(ln: str):
    s = ln.strip().replace("\xa0", " ").replace("−", "-").replace("–", "-")
    if not s:
        return None
    if s in {"—", "-"}:
        return ("blank", None)
    if re.fullmatch(r"[+-]?\d+", s):
        return ("num", int(s))
    if (
        re.search(r"[A-Za-zÀ-ÿ]", s)
        and len(s) <= 40
        and not s.startswith("Appendix")
        and not s.startswith("City 2024")
        and not s.startswith("City 2025")
        and s != "Rank"
        and "2023 2022" not in s
        and "2024 2023" not in s
        and "Kearney" not in s
    ):
        return ("name", s)
    return None


def parse_kearney_appendix(kind: str) -> tuple[dict[str, int], dict[str, int | None]]:
    """Return ({city: rank_2024}, {city: rank_2023}) for GCI or GCO.

    Appendix layout: city-name list, then 2024/2023/2022/2021/2020/2019/delta
    columns as separate number stacks. Page C(2/2) first group (GCI 81–120)
    only retained the delta stack in the text extract; 2024 rank still equals
    list order.
    """
    text = KEARNEY_TXT.read_text(encoding="utf-8")
    marker = (
        "Appendix C Full 2024 Global Cities Index ranking"
        if kind == "gci"
        else "Appendix D Full 2024 Global Cities Outlook ranking"
    )
    start = text.find(marker)
    if start < 0:
        raise SystemExit(f"Kearney appendix not found: {marker}")
    if kind == "gci":
        end = text.find("Appendix D", start + 20)
    else:
        end = text.find("For more information", start + 20)
    if end < 0:
        end = len(text)
    section = text[start:end]
    blocks: list[tuple[list[str], list[list[int | None]]]] = []
    cur_names: list[str] = []
    cur_stacks: list[list[int | None]] = []
    cur_stack: list[int | None] = []
    mode = "names"
    for raw in section.splitlines():
        tok = _kearney_token(raw)
        if tok is None:
            continue
        kind_t, val = tok
        if kind_t == "name":
            if mode == "nums":
                if cur_stack:
                    cur_stacks.append(cur_stack)
                    cur_stack = []
                if cur_names:
                    blocks.append((cur_names, cur_stacks))
                cur_names, cur_stacks = [], []
                mode = "names"
            cur_names.append(val)
        else:
            mode = "nums"
            if cur_names and cur_stack and len(cur_stack) == len(cur_names):
                cur_stacks.append(cur_stack)
                cur_stack = []
            cur_stack.append(val)
    if cur_stack:
        cur_stacks.append(cur_stack)
    if cur_names:
        blocks.append((cur_names, cur_stacks))

    rank24: dict[str, int] = {}
    rank23 = {}
    offset = 0
    for block_names, stacks in blocks:
        n = len(block_names)
        for i, city in enumerate(block_names, start=1):
            rank24[city] = offset + i
        # Identify 2023 column: a stack of length n whose values are mostly
        # in 1..156 (not signed deltas). Prefer the second such stack if the
        # first is exactly 2024 sequential ranks.
        year_stacks = []
        for st in stacks:
            if len(st) != n:
                continue
            nums = [x for x in st if x is not None]
            if not nums:
                continue
            neg = sum(1 for x in st if isinstance(x, int) and x < 0)
            if neg >= 3:
                continue  # delta column
            if all(x is None or (1 <= x <= 156) for x in st):
                year_stacks.append(st)
        r23 = None
        if year_stacks:
            first = year_stacks[0]
            sequential = first == list(range(offset + 1, offset + n + 1))
            if sequential and len(year_stacks) >= 2:
                r23 = year_stacks[1]
            elif not sequential:
                # truncated page: no 2024/2023 stacks, only deltas
                r23 = None
            else:
                r23 = year_stacks[1] if len(year_stacks) >= 2 else None
        if r23 is not None:
            for city, val in zip(block_names, r23):
                rank23[city] = val
        offset += n

    if len(rank24) != 156:
        raise SystemExit(f"{kind} parsed {len(rank24)} cities, expected 156: {list(rank24)[:5]}...{list(rank24)[-5:]}")
    return rank24, rank23


KGI_2024, KGI_2023 = parse_kearney_appendix("gci")
GCO_2024, _GCO_2023 = parse_kearney_appendix("gco")
_checks = [
    ("gci24", "New York", KGI_2024, 1),
    ("gci24", "Lagos", KGI_2024, 131),
    ("gci23", "Houston", KGI_2023, 39),
    ("gci23", "Stockholm", KGI_2023, 40),
    ("gci23", "São Paulo", KGI_2023, 46),
    ("gci23", "Charlotte", KGI_2023, None),
    ("gco24", "Munich", GCO_2024, 2),
    ("gco24", "São Paulo", GCO_2024, 86),
    ("gco24", "Istanbul", GCO_2024, 126),
    ("gco24", "Cairo", GCO_2024, 136),
    ("gco24", "Lagos", GCO_2024, 154),
]
for label, city, table, expect in _checks:
    got = table.get(city, "MISSING")
    if got != expect:
        raise SystemExit(f"Kearney parse check failed {label} {city}: got {got}, expected {expect}")


def parse_kearney_2025_gci() -> dict[str, int]:
    """GCI 2025 名次 = Appendix C 名单顺序（158 城）。不读年份列。"""
    text = KEARNEY_2025_TXT.read_text(encoding="utf-8")
    start = text.find("Appendix C Full GCI 2025 ranking (1/2)")
    end = text.find("Appendix D Full GCO 2025 ranking")
    if start < 0 or end < 0:
        raise SystemExit("Kearney 2025 Appendix C/D markers not found")
    rank: dict[str, int] = {}
    offset = 0
    cur_names: list[str] = []
    mode = "names"
    for raw in text[start:end].splitlines():
        tok = _kearney_token(raw)
        if tok is None:
            continue
        kind_t, val = tok
        if kind_t == "name":
            if mode == "nums":
                n = len(cur_names)
                for i, city in enumerate(cur_names, start=1):
                    rank[city] = offset + i
                offset += n
                cur_names = []
                mode = "names"
            cur_names.append(val)
        else:
            mode = "nums"
    if cur_names:
        n = len(cur_names)
        for i, city in enumerate(cur_names, start=1):
            rank[city] = offset + i
        offset += n
    if len(rank) != 158:
        raise SystemExit(f"Kearney GCI 2025 parsed {len(rank)} cities, expected 158")
    return rank


KGI_2025_SPOTCHECKS = {
    "New York": 1,
    "London": 2,
    "Paris": 3,
    "Tokyo": 4,
    "Singapore": 5,
    "Hong Kong": 7,
    "Los Angeles": 9,
    "Chicago": 10,
    "Madrid": 11,
    "Seoul": 12,
    "Toronto": 13,
    "Melbourne": 16,
    "Brussels": 17,
    "Istanbul": 18,
    "Sydney": 20,
    "Berlin": 21,
    "Barcelona": 22,
    "Dubai": 23,
    "Miami": 24,
    "Vienna": 25,
    "Boston": 26,
    "Rome": 27,
    "São Paulo": 28,
    "Milan": 30,
    "Houston": 32,
    "Stockholm": 35,
    "Atlanta": 36,
    "Munich": 40,
    "Lisbon": 41,
    "Copenhagen": 42,
    "Geneva": 43,
    "Dublin": 44,
    "Taipei": 46,
    "Vancouver": 47,
    "Prague": 48,
    "Abu Dhabi": 49,
    "Seattle": 52,
    "Philadelphia": 54,
    "Kuala Lumpur": 55,
    "Riyadh": 56,
    "Budapest": 57,
    "Santiago": 59,
    "Oslo": 60,
    "Helsinki": 61,
    "Tel Aviv": 63,
    "Lima": 69,
    "Cairo": 70,
    "Charlotte": 76,
    "Phoenix": 77,
    "Lagos": 132,
}

KEARNEY_GCI_DIMS = [
    ("business_activity", "商业活动", 0.30, "资本流动、市场动态、大型企业存在"),
    ("human_capital", "人力资本", 0.30, "教育水平、人才流动"),
    ("information_exchange", "信息交流", 0.15, "互联网及其他媒体信息获取"),
    ("cultural_experience", "文化体验", 0.15, "博物馆、文化活动、大型体育赛事"),
    ("political_engagement", "政治事务", 0.10, "政治活动、智库、使领馆"),
]
KEARNEY_GCI_INDICATORS = (
    "Business activity (7): Fortune 500; Top global services firms; Capital markets; "
    "Air freight; Sea freight; ICCA conferences; Unicorn companies. "
    "Human capital (7): Foreign-born population; Top universities; Population with tertiary degree; "
    "International student population; Number of international schools; Medical universities; Ease of entry (new 2024). "
    "Information exchange (6): News agency bureaus; Broadband subscribers; Freedom of expression; "
    "Online presence; Internet speed (new 2024); Data center presence (new 2024). "
    "Cultural experience (6): Museums; Visual and performing arts; Sporting events; "
    "International travelers; Culinary offerings; Sister cities. "
    "Political engagement (5): Embassies and consulates; Think tanks; International organizations; "
    "Political conferences; Local institutions with global reach."
)
KEARNEY_GCO_DIMS = [
    ("personal_wellbeing", "居民幸福感", 0.25, "安全、医疗、社会公平、环境表现"),
    ("economics", "经济状况", 0.25, "长期投资与GDP"),
    ("innovation", "创新", 0.25, "专利、私人投资、孵化器"),
    ("governance", "治理", 0.25, "透明度、官僚质量、营商便利"),
]

# ---------------------------------------------------------------------------
# GCIM Mid 2025 — official global-150 table order (Justin O'Beirne)
# https://www.justinobeirne.com/global-city-importance-model
# ---------------------------------------------------------------------------
GCIM = {
    "New York": ("1-S", 1, "Global City / 全球城市", "Top City"),
    "London": ("1-B", 4, "Global City / 全球城市", "Global City"),
    "Tokyo": ("1-B", 5, "Global City / 全球城市", "Global City"),
    "Paris": ("1-B", 7, "Global City / 全球城市", "Global City"),
    "Los Angeles": ("1-C", 8, "Global City / 全球城市", "Global City"),
    "Seoul": ("1-C", 11, "Global City / 全球城市", "Global City"),
    "Singapore": ("2-A", 12, "Major City / 大城市", "Almost Global"),
    "Hong Kong": ("2-A", 13, "Major City / 大城市", "Almost Global"),
    "Brussels": ("2-A", 14, "Major City / 大城市", "Almost Global"),
    "Taipei": ("2-A", 18, "Major City / 大城市", "Almost Global"),
    "Chicago": ("2-A", 19, "Major City / 大城市", "Almost Global"),
    "Istanbul": ("2-B", 20, "Major City / 大城市", "Exemplar Major"),
    "Dubai": ("2-B", 21, "Major City / 大城市", "Exemplar Major"),
    "Boston": ("2-B", 22, "Major City / 大城市", "Exemplar Major"),
    "Toronto": ("2-B", 24, "Major City / 大城市", "Exemplar Major"),
    "Berlin": ("2-B", 26, "Major City / 大城市", "Exemplar Major"),
    "São Paulo": ("2-B", 28, "Major City / 大城市", "Exemplar Major"),
    "Houston": ("2-B", 30, "Major City / 大城市", "Exemplar Major"),
    "Atlanta": ("2-B", 33, "Major City / 大城市", "Exemplar Major"),
    "Miami": ("2-B", 34, "Major City / 大城市", "Exemplar Major"),
    "Seattle": ("2-C", 37, "Major City / 大城市", "Lower Major"),
    "Sydney": ("2-C", 38, "Major City / 大城市", "Lower Major"),
    "Riyadh": ("2-C", 39, "Major City / 大城市", "Lower Major"),
    "Kuala Lumpur": ("2-C", 40, "Major City / 大城市", "Lower Major"),
    "Madrid": ("2-C", 41, "Major City / 大城市", "Lower Major"),
    "Milan": ("2-C", 42, "Major City / 大城市", "Lower Major"),
    "Munich": ("2-C", 44, "Major City / 大城市", "Lower Major"),
    "Philadelphia": ("2-C", 53, "Major City / 大城市", "Lower Major"),
    "Melbourne": ("2-C", 57, "Major City / 大城市", "Lower Major"),
    "Rome": ("3-A", 58, "Regional City / 区域城市", "Almost Major"),
    "Dublin": ("3-A", 59, "Regional City / 区域城市", "Almost Major"),
    "Vienna": ("3-A", 60, "Regional City / 区域城市", "Almost Major"),
    "Cairo": ("3-A", 61, "Regional City / 区域城市", "Almost Major"),
    "Phoenix": ("3-A", 68, "Regional City / 区域城市", "Almost Major"),
    "Santiago": ("3-A", 71, "Regional City / 区域城市", "Almost Major"),
    "Tel Aviv": ("3-A", 77, "Regional City / 区域城市", "Almost Major"),
    "Stockholm": ("3-A", 79, "Regional City / 区域城市", "Almost Major"),
    "Lima": ("3-B", 85, "Regional City / 区域城市", "Exemplar Regional"),
    "Geneva": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Lagos": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Barcelona": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Vancouver": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Abu Dhabi": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Copenhagen": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Lisbon": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Budapest": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Prague": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Oslo": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Helsinki": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
    "Charlotte": ("3-B", None, "Regional City / 区域城市", "Exemplar Regional"),
}

# More precise 3-B order among the 50: from official table, 3-B block includes
# Geneva/Lagos/Barcelona (col3 upper), then later Vancouver/Abu Dhabi/Copenhagen/
# Lisbon/Budapest/Prague/Oslo/Helsinki, and Charlotte still later.
# Leave numeric rank blank when not confidently counted; rating is authoritative.


def parse_oegci() -> dict[str, dict]:
    text = OEGCI_TXT.read_text(encoding="utf-8", errors="replace")
    chunk = text[text.find("1,000 GLOBAL CITIES RANKINGS", 400000) :]
    wanted = {c.lower(): c for c in CITIES}
    wanted["sao paulo"] = "São Paulo"
    wanted["são paulo"] = "São Paulo"
    out: dict[str, dict] = {}
    # rank, city, country, 5 dimension ranks (optional leading "1–25" range label)
    pat = re.compile(
        r"^\s*(?:\d+[–-]\d+\s+)?(\d+)\s+(.+?)\s{2,}(.+?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$"
    )
    for line in chunk.splitlines():
        m = pat.match(line)
        if not m:
            continue
        rank = int(m.group(1))
        city = re.sub(r"\s+", " ", m.group(2)).strip()
        key = city.lower()
        if key not in wanted:
            continue
        canon = wanted[key]
        out[canon] = {
            "overall_rank": rank,
            "economics_rank": int(m.group(4)),
            "human_capital_rank": int(m.group(5)),
            "quality_of_life_rank": int(m.group(6)),
            "environment_rank": int(m.group(7)),
            "governance_rank": int(m.group(8)),
            "country": re.sub(r"\s+", " ", m.group(3)).strip(),
        }
    fallback = {
        "New York": {"overall_rank": 1, "economics_rank": 1, "human_capital_rank": 4, "quality_of_life_rank": 90, "environment_rank": 168, "governance_rank": 161, "country": "United States"},
        "Dubai": {"overall_rank": 51, "economics_rank": 55, "human_capital_rank": 3, "quality_of_life_rank": 230, "environment_rank": 810, "governance_rank": 360, "country": "United Arab Emirates"},
        "Lagos": {"overall_rank": 526, "economics_rank": 487, "human_capital_rank": 89, "quality_of_life_rank": 913, "environment_rank": 460, "governance_rank": 894, "country": "Nigeria"},
    }
    for k, v in fallback.items():
        out.setdefault(k, v)
    return out


def write_kearney_2025_csv() -> None:
    """Write GCI 2025 50-city table. Does not overwrite the 2024 CSV."""
    kgi_2025 = parse_kearney_2025_gci()
    for city, expect in KGI_2025_SPOTCHECKS.items():
        got = kgi_2025.get(city, "MISSING")
        if got != expect:
            raise SystemExit(f"Kearney GCI 2025 check failed {city}: got {got}, expected {expect}")
    missing = [c for c in CITIES if c not in kgi_2025]
    if missing:
        raise SystemExit(f"Kearney GCI 2025 missing 50-city roster: {missing}")
    rows = []
    for city in CITIES:
        r25 = kgi_2025[city]
        r24 = KGI_2024.get(city)
        delta = "" if r24 is None else r24 - r25
        rows.append({
            "city": city,
            "model": "Kearney Global Cities Index (GCI) + Global Cities Outlook (GCO)",
            "year": 2025,
            "gci_rank_2025": r25,
            "gci_rank_2024": r24 if r24 is not None else "",
            "gci_rank_change_vs_2024": delta,
            "gci_overall_score": "",
            "gci_overall_score_note": "公开报告附录只给158城名次，不公布0–100总分及分维度分数",
            "gco_rank_2025": "",
            "gco_rank_2025_note": "本表未采录 GCO 2025；对照与残差只用 GCI 2025",
            "gci_n_cities": 158,
            "gci_n_indicators": 31,
            "dim_business_activity": "商业活动",
            "w_business_activity": 0.30,
            "dim_human_capital": "人力资本",
            "w_human_capital": 0.30,
            "dim_information_exchange": "信息交流",
            "w_information_exchange": 0.15,
            "dim_cultural_experience": "文化体验",
            "w_cultural_experience": 0.15,
            "dim_political_engagement": "政治事务",
            "w_political_engagement": 0.10,
            "gci_score_formula": "各维度加权平均后求和，量表0–100（100为满分）。维度内31项指标权重未公布。",
            "gci_indicators": KEARNEY_GCI_INDICATORS,
            "gco_dim_personal_wellbeing": "居民幸福感",
            "w_gco_personal_wellbeing": 0.25,
            "gco_dim_economics": "经济状况",
            "w_gco_economics": 0.25,
            "gco_dim_innovation": "创新",
            "w_gco_innovation": 0.25,
            "gco_dim_governance": "治理",
            "w_gco_governance": 0.25,
            "gco_n_indicators": 13,
            "gco_score_formula": "各指标取近5年变化率并外推5–10年，再按四维各25%加权，量表0–100。",
            "source": "Kearney, Accelerating through volatility: 2025 Global Cities Report, Appendix A/C",
            "source_url": "https://www.kearney.com/service/global-business-policy-council/gcr",
        })
    write_csv(OUT / "02_kearney_gci_gco_2025_50cities.csv", list(rows[0].keys()), rows)
    print("Kearney GCI 2025 missing", [c for c in CITIES if c not in kgi_2025])


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"wrote {path.name} n={len(rows)}")


def main() -> None:
    oegci = parse_oegci()
    print("oegci matched", len(oegci), sorted(set(CITIES) - set(oegci)))

    # ----- Model 1 GaWC -----
    gawc_rows = []
    for city in CITIES:
        key = GAWC_ALIAS.get(city, city)
        info = gawc_lookup.get(key)
        if not info:
            gawc_rows.append({
                "city": city,
                "model": "GaWC The World According to GaWC",
                "year": 2024,
                "gawc_class": "",
                "gawc_class_zh": "未出现在2024分类名单（需核对）",
                "rank_in_class": "",
                "n_in_class": "",
                "published_list_ordinal": "",
                "overall_score": "",
                "overall_score_note": "GaWC 2024不公布各城数值型全球网络连通度(GNC)，只公布等级",
                "dimension_1": "accountancy / 会计",
                "dimension_2": "advertising / 广告",
                "dimension_3": "finance / 金融",
                "dimension_4": "law / 法律",
                "dimension_5": "management_consultancy / 管理咨询",
                "dimension_weights": "无百分比权重。互锁网络模型：175家高级生产性服务企业 × 785城的服务值矩阵(0–5)，城市连通度由办公室网络间接流量汇总；五个行业通过企业样本进入同一网络，而非加权打分。",
                "calculation": "C_a = sum_i sum_{j≠a} v_ai * v_ji；再按连通度划分为 Alpha++ … Sufficiency 等级。伦敦、纽约为 Alpha++。",
                "source_url": "https://gawc.lboro.ac.uk/gawc-worlds/the-world-according-to-gawc/world-cities-2024/",
                "notes": "list_ordinal 为官网分类名单中的顺序（名单按连通度排序），不是官方名次。",
            })
            continue
        gawc_rows.append({
            "city": city,
            "model": "GaWC The World According to GaWC",
            "year": 2024,
            "gawc_class": info["class"],
            "gawc_class_zh": GAWC_CLASS_ZH[info["class"]],
            "rank_in_class": info["rank_in_class"],
            "n_in_class": info["n_in_class"],
            "published_list_ordinal": info["list_ordinal"],
            "overall_score": "",
            "overall_score_note": "GaWC 2024不公布各城数值型全球网络连通度(GNC)，只公布等级",
            "dimension_1": "accountancy / 会计",
            "dimension_2": "advertising / 广告",
            "dimension_3": "finance / 金融",
            "dimension_4": "law / 法律",
            "dimension_5": "management_consultancy / 管理咨询",
            "dimension_weights": "无百分比权重。互锁网络模型：175家高级生产性服务企业 × 785城的服务值矩阵(0–5)，城市连通度由办公室网络间接流量汇总；五个行业通过企业样本进入同一网络，而非加权打分。",
            "calculation": "C_a = sum_i sum_{j≠a} v_ai * v_ji；再按连通度划分为 Alpha++ … Sufficiency 等级。伦敦、纽约为 Alpha++。",
            "source_url": "https://gawc.lboro.ac.uk/gawc-worlds/the-world-according-to-gawc/world-cities-2024/",
            "notes": "list_ordinal 为官网分类名单中的顺序（名单按连通度排序），不是官方名次。输入规模 175 firms × 785 cities。",
        })
    write_csv(OUT / "01_gawc_2024_50cities.csv", list(gawc_rows[0].keys()), gawc_rows)

    # ----- Model 2 Kearney -----
    k_rows = []
    for city in CITIES:
        r24 = KGI_2024.get(city)
        r23 = KGI_2023.get(city)
        delta = ""
        if r24 is not None and r23 is not None:
            delta = r23 - r24  # positive = rose
        elif r24 is not None and r23 is None:
            delta = "new_in_2024"
        k_rows.append({
            "city": city,
            "model": "Kearney Global Cities Index (GCI) + Global Cities Outlook (GCO)",
            "year": 2024,
            "gci_rank_2024": r24 if r24 is not None else "",
            "gci_rank_2023": r23 if r23 is not None else "",
            "gci_rank_change_vs_2023": delta,
            "gci_overall_score": "",
            "gci_overall_score_note": "公开报告附录只给156城名次，不公布0–100总分及分维度分数",
            "gco_rank_2024": GCO_2024.get(city, ""),
            "gci_n_cities": 156,
            "gci_n_indicators": 31,
            "dim_business_activity": "商业活动",
            "w_business_activity": 0.30,
            "dim_human_capital": "人力资本",
            "w_human_capital": 0.30,
            "dim_information_exchange": "信息交流",
            "w_information_exchange": 0.15,
            "dim_cultural_experience": "文化体验",
            "w_cultural_experience": 0.15,
            "dim_political_engagement": "政治事务",
            "w_political_engagement": 0.10,
            "gci_score_formula": "各维度加权平均后求和，量表0–100（100为满分）。维度内31项指标权重未公布。",
            "gci_indicators": KEARNEY_GCI_INDICATORS,
            "gco_dim_personal_wellbeing": "居民幸福感",
            "w_gco_personal_wellbeing": 0.25,
            "gco_dim_economics": "经济状况",
            "w_gco_economics": 0.25,
            "gco_dim_innovation": "创新",
            "w_gco_innovation": 0.25,
            "gco_dim_governance": "治理",
            "w_gco_governance": 0.25,
            "gco_n_indicators": 13,
            "gco_score_formula": "各指标取近5年变化率并外推5–10年，再按四维各25%加权，量表0–100。",
            "source": "Kearney, Resurgent in a world at risk: 2024 Global Cities Report, Appendix A/C/D",
            "source_url": "https://www.kearney.com/service/global-business-policy-council/gcr",
        })
    write_csv(OUT / "02_kearney_gci_gco_2024_50cities.csv", list(k_rows[0].keys()), k_rows)
    write_kearney_2025_csv()

    # ----- Model 3 GCIM -----
    g_rows = []
    for city in CITIES:
        info = GCIM.get(city)
        if not info:
            rating, rank150, tier, peer = "", "", "", ""
        else:
            rating, rank150, tier, peer = info
        g_rows.append({
            "city": city,
            "model": "Global City Importance Model (GCIM)",
            "version": "Mid 2025 / April 2025 / v15.4.x",
            "gcim_rating": rating,
            "gcim_tier": tier,
            "gcim_peer_note": peer,
            "global_rank_in_top150": rank150 if rank150 is not None else "",
            "in_global_top150": "yes" if info else "unknown",
            "overall_numeric_score": "",
            "overall_score_note": "v15起改用A/B/C评级，原始数值分不公开",
            "n_dimensions": 4,
            "n_data_sources": 40,
            "dim_economic": "Economic / 经济",
            "w_economic": 0.30,
            "n_inputs_economic": 12,
            "economic_inputs_examples": "Metro GDP/GMP; financial centre profiles; financial market volumes/caps; corporations by revenue and market cap",
            "dim_political": "Political / 政治",
            "w_political": 0.30,
            "n_inputs_political": 12,
            "political_inputs_examples": "Capital status; diplomatic missions/embassies; international organization HQ; Global Geopolitical Power Model",
            "dim_cultural_technological": "Cultural + Technological / 文化与科技",
            "w_cultural_technological": 0.25,
            "n_inputs_cultural_technological": 10,
            "cultural_tech_inputs_examples": "Scientific output (Nature); patent counts; university ratings; overnight visitors; airport traffic",
            "dim_demographic": "Demographic / 人口",
            "w_demographic": 0.15,
            "n_inputs_demographic": 6,
            "demographic_inputs_examples": "Urban area population; foreign-born population; billionaire/HNWI population",
            "weight_rule": "研究假设（非官网公布）：Economics 30% + Political 30% + Cultural+Technological 25% + Demographic 15%。官网仅确认：v15起无一维超过30%；经济与地缘政治为最高两项；人口维低于其余三维。完整公式未公开。",
            "calculation": "40个数据源跨四维计分 → 五档层级（Global/Major/Regional/Subregional/Local）→ 每档再分A/B/C；1-S仅授予最高分城市（纽约）。城市按原始分排序，但更强调层级/评级而非精确名次。",
            "source_url": "https://www.justinobeirne.com/global-city-importance-model",
            "notes": "维度权重为研究假设（2026-08-16用户给定 30/30/25/15），不是GCIM官方数字。全球前150表中的名次按官网表格从上到下、从左到右计数。3-B城市数量多，未全部给出可靠序号的单元格留空，评级仍准确。多中心都市（如阿姆斯特丹-鹿特丹-海牙）在表中有合并与分列。",
        })
    write_csv(OUT / "03_gcim_2025_50cities.csv", list(g_rows[0].keys()), g_rows)

    # ----- Extra: Oxford Economics (user-supplied PDF) -----
    o_rows = []
    for city in CITIES:
        rec = oegci.get(city, {})
        o_rows.append({
            "city": city,
            "model": "Oxford Economics Global Cities Index",
            "year": 2025,
            "overall_rank": rec.get("overall_rank", ""),
            "n_cities": 1000,
            "country_in_report": rec.get("country", ""),
            "dim_economics": "Economics / 经济",
            "w_economics": 0.30,
            "economics_rank": rec.get("economics_rank", ""),
            "dim_human_capital": "Human Capital / 人力资本",
            "w_human_capital": 0.25,
            "human_capital_rank": rec.get("human_capital_rank", ""),
            "dim_quality_of_life": "Quality of Life / 生活质量",
            "w_quality_of_life": 0.25,
            "quality_of_life_rank": rec.get("quality_of_life_rank", ""),
            "dim_environment": "Environment / 环境",
            "w_environment": 0.10,
            "environment_rank": rec.get("environment_rank", ""),
            "dim_governance": "Governance / 治理",
            "w_governance": 0.10,
            "governance_rank": rec.get("governance_rank", ""),
            "score_formula": "各指标先按1000城归一化到0–100（最高100、最低0），再合成维度分并再次归一化；总分=五维加权平均。Economics 30% + Human Capital 25% + Quality of Life 25% + Environment 10% + Governance 10%。治理四指标为国家层面，同国城市同分。",
            "n_indicators": 27,
            "indicators": (
                "Economics(6): GDP size; GDP growth; economic stability; GDP per person; employment growth; economic diversity. "
                "Human Capital(6): population growth; age profile; universities; corporate headquarters; educational attainment; foreign-born population. "
                "Quality of Life(6): income equality; income per person; housing expenditure; life expectancy; crime rate; recreation & cultural sites. "
                "Environment(5): air quality; emissions intensity; natural disasters; temperature anomalies; rainfall anomalies. "
                "Governance(4, national): institutions; political stability; business environment; civil liberties."
            ),
            "source": "Oxford Economics Global Cities Index 2025 (user PDF OEGCI2025)",
            "source_url": "https://www.oxfordeconomics.com/global-cities-index",
            "notes": "附录给出的是1–1000名次及五维名次，不是0–100原始分。纽约总分标尺为100.0。",
        })
    write_csv(OUT / "04_oxford_economics_gci_2025_50cities.csv", list(o_rows[0].keys()), o_rows)

    # coverage check
    print("GaWC missing", [c for c in CITIES if GAWC_ALIAS.get(c, c) not in gawc_lookup])
    print("Kearney GCI 2024 missing", [c for c in CITIES if c not in KGI_2024])
    print("GCIM missing", [c for c in CITIES if c not in GCIM])
    print("OEGCI missing", [c for c in CITIES if c not in oegci])


if __name__ == "__main__":
    import sys
    if "--kearney-2025-only" in sys.argv:
        write_kearney_2025_csv()
    else:
        main()
