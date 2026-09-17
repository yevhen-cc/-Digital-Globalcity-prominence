# -*- coding: utf-8 -*-
"""Cross-check the 50-city model CSVs against source extracts."""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(r"e:\code\cyy\OnlineCityWorld")
RAW = ROOT / "research" / "survey" / "raw"
OUT = ROOT / "research" / "survey" / "model_scores_50cities"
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
ALIAS = {
    "Sao Paulo": "São Paulo",
    "São Paulo": "São Paulo",
    "Washington, D.C.": "Washington",
    "Hong Kong SAR, China": "Hong Kong",
}


def load_csv(name: str) -> dict[str, dict]:
    rows = {}
    with (OUT / name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows[row["city"]] = row
    return rows


def ints(lines):
    out = []
    for ln in lines:
        s = ln.strip().replace("—", "").replace("–", "")
        if re.fullmatch(r"[+-]?\d+", s):
            out.append(int(s))
        elif s in {"—", "-", "–", ""}:
            out.append(None)
    return out


def parse_kearney_block(text: str, start_marker: str, n_expected: int | None = None):
    i = text.find(start_marker)
    if i < 0:
        raise SystemExit(f"marker not found: {start_marker}")
    chunk = text[i:]
    # cut at next Appendix if present later
    nxt = chunk.find("\nAppendix ", 20)
    if nxt > 0:
        chunk = chunk[:nxt]
    lines = [ln.strip() for ln in chunk.splitlines()]
    # skip header lines
    names = []
    nums_start = None
    for idx, ln in enumerate(lines[1:], start=1):
        if ln in {"1"} and names:
            nums_start = idx
            break
        if not ln or ln.startswith("Appendix") or ln.startswith("City 2024") or ln.startswith("Rank") or ln.startswith("2023"):
            continue
        if re.fullmatch(r"[+-]?\d+", ln) or ln in {"—", "–"}:
            nums_start = idx
            break
        if re.search(r"[A-Za-zÀ-ÿ]", ln) and "ranking" not in ln.lower() and "Δ" not in ln:
            names.append(ln.replace("\xa0", " ").strip())
    num_lines = lines[nums_start:]
    nums = []
    for ln in num_lines:
        s = ln.strip().replace("\xa0", " ")
        if s in {"—", "–", "-"}:
            nums.append(None)
            continue
        if re.fullmatch(r"[+-]?\d+", s):
            nums.append(int(s))
    n = len(names)
    return names, nums, n


def parse_gci():
    text = (RAW / "kearney_2024_report.txt").read_text(encoding="utf-8")
    names1, nums1, n1 = parse_kearney_block(text, "Appendix C Full 2024 Global Cities Index ranking (1/2)")
    names2, nums2, n2 = parse_kearney_block(text, "Appendix C Full 2024 Global Cities Index ranking (2/2)")
    # page 2 has two city groups: 40 then 36, with number blocks between
    # The parser may have concatenated both name groups if '1' appears after first group.
    return {
        "p1_names": names1,
        "p1_n": n1,
        "p1_nnums": len(nums1),
        "p1_first_nums": nums1[:15],
        "p2_names_head": names2[:45],
        "p2_n": n2,
        "p2_nnums": len(nums2),
        "p2_first_nums": nums2[:15],
        "p2_names_tail": names2[-40:],
    }


def parse_oegci_all():
    text = (RAW / "OEGCI2025.txt").read_text(encoding="utf-8", errors="replace")
    chunk = text[text.find("1,000 GLOBAL CITIES RANKINGS", 400000):]
    pat = re.compile(
        r"^\s*(?:\d+[–-]\d+\s+)?(\d+)\s+(.+?)\s{2,}(.+?)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$"
    )
    out = {}
    for line in chunk.splitlines():
        m = pat.match(line)
        if not m:
            continue
        city = re.sub(r"\s+", " ", m.group(2)).strip()
        out[city] = {
            "overall_rank": int(m.group(1)),
            "economics_rank": int(m.group(4)),
            "human_capital_rank": int(m.group(5)),
            "quality_of_life_rank": int(m.group(6)),
            "environment_rank": int(m.group(7)),
            "governance_rank": int(m.group(8)),
        }
    return out


def main():
    print("=== Kearney appendix structure ===")
    info = parse_gci()
    for k, v in info.items():
        print(k, v if not isinstance(v, list) else (len(v), v[:8], "...", v[-4:] if len(v) > 8 else v))

    print("\n=== OEGCI vs CSV04 ===")
    oegci = parse_oegci_all()
    csv4 = load_csv("04_oxford_economics_gci_2025_50cities.csv")
    mismatches = []
    missing_src = []
    for city in CITIES:
        src = oegci.get(city)
        if src is None:
            # try loose
            for k, v in oegci.items():
                if k.lower() == city.lower():
                    src = v
                    break
        if src is None:
            missing_src.append(city)
            continue
        row = csv4[city]
        for field in ["overall_rank", "economics_rank", "human_capital_rank", "quality_of_life_rank", "environment_rank", "governance_rank"]:
            a, b = int(row[field]), src[field]
            if a != b:
                mismatches.append((city, field, a, b))
    print("oegci parsed cities", len(oegci))
    print("missing in parse", missing_src)
    print("field mismatches", len(mismatches))
    for m in mismatches[:30]:
        print(" ", m)

    print("\n=== GaWC class vs hardcoded official list in builder ===")
    # rebuild class map from builder lists by importing? duplicate check against CSV
    csv1 = load_csv("01_gawc_2024_50cities.csv")
    print("gawc rows", len(csv1), "empty class", sum(1 for c in CITIES if not csv1[c]["gawc_class"]))

    print("\n=== Kearney CSV internal consistency: 2024 rank unique, change = 2023-2024 ===")
    csv2 = load_csv("02_kearney_gci_gco_2024_50cities.csv")
    ranks = []
    for c in CITIES:
        r = csv2[c]["gci_rank_2024"]
        ranks.append(int(r))
        r23 = csv2[c]["gci_rank_2023"]
        ch = csv2[c]["gci_rank_change_vs_2023"]
        if r23 and ch not in {"", "new_in_2024"}:
            expect = int(r23) - int(r)
            if int(ch) != expect:
                print("change mismatch", c, r23, r, ch, "expect", expect)
    print("gci 2024 ranks", min(ranks), max(ranks), "unique", len(set(ranks)) == 50)

    print("\n=== Kearney 2025 vs 2024 (separate files; official rank now GCI 2025) ===")
    csv25 = load_csv("02_kearney_gci_gco_2025_50cities.csv")
    ranks25 = []
    for c in CITIES:
        r25 = int(csv25[c]["gci_rank_2025"])
        r24 = int(csv25[c]["gci_rank_2024"])
        ranks25.append(r25)
        if int(csv2[c]["gci_rank_2024"]) != r24:
            print("2024 rank mismatch between files", c, csv2[c]["gci_rank_2024"], r24)
        ch = csv25[c]["gci_rank_change_vs_2024"]
        expect = r24 - r25
        if int(ch) != expect:
            print("2025 change mismatch", c, r24, r25, ch, "expect", expect)
    print("gci 2025 ranks", min(ranks25), max(ranks25), "unique", len(set(ranks25)) == 50, "n_cities field", csv25[CITIES[0]]["gci_n_cities"])

    print("\n=== GCIM blanks ===")
    csv3 = load_csv("03_gcim_2025_50cities.csv")
    blank_rank = [c for c in CITIES if not csv3[c]["global_rank_in_top150"]]
    print("blank global_rank", len(blank_rank), blank_rank)
    print("blank rating", [c for c in CITIES if not csv3[c]["gcim_rating"]])

    # write oegci parse dump for the 50
    print("\n=== OEGCI source snapshot for 50 ===")
    for c in CITIES:
        src = oegci.get(c)
        if src:
            print(f"{c}: {src['overall_rank']}")
        else:
            print(f"{c}: MISSING")


if __name__ == "__main__":
    main()
