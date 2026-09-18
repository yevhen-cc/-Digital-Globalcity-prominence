# -*- coding: utf-8 -*-
"""Name unit-clusters as one modifier + urban object phrase.

Reads ALL representative units. Prefers copying a cluster phrase over
inventing an abstract theme. K is whatever HDBSCAN produced.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

sys.path.insert(0, str(SRC_DIR / "pipeline"))

from llm_settings import load_cfg, parse_json, resolve_openai_settings  # noqa: E402

GENERIC_LABEL = {
    "cultural heritage", "urban experiences", "diverse urban", "historic urban",
    "nature and urban", "international cultural", "vibrant city", "beautiful city",
}


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def looks_modobj(s: str) -> bool:
    w = tokens(s)
    if not (2 <= len(w) <= 4):
        return False
    if s.strip().lower() in GENERIC_LABEL:
        return False
    return True


def pick_from_units(units: list[str]) -> str:
    for u in units:
        if looks_modobj(u):
            return " ".join(w.capitalize() if i == 0 or w not in {"and", "of", "the"} else w
                            for i, w in enumerate(u.split()))
    if units:
        return units[0].title()
    return "Unnamed Urban Object"


def title_phrase(u: str) -> str:
    return " ".join(
        w.capitalize() if i == 0 or w not in {"and", "of", "the"} else w
        for i, w in enumerate(u.split())
    )


def pick_distinctive(units: list[str], other_top: set[str], distinctive: list[str] | None = None) -> str:
    """Prefer a phrase unique to this cluster among other clusters' top units."""
    ordered: list[str] = []
    for u in distinctive or []:
        if u and u not in ordered:
            ordered.append(u)
    for u in units:
        if u and u not in ordered:
            ordered.append(u)
    # 1) distinctive and not in others' top-20
    for u in ordered:
        if looks_modobj(u) and u.lower() not in other_top:
            return title_phrase(u)
    # 2) any modobj in ordered
    for u in ordered:
        if looks_modobj(u):
            return title_phrase(u)
    return pick_from_units(units)


SYSTEM = """You name city-impression topic clusters.

Each cluster is a bag of adj+noun impression units (already modifier + object).

HARD RULES:
1. Output ONE label per topic: 2 to 4 English words.
2. Form MUST be: descriptive modifier + urban object
   (examples of GOOD form: Narrow Streets, Grand Bazaar, Imperial Palace,
   Street Food, Royal Botanic Gardens, Historic Trams).
3. Prefer copying or lightly compressing a phrase FROM the unit list.
   Do not invent abstract slogans (Cultural Heritage, Urban Experiences,
   Diverse Communities, Culinary Fusion).
4. Labels across topics must be distinct.
5. Read ALL listed units, not just the first two.
6. JSON only, no markdown.

OUTPUT:
{"topics": [{"topic_id": <int>, "label": "<2-4 words>", "source_unit": "<unit you used>"}]}
"""


def chat(messages, model, base_url, api_key, temperature) -> str:
    import urllib.request
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def page_multilabel(occ_path: Path) -> dict:
    by_page: dict[str, set[int]] = defaultdict(set)
    n_occ = 0
    with occ_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            n_occ += 1
            tid = int(o.get("topic_id", -1))
            if tid < 0:
                continue
            pid = o.get("page_id") or ""
            if pid:
                by_page[pid].add(tid)
    counts = Counter(len(s) for s in by_page.values())
    n_pages = len(by_page)
    n_multi = sum(1 for n in counts if n >= 2 for _ in range(counts[n]))
    # counts is n_topics -> n_pages
    n_multi = sum(v for k, v in counts.items() if k >= 2)
    mean_t = (sum(k * v for k, v in counts.items()) / n_pages) if n_pages else 0
    return {
        "n_pages_with_topic": n_pages,
        "n_occurrences": n_occ,
        "share_pages_multi_topic": round(n_multi / n_pages, 4) if n_pages else 0,
        "mean_topics_per_page": round(mean_t, 3),
        "pages_by_n_topics": {str(k): int(v) for k, v in sorted(counts.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--config", type=Path, default=CONFIGS_DIR / "downstream.yaml")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    topics = json.loads((args.run_dir / "topics.json").read_text(encoding="utf-8"))
    recs = [t for t in topics if int(t["topic_id"]) >= 0]
    records = []
    for t in recs:
        units = [x["unit"] for x in (t.get("representative_keywords") or [])]
        if not units:
            units = [x["unit"] for x in (t.get("top_units_by_freq") or [])]
        records.append(
            {
                "topic_id": int(t["topic_id"]),
                "n_occurrences": t.get("n_occurrences"),
                "n_unique_units": t.get("n_unique_units"),
                "units": units,
                "distinctive": list(t.get("distinctive_head") or []),
            }
        )

    # other clusters' top units (for offline distinctive pick)
    top_by_tid = {r["topic_id"]: {u.lower() for u in r["units"][:20]} for r in records}

    labels: dict[int, str] = {}
    method = "offline_distinctive"
    if not args.offline:
        try:
            cfg = load_cfg(args.config)
            api_key, base_url, model = resolve_openai_settings(cfg.get("merge", {}))
            if api_key:
                # batch to avoid timeout (was failing with all-at-once)
                batch_size = 15
                got: dict[int, str] = {}
                for i in range(0, len(records), batch_size):
                    chunk = records[i : i + batch_size]
                    lines = []
                    for r in chunk:
                        lines.append(
                            f"topic_id={r['topic_id']} n={r['n_occurrences']} "
                            f"ALL_UNITS: {', '.join(r['units'])}"
                        )
                    content = chat(
                        [
                            {"role": "system", "content": SYSTEM},
                            {"role": "user", "content": "Name every topic.\n" + "\n".join(lines)},
                        ],
                        model,
                        base_url,
                        api_key,
                        0.2,
                    )
                    obj = parse_json(content)
                    for item in obj.get("topics") or []:
                        lab = str(item.get("label") or "").strip()
                        if looks_modobj(lab):
                            got[int(item["topic_id"])] = lab
                    print(f"LLM batch {i // batch_size + 1}: got {len(got)}/{len(records)}", flush=True)
                if len(got) == len(records):
                    labels = got
                    method = "llm_batched"
                elif got:
                    labels = got
                    method = "llm_partial_plus_offline"
            else:
                print(
                    "No OPENAI_API_KEY in the environment or .env; naming topics offline. "
                    "Copy .env.example to .env and set your own key to use an LLM.",
                    flush=True,
                )
        except Exception as exc:
            print(f"LLM naming skipped: {exc}")

    for r in records:
        tid = r["topic_id"]
        if tid in labels:
            continue
        others = set()
        for oid, tops in top_by_tid.items():
            if oid != tid:
                others |= tops
        labels[tid] = pick_distinctive(r["units"], others, r.get("distinctive"))

    if method.startswith("llm_partial"):
        method = "llm_partial_plus_offline_distinctive"
    elif method == "offline_distinctive" and not args.offline:
        pass
    elif args.offline:
        method = "offline_distinctive"

    # uniqueness: if collide, append next unit token
    seen: dict[str, int] = {}
    for r in records:
        tid = r["topic_id"]
        lab = labels[tid]
        key = lab.lower()
        if key in seen:
            extra = r["units"][1] if len(r["units"]) > 1 else f"cluster {tid}"
            labels[tid] = f"{lab} {extra.split()[-1].title()}"
        seen[labels[tid].lower()] = tid

    out_csv = args.run_dir / "topics_named_modobj.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["topic_id", "label", "n_occurrences", "n_unique_units", "units"],
        )
        w.writeheader()
        for r in sorted(records, key=lambda x: -int(x["n_occurrences"] or 0)):
            w.writerow(
                {
                    "topic_id": r["topic_id"],
                    "label": labels[r["topic_id"]],
                    "n_occurrences": r["n_occurrences"],
                    "n_unique_units": r["n_unique_units"],
                    "units": ", ".join(r["units"][:12]),
                }
            )

    occ = args.run_dir / "occurrence_topics.jsonl"
    page_stats = page_multilabel(occ) if occ.exists() else {}
    report = {
        "method": method,
        "n_topics": len(records),
        "page_multilabel": page_stats,
        "labels": [
            {"topic_id": r["topic_id"], "label": labels[r["topic_id"]], "head_units": r["units"][:6]}
            for r in sorted(records, key=lambda x: -int(x["n_occurrences"] or 0))
        ],
    }
    (args.run_dir / "naming_modobj_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"method={method} n_topics={len(records)} wrote {out_csv}")
    if page_stats:
        print(
            f"pages={page_stats['n_pages_with_topic']} "
            f"multi={page_stats['share_pages_multi_topic']} "
            f"mean_topics/page={page_stats['mean_topics_per_page']}"
        )
    for r in sorted(records, key=lambda x: -int(x["n_occurrences"] or 0))[:25]:
        print(f"T{r['topic_id']:02d}  {labels[r['topic_id']]:32s}  n={r['n_occurrences']}  | {', '.join(r['units'][:4])}")


if __name__ == "__main__":
    main()
