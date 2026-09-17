# -*- coding: utf-8 -*-
"""Contrastive re-naming of the 37 merged topics.

Sends ALL 20 c-TF-IDF keywords per source cluster (expanded for merged
lineage). Writes topics_merged_distinctive.csv — does not overwrite
topics_merged.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

PIPE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from merge_topics_llm import load_cfg, parse_json, resolve_openai_settings  # noqa: E402

RUN = PIPE / "output" / "pipeline" / "runs" / "down_v2"
CTF_JSON = (
    PIPE
    / "output"
    / "topic_repr_unit_ctfidf"
    / "runs"
    / "best_mcs65_eom_unit_ctfidf"
    / "topics.json"
)
CITY_CSV = PIPE.parent / "research" / "reports" / "k37-process-appendix" / "A2b_city_concentration.csv"
MERGED = RUN / "02_merged" / "topics_merged.csv"
LINEAGE = RUN / "02_merged" / "topic_lineage.json"

GENERIC = {
    "public transport",
    "public transportation",
    "public transit",
    "street art",
    "street food",
    "panoramic views",
    "panoramic view",
    "stunning views",
    "art galleries",
    "art gallery",
    "art museum",
    "art museums",
    "cultural heritage",
    "modern architecture",
    "contemporary art",
    "international airport",
    "historic center",
    "historic centre",
    "green spaces",
    "shopping mall",
    "iconic landmarks",
    "iconic sights",
    "iconic landmark",
    "cultural capital",
}

STOP = {
    "and", "the", "of", "in", "a", "an", "to", "for", "with", "on",
    "city", "cities", "urban", "cultural", "international",
    "tower", "bridge", "palace", "museum", "market", "street", "royal",
    "grand", "garden", "downtown", "public", "harbor", "harbour",
    "park", "station", "art", "skyline", "festival", "historic",
    "traditional", "modern", "centre", "center",
}

BANNED_EXACT = {
    "diverse urban experiences",
    "cultural heritage and festivals",
    "cultural and architectural heritage",
    "historic urban landscapes",
    "cultural experiences and delicacies",
    "cultural diversity in art",
    "nature and urban life",
    "diverse urban communities",
    "international cultural hubs",
    "international urban connectivity",
    "international travel dynamics",
    "vibrant street food scene",
    "culinary experiences in cities",
    "public green spaces",
    "green urban spaces",
    "smart transportation solutions",
    "traditional cultural experiences",
    "royal heritage and culture",
    "royal museums and culture",
    "travel and cultural experiences",
}

GENERIC_NAME_POOL = {
    "cultural", "heritage", "urban", "experiences", "experience", "diverse",
    "international", "historic", "landscapes", "landscape", "communities",
    "community", "fusion", "dynamics", "scenes", "scene", "life", "culture",
    "centers", "centre", "hubs", "hub", "vibrant", "traditional", "modern",
    "public", "spaces", "space",
}

SYSTEM = """You name city-impression topics from their FULL c-TF-IDF keyword lists.

Each topic is a document cluster (often one city's web pages). Your label must
be checkable against THIS topic's distinctive keywords, not a reusable slogan.

HARD RULES:
1. Read ALL keywords. Prefer DISTINCTIVE keywords over shared boilerplate
   (public transport, street food, panoramic views, cultural heritage, …).
2. 3-8 English words, Title Case, no underscores, no topic ids.
3. Do NOT concatenate a keyword list. Summarize the distinctive motif.
4. If distinctive keywords name a place, landmark, institution, cuisine, or
   building type, you MAY use that token (Manhattan, Grand Bazaar, Tower Bridge,
   Petronas, Imperial Palace, Grand Central).
5. Do NOT invent cities/landmarks absent from the keywords.
6. Do NOT write empty buckets: Cultural Heritage, Urban Experiences,
   Diverse Urban …, International Cultural …, Historic Urban Landscapes,
   Nature and Urban Life, Culinary Experiences in Cities.
7. Labels across the whole set MUST be mutually distinct. No two topics may
   share the same two content words.
8. Merged topics that mix several source clusters: name the SHARED distinctive
   motif honestly (e.g. historic cores / palaces / old towns). Do not pretend
   it is one city's unique scene, and do not collapse it to "Cultural Heritage".
9. Ignore the old_label and domain_tag if they conflict with the keywords.
10. Output one JSON object, no markdown.

OUTPUT:
{
  "topics": [
    {
      "topic_id": <int>,
      "label": "<3-8 English words>",
      "anchor_keywords": ["<kw from the distinctive list>", "..."]
    }
  ]
}
Return exactly one entry per input topic_id.
"""


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def content_words(label: str) -> set[str]:
    return {t for t in tokenize(label) if t not in STOP and len(t) >= 3}


def load_ctfidf(path: Path) -> dict[int, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, list[str]] = {}
    for t in data:
        tid = int(t["topic_id"])
        kws: list[str] = []
        for item in t.get("representative_keywords") or []:
            u = str(item.get("unit") or "").strip()
            if u:
                kws.append(u)
        out[tid] = kws[:20]
    return out


def load_city_stats(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tid = int(r["bertopic_id"])
            rows[tid] = {
                "top_city": r["top_city"],
                "share": float(r["top_city_share"]),
                "n_docs": int(r["n_docs"]),
                "n_cities": int(r["n_cities"]),
            }
    return rows


def distinctive_map(topic_kws: dict[int, list[str]]) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for tid, kws in topic_kws.items():
        others: set[str] = set()
        for oid, okws in topic_kws.items():
            if oid == tid:
                continue
            others.update(x.lower() for x in okws)
        out[tid] = [
            k for k in kws
            if k.lower() not in others and k.lower() not in GENERIC
        ]
    return out


def boilerplate_of(kws: list[str]) -> list[str]:
    return [k for k in kws if k.lower() in GENERIC]


def too_generic(label: str) -> bool:
    low = label.strip().lower()
    if low in BANNED_EXACT:
        return True
    cw = content_words(label)
    return (not cw) or cw <= GENERIC_NAME_POOL


def is_grounded(label: str, distinctive: list[str], all_kws: list[str]) -> bool:
    lab = " ".join(tokenize(label))
    pool = distinctive or [k for k in all_kws if k.lower() not in GENERIC] or all_kws
    for kw in pool:
        parts = [t for t in tokenize(kw) if t not in STOP and len(t) >= 4]
        if any(p in lab for p in parts):
            return True
    return False


def colliding(labels: dict[int, str]) -> list[tuple[int, int, str]]:
    hits: list[tuple[int, int, str]] = []
    ids = sorted(labels)
    for i, a in enumerate(ids):
        wa = content_words(labels[a])
        for b in ids[i + 1 :]:
            wb = content_words(labels[b])
            inter = wa & wb
            if len(inter) >= 2:
                hits.append((a, b, " ".join(sorted(inter))))
    counts = Counter(v.strip().lower() for v in labels.values())
    for lab, n in counts.items():
        if n <= 1:
            continue
        dup = [i for i, v in labels.items() if v.strip().lower() == lab]
        for x, y in zip(dup, dup[1:]):
            hits.append((x, y, f"exact:{lab}"))
    return hits


SPAM_RE = re.compile(
    r"pep boys|caribbean|panama|digital limited|websites|that will|"
    r"overhead perspective|blurred intersection|utc offset|star rating|"
    r"space station|search tool|public service series|unique forms|"
    r"european tour|south america|known$|such$"
)

FAMILIES = [
    ("imperial", "Imperial"),
    ("palace", "Palaces"),
    ("cathedral", "Cathedrals"),
    ("colonial", "Colonial Cores"),
    ("jewish", "Historic Quarters"),
    ("bazaar", "Bazaars"),
    ("mosque", "Mosques"),
    ("bridge", "Bridges"),
    ("harbour", "Harbour"),
    ("harbor", "Harbour"),
    ("thermal", "Thermal Baths"),
    ("sauna", "Saunas"),
    ("tram", "Historic Trams"),
    ("manhattan", "Manhattan"),
    ("petronas", "Petronas"),
    ("eiffel", "Eiffel Tower"),
    ("bazaar", "Bazaars"),
]


def _is_spam(kw: str) -> bool:
    low = kw.lower()
    if low in GENERIC or SPAM_RE.search(low):
        return True
    return len(kw.split()) > 5


def _title(s: str) -> str:
    small = {"and", "of", "the", "in", "to"}
    parts = []
    for i, w in enumerate(s.replace("-", " ").split()):
        wl = w.lower()
        if i > 0 and wl in small:
            parts.append(wl)
        else:
            parts.append(w[:1].upper() + w[1:] if w else w)
    return " ".join(parts)


def _shorten_kw(kw: str) -> str:
    drop = {"iconic", "famous", "beautiful", "stunning", "historic", "international"}
    words = [w for w in kw.split() if w.lower() not in drop]
    if len(words) >= 4:
        words = words[:3]
    return _title(" ".join(words) if words else kw)


BOOST = {
    "bridge", "palace", "museum", "mosque", "bazaar", "manhattan", "station",
    "garden", "tower", "ferry", "sauna", "cathedral", "tram", "harbour",
    "harbor", "petronas", "eiffel", "colosseum", "skyline", "festival",
    "market", "exchange", "bazaar", "apartment", "forum", "baths", "fado",
    "opera", "arcade", "mosque", "peninsula", "tram", "duchy", "place",
}
PENALIZE = {
    "atmosphere", "collection", "diverse", "cities", "property", "places",
    "organizations", "destinations", "airlines", "works", "field", "lung",
    "scot", "authorities", "authority", "offsets", "series", "tool",
}


def _score_kw(kw: str) -> int:
    toks = tokenize(kw)
    s = 0
    n = len(kw.split())
    if 2 <= n <= 4:
        s += 2
    elif n == 1:
        s -= 1
    if any(t in BOOST for t in toks):
        s += 5
    if any(t in {"manhattan", "petronas", "bazaar", "fado", "eiffel"} for t in toks):
        s += 3
    if any(t in PENALIZE for t in toks):
        s -= 4
    return s


def _norm_key(kw: str) -> tuple[str, ...]:
    toks = ["harbour" if t == "harbor" else t for t in tokenize(kw)]
    return tuple(sorted(set(toks)))


def _too_close(a: str, b: str) -> bool:
    ka, kb = set(_norm_key(a)), set(_norm_key(b))
    if not ka or not kb:
        return False
    return len(ka & kb) / len(ka | kb) >= 0.5


def _anchors(rec: dict, n: int = 4) -> list[str]:
    scored: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for rank, k in enumerate(rec["distinctive"] + rec["all_keywords"]):
        if _is_spam(k):
            continue
        kl = k.lower()
        if kl in seen:
            continue
        seen.add(kl)
        scored.append((-_score_kw(k), rank, k))
    scored.sort()
    out: list[str] = []
    for _, _, k in scored:
        if any(_too_close(k, prev) for prev in out):
            continue
        out.append(k)
        if len(out) >= n + 4:
            break
    return out


def _family_label(rec: dict) -> str | None:
    if rec["n_sources"] < 3:
        return None
    blob = " ".join(rec["distinctive"]).lower()
    hits = []
    used = set()
    for key, name in FAMILIES:
        if key in blob and name not in used:
            hits.append(name)
            used.add(name)
        if len(hits) >= 3:
            break
    if len(hits) < 2:
        return None
    if len(hits) == 2:
        return f"{hits[0]} And {hits[1]}"
    return f"{hits[0]} {hits[1]} And {hits[2]}"


def offline_labels(records: list[dict]) -> dict[int, str]:
    """Keyword-grounded names when the LLM API is unreachable."""
    got: dict[int, str] = {}
    for rec in records:
        fam = _family_label(rec)
        if fam and 3 <= len(fam.split()) <= 8 and not too_generic(fam):
            cand = fam
        else:
            anch = _anchors(rec, 3)
            if not anch:
                cand = "Mixed Local Impression Motifs"
            elif len(anch) == 1:
                extra = _shorten_kw(anch[0])
                cand = f"{extra} Local Motifs" if len(extra.split()) < 3 else extra
            else:
                cand = f"{_shorten_kw(anch[0])} And {_shorten_kw(anch[1])}"
            if len(cand.split()) < 3 and len(anch) >= 3:
                cand = f"{cand} And {_shorten_kw(anch[2])}"
        # uniqueness
        base = cand
        extra_i = 2
        anch = _anchors(rec, 6)
        while True:
            clash = any(
                content_words(cand) & content_words(lab) and tid != rec["topic_id"]
                and len(content_words(cand) & content_words(lab)) >= 2
                for tid, lab in got.items()
            )
            exact = cand.strip().lower() in {v.strip().lower() for v in got.values()}
            grounded_ok = is_grounded(cand, rec["distinctive"], rec["all_keywords"])
            generic_ok = not too_generic(cand)
            n_ok = 3 <= len(cand.split()) <= 8
            if grounded_ok and generic_ok and n_ok and not clash and not exact:
                break
            if extra_i < len(anch):
                cand = f"{base} And {_shorten_kw(anch[extra_i])}"
                extra_i += 1
                words = cand.split()
                if len(words) > 8:
                    cand = " ".join(words[:8])
            else:
                tok = next((t for t in tokenize(" ".join(anch)) if t not in STOP and len(t) >= 5), f"t{rec['topic_id']}")
                cand = f"{_shorten_kw(anch[0])} {_title(tok)} Motif"
                if len(cand.split()) > 8:
                    cand = " ".join(cand.split()[:8])
                break
        got[rec["topic_id"]] = " ".join(cand.split())
    return got


def normalize_label(raw: str) -> str:
    label = re.sub(r"[_]+", " ", str(raw or "")).strip()
    label = re.sub(r"^\d+\s*[-:]?\s*", "", label).strip()
    label = re.sub(r"\s+", " ", label)
    words = [w for w in label.split(" ") if w]
    if not (3 <= len(words) <= 8):
        raise ValueError(f"label must be 3-8 words: {raw!r}")
    if re.match(r"^\d+_", label) or label.count("_") >= 2:
        raise ValueError(f"keyword-join label: {raw!r}")
    return " ".join(words)


def format_user(records: list[dict], feedback: str = "") -> str:
    lines = [
        "Name EVERY topic below. Use distinctive keywords; avoid boilerplate.",
        "cluster_provenance is a diagnostic (dominant city of source docs).",
        "Do not copy the city name into the label unless that name (or a",
        "landmark of that city) already appears in the keywords.",
        "",
    ]
    for rec in records:
        lines.append(f"=== topic_id={rec['topic_id']}  old_label={rec['old_label']!r} ===")
        lines.append(
            f"merged_from {rec['n_sources']} source cluster(s); "
            f"domain_tag_old={rec['domain']}"
        )
        if rec["n_sources"] == 1:
            src = rec["sources"][0]
            lines.append(
                f"cluster_provenance: {src['top_city']} "
                f"({src['share']:.0%} of {src['n_docs']} docs)"
            )
            lines.append("ALL keywords (c-TF-IDF rank 1–20): " + ", ".join(src["keywords"]))
        else:
            lines.append("This is a MERGED topic. Keywords by source cluster:")
            for src in rec["sources"]:
                lines.append(
                    f"  - source_bertopic={src['bertopic_id']} | "
                    f"{src['top_city']} ({src['share']:.0%}, n={src['n_docs']}): "
                    + ", ".join(src["keywords"])
                )
        dist = rec["distinctive"]
        lines.append(
            "DISTINCTIVE (not in other topics' top-20, not boilerplate): "
            + (", ".join(dist) if dist else "(none — use least-shared keywords)")
        )
        if rec["boilerplate"]:
            lines.append(
                "BOILERPLATE (do not name from these alone): "
                + ", ".join(rec["boilerplate"])
            )
        lines.append("")
    if feedback:
        lines.append("Previous output rejected:")
        lines.append(feedback)
        lines.append("Fix only the failing labels; keep the rest; return full JSON.")
    return "\n".join(lines)


def check_labels(obj: dict, records: list[dict]) -> dict[int, str]:
    arr = obj.get("topics")
    if not isinstance(arr, list):
        raise ValueError("topics must be an array")
    by_id = {int(r["topic_id"]): r for r in records}
    got: dict[int, str] = {}
    problems: list[str] = []
    for item in arr:
        tid = int(item["topic_id"])
        if tid not in by_id:
            continue
        try:
            lab = normalize_label(item.get("label"))
        except ValueError as e:
            problems.append(str(e))
            continue
        rec = by_id[tid]
        if too_generic(lab):
            problems.append(f"T{tid} too generic: {lab!r}")
            continue
        if not is_grounded(lab, rec["distinctive"], rec["all_keywords"]):
            problems.append(
                f"T{tid} {lab!r} not grounded in distinctive keywords "
                f"{rec['distinctive'][:8]}"
            )
            continue
        got[tid] = lab
    missing = [r["topic_id"] for r in records if r["topic_id"] not in got]
    if missing:
        problems.append(f"missing/invalid topic_ids={missing}")
    if problems:
        raise ValueError("; ".join(problems[:12]))
    hits = colliding(got)
    if hits:
        raise ValueError(
            "colliding labels: "
            + "; ".join(f"T{a}/T{b} share {w}" for a, b, w in hits[:8])
        )
    return got


def chat_json(
    messages: list[dict],
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
) -> str:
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
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def write_keyword_table(path: Path, records: list[dict]) -> None:
    rows = []
    for rec in records:
        for src in rec["sources"]:
            for rank, kw in enumerate(src["keywords"], 1):
                rows.append(
                    {
                        "merged_topic_id": rec["topic_id"],
                        "old_label": rec["old_label"],
                        "source_bertopic_id": src["bertopic_id"],
                        "source_top_city": src["top_city"],
                        "source_top_city_share": src["share"],
                        "kw_rank": rank,
                        "keyword": kw,
                        "is_boilerplate": kw.lower() in GENERIC,
                        "is_distinctive": kw in rec["distinctive"],
                    }
                )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=PIPE / "configs" / "downstream.yaml")
    ap.add_argument("--dry-run", action="store_true", help="write keyword table only")
    ap.add_argument("--offline", action="store_true", help="skip LLM; name from distinctive keywords")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_cfg(args.config)
    ctf = load_ctfidf(CTF_JSON)
    city = load_city_stats(CITY_CSV)
    lineage = {
        int(k): [int(x) for x in v]
        for k, v in json.loads(LINEAGE.read_text(encoding="utf-8")).items()
    }

    with MERGED.open(encoding="utf-8-sig", newline="") as f:
        merged_rows = list(csv.DictReader(f))

    records: list[dict] = []
    topic_kws: dict[int, list[str]] = {}
    for row in merged_rows:
        tid = int(row["topic_id"])
        sources = []
        all_kws: list[str] = []
        seen: set[str] = set()
        for sid in lineage.get(tid, [tid]):
            kws = ctf.get(sid, [])
            st = city.get(
                sid,
                {"top_city": "?", "share": 0.0, "n_docs": 0, "n_cities": 0},
            )
            sources.append(
                {
                    "bertopic_id": sid,
                    "top_city": st["top_city"],
                    "share": st["share"],
                    "n_docs": st["n_docs"],
                    "keywords": kws,
                }
            )
            for k in kws:
                kl = k.lower()
                if kl not in seen:
                    seen.add(kl)
                    all_kws.append(k)
        topic_kws[tid] = all_kws
        records.append(
            {
                "topic_id": tid,
                "old_label": row["label"],
                "domain": row.get("domain", ""),
                "n_sources": len(sources),
                "sources": sources,
                "all_keywords": all_kws,
                "row": row,
            }
        )

    dist = distinctive_map(topic_kws)
    for rec in records:
        rec["distinctive"] = dist[rec["topic_id"]]
        rec["boilerplate"] = boilerplate_of(rec["all_keywords"])

    out_dir = RUN / "02_merged"
    kw_path = out_dir / "topic_keywords_full.csv"
    write_keyword_table(kw_path, records)
    preview = {
        "n_topics": len(records),
        "records": [
            {
                "topic_id": r["topic_id"],
                "old_label": r["old_label"],
                "n_sources": r["n_sources"],
                "n_keywords": len(r["all_keywords"]),
                "n_distinctive": len(r["distinctive"]),
                "distinctive": r["distinctive"],
                "source_cities": [s["top_city"] for s in r["sources"]],
            }
            for r in records
        ],
    }
    (out_dir / "rename_distinctive_prompt.json").write_text(
        json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {kw_path}  rows={sum(len(r['sources'])*20 for r in records)}")
    t33 = next(r for r in records if r["topic_id"] == 33)
    print(
        f"T33 old={t33['old_label']!r} city={t33['sources'][0]['top_city']} "
        f"n_kw={len(t33['all_keywords'])} distinctive={t33['distinctive'][:6]}"
    )
    if args.dry_run:
        return

    api_key, base_url, model = resolve_openai_settings(cfg.get("merge", {}))
    temperature = float(cfg.get("merge", {}).get("temperature", 0.2))
    labels: dict[int, str] = {}
    method = "llm"
    last_err = None
    if not args.offline and api_key:
        user = format_user(records)
        try:
            content = chat_json(
                [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user},
                ],
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
            )
            labels = check_labels(parse_json(content), records)
        except Exception as exc:
            last_err = str(exc)
            print(f"LLM naming failed ({last_err}); falling back to keyword-grounded names")
            labels = {}
    if not labels:
        method = "offline_distinctive"
        labels = offline_labels(records)
        print(f"offline naming method={method}")

    out_csv = out_dir / "topics_merged_distinctive.csv"
    fieldnames = list(merged_rows[0].keys())
    for col in ("label_old", "n_keywords_shown", "n_distinctive", "distinctive_keywords"):
        if col not in fieldnames:
            fieldnames.append(col)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for rec in records:
            row = dict(rec["row"])
            row["label_old"] = rec["old_label"]
            row["label"] = labels[rec["topic_id"]]
            row["n_keywords_shown"] = len(rec["all_keywords"])
            row["n_distinctive"] = len(rec["distinctive"])
            row["distinctive_keywords"] = ", ".join(rec["distinctive"][:15])
            ordered = rec["distinctive"] + [
                k for k in rec["all_keywords"] if k not in rec["distinctive"]
            ]
            row["top_keywords"] = ", ".join(ordered[:12])
            for i in range(1, 11):
                row[f"kw_{i}"] = ordered[i - 1] if i <= len(ordered) else ""
            w.writerow(row)

    report = {
        "model": model,
        "n_topics": len(labels),
        "output": str(out_csv),
        "keywords_table": str(kw_path),
        "labels": [
            {
                "topic_id": rec["topic_id"],
                "old": rec["old_label"],
                "new": labels[rec["topic_id"]],
                "n_sources": rec["n_sources"],
                "source_cities": [s["top_city"] for s in rec["sources"]],
                "distinctive_head": rec["distinctive"][:8],
            }
            for rec in records
        ],
    }
    (out_dir / "rename_distinctive_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {out_csv}")
    for rec in records:
        print(f"T{rec['topic_id']:02d}  {rec['old_label']!s:42s} → {labels[rec['topic_id']]}")


if __name__ == "__main__":
    main()
