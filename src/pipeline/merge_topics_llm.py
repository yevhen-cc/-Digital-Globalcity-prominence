"""
Step 2: LLM iterative pairwise topic merge (clean rewrite).

Input:
  - topics_initial.csv  (from export_topics_for_llm.py)
  - document_topic_assignments.jsonl (document BERTopic)

Output under pipeline/<run>/02_merged/:
  topics_merged.csv, topic_lineage.json, bertopic_to_merged_map.json,
  document_topic_assignments_merged.jsonl, merge_history.jsonl, report.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

DEFAULT_CFG = CONFIGS_DIR / "downstream.yaml"
OUTPUT_ROOT = PIPE / "output" / "pipeline"


@dataclass
class TopicNode:
    topic_id: int
    keywords: list[str]
    label: str  # inductive theme name (human-readable)
    count: int
    original_name: str = ""  # BERTopic-style id_kw1_kw2_... (preserved)
    source_ids: set[int] = field(default_factory=set)
    source_original_names: set[str] = field(default_factory=set)

    def keyword_str(self, n: int = 20) -> str:
        return ", ".join(self.keywords[:n])

    def display_label(self) -> str:
        return self.label.strip() or self.original_name or f"topic_{self.topic_id}"


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def resolve(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    if path.as_posix().startswith("configs/"):
        return CONFIGS_DIR / path.name
    return PIPE / path


def load_dotenv_file(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.exists():
        return vals
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k:
            vals[k] = v
    return vals


def resolve_openai_settings(mcfg: dict) -> tuple[str, str, str]:
    # Priority: process env > impression_units/.env > legacy 2LLM .env
    file_vals: dict[str, str] = {}
    for p in (
        PIPE / ".env",
        PIPE.parent / "legacy" / "llm_merge" / ".env",
    ):
        file_vals.update(load_dotenv_file(p))

    def get(name: str, default: str = "") -> str:
        return os.environ.get(name) or file_vals.get(name) or default

    api_key = get("OPENAI_API_KEY")
    base_url = get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = get(
        str(mcfg.get("model_env", "OPENAI_MODEL")),
        str(mcfg.get("default_model", "gpt-4o-mini")),
    )
    return api_key, base_url, model


def looks_like_keyword_join_name(s: str) -> bool:
    s = (s or "").strip()
    if not s:
        return True
    if re.match(r"^\d+_", s):
        return True
    if s.count("_") >= 2:
        return True
    return False


def load_topics_csv(path: Path, max_kw: int = 20) -> list[TopicNode]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    nodes: list[TopicNode] = []
    for row in rows:
        tid = int(row["topic_id"])
        if tid == -1:
            continue
        kws = []
        for i in range(1, max_kw + 1):
            v = (row.get(f"kw_{i}") or "").strip()
            if v:
                kws.append(v)
        if not kws and row.get("top_keywords"):
            kws = [x.strip() for x in row["top_keywords"].split(",") if x.strip()][:max_kw]
        original = str(row.get("name") or row.get("original_name") or "").strip()
        if not original:
            original = f"{tid}_{'_'.join(kws[:4])}" if kws else f"topic_{tid}"
        label = str(row.get("label") or "").strip()
        if looks_like_keyword_join_name(label):
            label = ""
        nodes.append(
            TopicNode(
                topic_id=tid,
                keywords=kws[:max_kw],
                label=label,
                count=int(float(row.get("count") or 0)),
                original_name=original,
                source_ids={tid},
                source_original_names={original},
            )
        )
    nodes.sort(key=lambda x: x.topic_id)
    return nodes


NAMING_SYSTEM_PROMPT = """You are an expert in city-impression topic modeling.
Each topic is a bag of adj+noun impression phrases from web text about cities.

Your job: invent ONE concise inductive theme name for EACH topic.

HARD RULES:
1. Read ALL phrases. Prefer distinctive motifs over shared boilerplate
   (public transport, street food, panoramic views, cultural heritage).
2. label: 3-8 English words, Title Case, no underscores, no leading topic ids.
   Summarize — do NOT concatenate the keyword list.
3. If phrases name a place, landmark, institution, cuisine, or building type,
   you MAY use that token. Do NOT invent cities/landmarks absent from the phrases.
4. Do NOT write empty buckets such as Cultural Heritage, Urban Experiences,
   Diverse Urban …, Historic Urban Landscapes, Nature and Urban Life.
5. Labels in the same batch MUST be mutually distinct.
6. Stay abstract enough for a theme, but concrete enough that a reader can
   check the name against the phrases. Do not force multi-city abstraction
   if the phrases are place-specific.
7. Output MUST be a single JSON object, no markdown.

OUTPUT SCHEMA (strict):
{
  "topics": [
    {"topic_id": <int>, "label": "<3-8 English words>"}
  ]
}

Return exactly one entry per input topic_id.
"""

SYSTEM_PROMPT = """You are an expert in city-impression topic modeling.
Each topic already has an inductive label plus adj+noun impression phrases, and a primary domain tag.

Your job each round: choose EXACTLY ONE pair of topics that are clearly redundant AND share the SAME primary domain.

HARD RULES (must obey):
1. Never merge across domains. Especially NEVER mix these with each other:
   - transport
   - food
   - heritage
   - art
   - nature_park
   - commerce
   - urban_form
   - tourism
   - governance
2. Only merge if phrases/labels describe nearly the same city impression.
3. Prefer precise merges over broad "cultural city" buckets.
4. new_topic_label MUST be an inductive theme name (3-6 words), never a keyword join like "0_foo_bar".
5. Output MUST be a single JSON object, no markdown, no extra keys.

OUTPUT SCHEMA (strict):
{
  "merged_topic_ids": [<int>, <int>],
  "same_domain": "<domain>",
  "reason": "<one sentence>",
  "new_topic_label": "<3-6 English words inductive theme name>",
  "new_topic_representation": ["<phrase1>", "<phrase2>", "..."]  // 5 to 10 adj+noun phrases
}

Field constraints:
- merged_topic_ids: 1-based indices into the provided numbered list; two DISTINCT integers
- same_domain: must equal the shared primary domain of the two topics
- new_topic_label: 3-6 words, no underscores, no leading topic ids, not a keyword list
- new_topic_representation: 5-10 strings; each string is an impression phrase (can reuse input phrases)
"""

DOMAIN_PATTERNS: dict[str, tuple[str, ...]] = {
    "transport": (
        "transport",
        "transit",
        "airport",
        "railway",
        "station",
        "metro",
        "subway",
        "bus",
        "train",
        "airline",
        "flight",
        "harbor airport",
    ),
    "food": (
        "food",
        "cuisine",
        "culinary",
        "restaurant",
        "cafe",
        "café",
        "street food",
        "delicacy",
        "dining",
        "beer",
        "pub",
        "market food",
    ),
    "heritage": (
        "historic",
        "historical",
        "heritage",
        "ancient",
        "colonial",
        "palace",
        "cathedral",
        "temple",
        "monument",
        "ruins",
        "medieval",
        "imperial",
        "jewish quarter",
        "old town",
    ),
    "art": (
        "art",
        "museum",
        "gallery",
        "opera",
        "music scene",
        "contemporary art",
        "street art",
    ),
    "nature_park": (
        "park",
        "garden",
        "green space",
        "green spaces",
        "beach",
        "waterfront",
        "countryside",
        "outdoor",
        "lake",
        "promenade",
    ),
    "commerce": (
        "shopping",
        "mall",
        "market",
        "bazaar",
        "financial district",
        "commercial",
        "business",
    ),
    "urban_form": (
        "architecture",
        "skyscraper",
        "skyline",
        "downtown",
        "street",
        "neighborhood",
        "urban development",
        "building",
    ),
    "tourism": (
        "tourist",
        "tourism",
        "attraction",
        "destination",
        "sightseeing",
        "landmark",
        "visitor",
    ),
    "governance": (
        "municipal",
        "government",
        "public service",
        "authority",
        "policy",
        "civic",
    ),
}


def infer_domain(phrases: list[str]) -> str:
    text = " ".join(phrases).lower()
    scores: dict[str, int] = {d: 0 for d in DOMAIN_PATTERNS}
    for domain, keys in DOMAIN_PATTERNS.items():
        for k in keys:
            if k in text:
                scores[domain] += 1
    best = max(scores.values())
    if best <= 0:
        return "other"
    # if tie, prefer more specific non-urban_form domains
    cands = [d for d, s in scores.items() if s == best]
    priority = [
        "transport",
        "food",
        "heritage",
        "art",
        "nature_park",
        "commerce",
        "tourism",
        "governance",
        "urban_form",
        "other",
    ]
    for d in priority:
        if d in cands:
            return d
    return cands[0]


def normalize_theme_label(raw: str) -> str:
    label = str(raw or "").strip()
    label = re.sub(r"[_]+", " ", label)
    label = re.sub(r"^\d+\s*[-:]?\s*", "", label).strip()
    label = re.sub(r"\s+", " ", label)
    words = [w for w in label.split(" ") if w]
    if len(words) < 3 or len(words) > 8:
        raise ValueError(f"label must be 3-8 words: {raw!r}")
    if looks_like_keyword_join_name(" ".join(words)):
        raise ValueError(f"label looks like keyword-join: {raw!r}")
    # Title-ish without forcing every small word
    return " ".join(words)


def heuristic_label(keywords: list[str], domain: str) -> str:
    domain_labels = {
        "transport": "Transport And Transit Scenes",
        "food": "Food And Culinary Scenes",
        "heritage": "Historic Heritage Landmarks",
        "art": "Art Museums And Galleries",
        "nature_park": "Parks And Green Spaces",
        "commerce": "Commerce And Shopping Districts",
        "urban_form": "Urban Form And Skyline",
        "tourism": "Tourism And Visitor Attractions",
        "governance": "Governance And Civic Services",
        "other": "Mixed City Impressions",
    }
    base = domain_labels.get(domain, "Mixed City Impressions")
    # try to incorporate a distinctive noun phrase if short
    if keywords:
        head = keywords[0].strip()
        if 1 <= len(head.split()) <= 3 and infer_domain([head]) == domain:
            cand = f"{head.title()} City Scenes"
            words = cand.split()
            if 3 <= len(words) <= 6:
                return cand
    return base


def name_all_topics(
    topics: list[TopicNode],
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    max_retries: int = 3,
) -> list[TopicNode]:
    """LLM-inductive labels for every topic; keep original_name untouched."""
    need = [t for t in topics if not t.label or looks_like_keyword_join_name(t.label)]
    if not need:
        print("   all topics already have inductive labels")
        return topics

    lines = []
    for t in need:
        lines.append(
            f"- topic_id={t.topic_id}; domain={infer_domain(t.keywords)}; "
            f"phrases: {t.keyword_str()}"
        )
    user = (
        "Name each topic with an inductive theme label.\n"
        "Return ONLY JSON matching OUTPUT SCHEMA.\n\n"
        "Topics:\n" + "\n".join(lines)
    )
    last_err = None
    labels: dict[int, str] = {}
    for attempt in range(1, max_retries + 1):
        feedback = ""
        if last_err:
            feedback = f"\n\nPrevious output rejected: {last_err}\nFix and return valid JSON only."
        try:
            content = chat_completion(
                [
                    {"role": "system", "content": NAMING_SYSTEM_PROMPT},
                    {"role": "user", "content": user + feedback},
                ],
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
            )
            obj = parse_json(content)
            arr = obj.get("topics")
            if not isinstance(arr, list):
                raise ValueError("topics must be an array")
            got: dict[int, str] = {}
            for item in arr:
                tid = int(item["topic_id"])
                got[tid] = normalize_theme_label(item.get("label"))
            missing = [t.topic_id for t in need if t.topic_id not in got]
            if missing:
                raise ValueError(f"missing labels for topic_ids={missing[:10]}")
            labels = got
            break
        except Exception as exc:
            last_err = str(exc)
            print(f"      naming retry {attempt}/{max_retries}: {last_err}")
    if not labels:
        print("   naming LLM failed; using domain heuristics")
        for t in need:
            t.label = heuristic_label(t.keywords, infer_domain(t.keywords))
        return topics

    for t in topics:
        if t.topic_id in labels:
            t.label = labels[t.topic_id]
        elif not t.label:
            t.label = heuristic_label(t.keywords, infer_domain(t.keywords))
    return topics


def format_block(topics: list[TopicNode]) -> str:
    lines = []
    for i, t in enumerate(topics, 1):
        domain = infer_domain(t.keywords)
        lines.append(
            f"{i}. label={t.display_label()} | domain={domain} | "
            f"original_name={t.original_name} | phrases: {t.keyword_str()}"
        )
    return "\n".join(lines)


def chat_completion(messages: list[dict], model: str, base_url: str, api_key: str, temperature: float) -> str:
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def parse_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def validate_decision(topics: list[TopicNode], obj: dict) -> dict:
    required = [
        "merged_topic_ids",
        "same_domain",
        "reason",
        "new_topic_label",
        "new_topic_representation",
    ]
    missing = [k for k in required if k not in obj]
    if missing:
        raise ValueError(f"missing keys: {missing}")

    ids = obj.get("merged_topic_ids")
    if not isinstance(ids, list) or len(ids) != 2:
        raise ValueError("merged_topic_ids must be array of length 2")
    i, j = int(ids[0]), int(ids[1])
    if i == j:
        raise ValueError("merged_topic_ids must be distinct")
    if min(i, j) < 1 or max(i, j) > len(topics):
        raise ValueError(f"indices out of range: {ids}")

    ta, tb = topics[i - 1], topics[j - 1]
    da, db = infer_domain(ta.keywords), infer_domain(tb.keywords)
    same_domain = str(obj.get("same_domain") or "").strip().lower()
    if da != db:
        raise ValueError(f"cross-domain forbidden: {da} vs {db}")
    if same_domain and same_domain not in {da, "other"} and da != "other":
        # allow model domain label to match inferred domain
        if same_domain != da:
            raise ValueError(f"same_domain mismatch: claimed={same_domain}, inferred={da}")
    if da != db:
        raise ValueError("domains differ")

    label = str(obj.get("new_topic_label") or "").strip()
    try:
        label = normalize_theme_label(label)
    except ValueError as exc:
        raise ValueError(f"new_topic_label invalid: {exc}") from exc

    phrases_raw = obj.get("new_topic_representation")
    if not isinstance(phrases_raw, list):
        raise ValueError("new_topic_representation must be array")
    phrases: list[str] = []
    for x in phrases_raw:
        p = str(x).strip()
        if p and p not in phrases:
            phrases.append(p)
    if len(phrases) < 5 or len(phrases) > 10:
        raise ValueError(f"need 5-10 phrases, got {len(phrases)}")

    # merged phrases should stay in same domain family when possible
    phrases = filter_phrases_to_domain(phrases, da, min_keep=5)
    merged_domain = infer_domain(phrases)
    if da not in {"other", "urban_form"} and merged_domain not in {da, "other", "urban_form"}:
        # soft check: if clearly jumped to conflicting core domains, reject
        core = {"transport", "food", "heritage", "art", "nature_park"}
        if da in core and merged_domain in core and merged_domain != da:
            raise ValueError(f"merged phrases domain drift: {da} -> {merged_domain}")

    return {
        "idx_a": i - 1,
        "idx_b": j - 1,
        "reason": str(obj.get("reason") or "").strip(),
        "label": label,
        "keywords": phrases[:10],
        "domain": da,
        "raw": obj,
    }


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = {x.lower() for x in a}, {x.lower() for x in b}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def filter_phrases_to_domain(phrases: list[str], domain: str, min_keep: int = 5) -> list[str]:
    """Prefer phrases that match the merge domain; pad with originals if needed."""
    if domain in {"other", "urban_form"}:
        return phrases[:10]
    matched = [p for p in phrases if infer_domain([p]) in {domain, "other", "urban_form"}]
    # drop hard conflicts from core domains
    core = {"transport", "food", "heritage", "art", "nature_park"}
    if domain in core:
        matched = [p for p in matched if infer_domain([p]) not in (core - {domain})]
    if len(matched) >= min_keep:
        return matched[:10]
    # pad from original order without reintroducing hard conflicts first
    out = list(matched)
    for p in phrases:
        if p in out:
            continue
        d = infer_domain([p])
        if domain in core and d in (core - {domain}):
            continue
        out.append(p)
        if len(out) >= 10:
            break
    if len(out) < min_keep:
        for p in phrases:
            if p not in out:
                out.append(p)
            if len(out) >= min_keep:
                break
    return out[:10]


def fallback_same_domain_pair(topics: list[TopicNode], min_jaccard: float = 0.18) -> dict | None:
    """Deterministic fallback: best same-domain overlapping pair."""
    best = None
    for i in range(len(topics)):
        for j in range(i + 1, len(topics)):
            da, db = infer_domain(topics[i].keywords), infer_domain(topics[j].keywords)
            if da != db or da == "other":
                continue
            # never fallback-merge the three hard-separated buckets with weak overlap only
            score = jaccard(topics[i].keywords, topics[j].keywords)
            if score < min_jaccard:
                continue
            phrases = list(topics[i].keywords)
            for p in topics[j].keywords:
                if p not in phrases:
                    phrases.append(p)
            phrases = filter_phrases_to_domain(phrases, da, min_keep=5)
            if len(phrases) < 5:
                continue
            label_map = {
                "transport": "Transport And Transit Scenes",
                "food": "Food And Culinary Scenes",
                "heritage": "Historic Heritage Landmarks",
                "art": "Art And Cultural Venues",
                "nature_park": "Parks And Green Spaces",
                "commerce": "Commerce And Shopping Districts",
                "urban_form": "Urban Form And Skyline",
                "tourism": "Tourism And Visitor Attractions",
                "governance": "Governance And Civic Services",
            }
            label = label_map.get(da, f"{da.replace('_', ' ').title()} City Impressions")
            # ensure 3-6 words
            words = label.split()
            if len(words) > 6:
                label = " ".join(words[:6])
            if len(words) < 3:
                label = f"{label} Impressions Scenes"
            cand = (
                score,
                {
                    "idx_a": i,
                    "idx_b": j,
                    "reason": f"fallback same-domain overlap jaccard={score:.3f}",
                    "label": label,
                    "keywords": phrases[:10],
                    "domain": da,
                    "raw": {"fallback": True, "jaccard": score},
                },
            )
            if best is None or score > best[0]:
                best = cand
    return None if best is None else best[1]


def merge_once(
    topics: list[TopicNode],
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    max_retries: int = 3,
) -> dict:
    user_base = (
        "Choose the single best pair to merge under HARD RULES.\n"
        "Return ONLY one JSON object matching OUTPUT SCHEMA.\n\n"
        f"Topics:\n{format_block(topics)}"
    )
    last_err = None
    for attempt in range(1, max_retries + 1):
        feedback = ""
        if last_err:
            feedback = f"\n\nPrevious output was rejected: {last_err}\nFix and return valid JSON only."
        try:
            content = chat_completion(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_base + feedback},
                ],
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
            )
            obj = parse_json(content)
            return validate_decision(topics, obj)
        except Exception as exc:
            last_err = str(exc)
            print(f"      retry {attempt}/{max_retries}: {last_err}")
    # deterministic fallback within domain
    fb = fallback_same_domain_pair(topics)
    if fb is None:
        raise RuntimeError(f"no valid same-domain merge found; last_error={last_err}")
    print("      using same-domain Jaccard fallback")
    return fb


def apply_merge(topics: list[TopicNode], decision: dict) -> list[TopicNode]:
    a, b = decision["idx_a"], decision["idx_b"]
    if a == b:
        raise ValueError("cannot merge a topic with itself")
    if a > b:
        a, b = b, a
    ta, tb = topics[a], topics[b]
    new_id = max(t.topic_id for t in topics) + 1
    kws = decision["keywords"] or (ta.keywords + [k for k in tb.keywords if k not in ta.keywords])[:10]
    merged_original = f"merged_{ta.topic_id}_{tb.topic_id}"
    merged = TopicNode(
        topic_id=new_id,
        keywords=kws,
        label=str(decision["label"]),
        count=ta.count + tb.count,
        original_name=merged_original,
        source_ids=set(ta.source_ids) | set(tb.source_ids),
        source_original_names=set(ta.source_original_names) | set(tb.source_original_names),
    )
    out = [t for i, t in enumerate(topics) if i not in (a, b)]
    out.append(merged)
    out.sort(key=lambda x: -x.count)
    return out


def renumber(topics: list[TopicNode]) -> tuple[list[TopicNode], dict[int, int]]:
    topics = sorted(topics, key=lambda x: -x.count)
    mapping: dict[int, int] = {}
    out: list[TopicNode] = []
    for new_id, t in enumerate(topics):
        mapping[t.topic_id] = new_id
        out.append(
            TopicNode(
                topic_id=new_id,
                keywords=t.keywords,
                label=t.label,
                count=t.count,
                original_name=t.original_name,
                source_ids=set(t.source_ids),
                source_original_names=set(t.source_original_names),
            )
        )
    return out, mapping


def save_topics_csv(topics: list[TopicNode], path: Path, max_kw: int = 10) -> None:
    fields = [
        "topic_id",
        "count",
        "label",
        "name",
        "domain",
        "top_keywords",
        "source_bertopic_ids",
        "source_original_names",
        *[f"kw_{i}" for i in range(1, max_kw + 1)],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for t in topics:
            # name = preserved original numbered name(s); for merged: join sources
            if len(t.source_original_names) == 1 and t.original_name in t.source_original_names:
                name_col = t.original_name
            elif t.source_original_names:
                name_col = " | ".join(sorted(t.source_original_names))
            else:
                name_col = t.original_name
            row = {
                "topic_id": t.topic_id,
                "count": t.count,
                "label": t.display_label(),
                "name": name_col,
                "domain": infer_domain(t.keywords),
                "top_keywords": ", ".join(t.keywords[:max_kw]),
                "source_bertopic_ids": ", ".join(str(x) for x in sorted(t.source_ids)),
                "source_original_names": " | ".join(sorted(t.source_original_names)),
            }
            for i in range(1, max_kw + 1):
                row[f"kw_{i}"] = t.keywords[i - 1] if i <= len(t.keywords) else ""
            w.writerow(row)


def save_named_initial_csv(topics: list[TopicNode], path: Path, max_kw: int = 10) -> None:
    """Write inductive labels back alongside original numbered names."""
    fields = [
        "topic_id",
        "count",
        "name",
        "label",
        "domain",
        "top_keywords",
        *[f"kw_{i}" for i in range(1, max_kw + 1)],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for t in sorted(topics, key=lambda x: x.topic_id):
            row = {
                "topic_id": t.topic_id,
                "count": t.count,
                "name": t.original_name,
                "label": t.display_label(),
                "domain": infer_domain(t.keywords),
                "top_keywords": ", ".join(t.keywords[:max_kw]),
            }
            for i in range(1, max_kw + 1):
                row[f"kw_{i}"] = t.keywords[i - 1] if i <= len(t.keywords) else ""
            w.writerow(row)


def remap_assignments(src: Path, bertopic_to_merged: dict[int, int], dst: Path) -> dict:
    n = 0
    mapped = 0
    outliers = 0
    with src.open(encoding="utf-8") as fin, dst.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            n += 1
            tid = int(row.get("topic_id", -1))
            if tid == -1:
                row["topic_id_merged"] = -1
                outliers += 1
            else:
                row["topic_id_merged"] = int(bertopic_to_merged.get(tid, -1))
                if row["topic_id_merged"] == -1:
                    outliers += 1
                else:
                    mapped += 1
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"n_docs": n, "mapped": mapped, "outlier_or_unmapped": outliers}


def run_merge(
    topics: list[TopicNode],
    target_k: int,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    sleep_seconds: float,
    history_path: Path,
    checkpoint_path: Path,
) -> tuple[list[TopicNode], list[dict], str]:
    history: list[dict] = []
    stop_reason = "reached_target_k"
    if checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        topics = [
            TopicNode(
                topic_id=int(t["topic_id"]),
                keywords=list(t["keywords"]),
                label=t["label"],
                count=int(t["count"]),
                original_name=str(t.get("original_name") or ""),
                source_ids=set(t["source_ids"]),
                source_original_names=set(t.get("source_original_names") or []),
            )
            for t in ckpt["topics"]
        ]
        history = ckpt.get("history") or []
        print(f"   resume from checkpoint: n={len(topics)} history={len(history)}")

    while len(topics) > target_k:
        print(f"   merge round: {len(topics)} -> {len(topics)-1}")
        try:
            decision = merge_once(topics, model, base_url, api_key, temperature)
        except Exception as exc:
            stop_reason = f"stopped_no_valid_same_domain_merge: {exc}"
            print(f"   STOP: {stop_reason}")
            break
        a, b = topics[decision["idx_a"]], topics[decision["idx_b"]]
        rec = {
            "n_before": len(topics),
            "merge": [a.topic_id, b.topic_id],
            "sources_a": sorted(a.source_ids),
            "sources_b": sorted(b.source_ids),
            "domain": decision.get("domain"),
            "reason": decision["reason"],
            "label": decision["label"],
            "keywords": decision["keywords"],
            "fallback": bool((decision.get("raw") or {}).get("fallback")),
        }
        topics = apply_merge(topics, decision)
        history.append(rec)
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        checkpoint_path.write_text(
            json.dumps(
                {
                    "topics": [
                        {
                            "topic_id": t.topic_id,
                            "keywords": t.keywords,
                            "label": t.label,
                            "count": t.count,
                            "original_name": t.original_name,
                            "source_ids": sorted(t.source_ids),
                            "source_original_names": sorted(t.source_original_names),
                        }
                        for t in topics
                    ],
                    "history": history,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"      [{decision.get('domain')}] {a.topic_id}+{b.topic_id} => {decision['label']}")
        time.sleep(sleep_seconds)
    if len(topics) <= target_k:
        stop_reason = "reached_target_k"
    return topics, history, stop_reason


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM merge topics (impression_units pipeline)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CFG)
    ap.add_argument("--topics-csv", type=Path, required=True)
    ap.add_argument("--assignments", type=Path, default=None)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--target-k", type=int, default=None)
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_cfg(args.config)
    mcfg = cfg.get("merge") or {}
    max_kw = int(mcfg.get("max_keywords", 20))
    target_k = args.target_k if args.target_k is not None else int(mcfg.get("target_k", 25))
    assignments = args.assignments or resolve(cfg["baseline"]["doc_assignments"])

    api_key, base_url, model_default = resolve_openai_settings(mcfg)
    if not api_key:
        raise SystemExit(
            "Missing OPENAI_API_KEY (environment, impression_units/.env, or a local .env)"
        )

    model = args.model or model_default
    temperature = float(mcfg.get("temperature", 0.1))
    sleep_seconds = float(mcfg.get("sleep_seconds", 0.5))

    out_dir = OUTPUT_ROOT / "runs" / args.run_id / "02_merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "merge_history.jsonl"
    checkpoint_path = out_dir / "checkpoint.json"
    if args.reset:
        for p in (history_path, checkpoint_path):
            if p.exists():
                p.unlink()

    print("1. Load topics_initial...")
    topics = load_topics_csv(args.topics_csv, max_kw=max_kw)
    n_initial = len(topics)
    print(f"   n={n_initial} target_k={target_k} model={model}")

    # Skip naming if resuming mid-merge (checkpoint already has labels)
    if not checkpoint_path.exists():
        print("2. LLM inductive naming (keep original name column)...")
        topics = name_all_topics(
            topics,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
        )
        save_named_initial_csv(topics, out_dir / "topics_named.csv", max_kw=max_kw)
        # also write labels back into 01 if topics_csv lives under this run
        try:
            init_csv = Path(args.topics_csv)
            # only rewrite 01 when it belongs to this run_id
            if (
                init_csv.parent.name == "01_topics_initial"
                and init_csv.parent.parent.name == args.run_id
            ):
                save_named_initial_csv(topics, init_csv, max_kw=max_kw)
                (init_csv.parent / "topics_initial.json").write_text(
                    json.dumps(
                        [
                            {
                                "topic_id": t.topic_id,
                                "count": t.count,
                                "name": t.original_name,
                                "label": t.display_label(),
                                "top_keywords": ", ".join(t.keywords[:max_kw]),
                                **{
                                    f"kw_{i}": (t.keywords[i - 1] if i <= len(t.keywords) else "")
                                    for i in range(1, max_kw + 1)
                                },
                            }
                            for t in sorted(topics, key=lambda x: x.topic_id)
                        ],
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
        except Exception as exc:
            print(f"   warn: could not update 01 labels: {exc}")
        for t in topics[:5]:
            print(f"   eg. [{t.topic_id}] name={t.original_name[:50]}... => label={t.label}")
    else:
        print("2. Skip naming (resume checkpoint)")

    print("3. LLM iterative merge (domain-constrained)...")
    topics, history, stop_reason = run_merge(
        topics,
        target_k=target_k,
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        sleep_seconds=sleep_seconds,
        history_path=history_path,
        checkpoint_path=checkpoint_path,
    )

    print("4. Renumber + export...")
    topics, _renumber = renumber(topics)
    save_topics_csv(topics, out_dir / "topics_merged.csv", max_kw=max_kw)
    lineage = {str(t.topic_id): sorted(t.source_ids) for t in topics}
    bertopic_map: dict[int, int] = {}
    for t in topics:
        for src in t.source_ids:
            bertopic_map[int(src)] = int(t.topic_id)
    (out_dir / "topic_lineage.json").write_text(
        json.dumps(lineage, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "bertopic_to_merged_map.json").write_text(
        json.dumps({str(k): v for k, v in sorted(bertopic_map.items())}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("5. Remap document assignments...")
    assign_stats = remap_assignments(
        assignments,
        bertopic_map,
        out_dir / "document_topic_assignments_merged.jsonl",
    )

    report = {
        "run_id": args.run_id,
        "model": model,
        "base_url": base_url,
        "initial_topics_in_csv": n_initial,
        "final_topics": len(topics),
        "target_k": target_k,
        "merge_iterations": len(history),
        "stop_reason": stop_reason,
        "naming": {
            "original_name_column": "name",
            "inductive_label_column": "label",
            "named_csv": str(out_dir / "topics_named.csv"),
        },
        "policy": {
            "cross_domain_merge": "forbidden",
            "domains": list(DOMAIN_PATTERNS.keys()) + ["other"],
            "output_schema": [
                "merged_topic_ids",
                "same_domain",
                "reason",
                "new_topic_label",
                "new_topic_representation",
            ],
        },
        "topics_csv": str(args.topics_csv),
        "assignments": str(assignments),
        "assignment_stats": assign_stats,
        "outputs": {
            "topics_merged": str(out_dir / "topics_merged.csv"),
            "topics_named": str(out_dir / "topics_named.csv"),
            "lineage": str(out_dir / "topic_lineage.json"),
            "merged_assignments": str(out_dir / "document_topic_assignments_merged.jsonl"),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    latest = OUTPUT_ROOT / "latest" / "02_merged"
    if latest.exists():
        shutil.rmtree(latest)
    shutil.copytree(out_dir, latest, ignore=shutil.ignore_patterns("checkpoint.json"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nDone. {out_dir}")


if __name__ == "__main__":
    main()
