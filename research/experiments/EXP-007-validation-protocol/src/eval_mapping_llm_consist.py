# -*- coding: utf-8 -*-
"""LLM consistency for topic→dimension assignment: gpt-4o vs DeepSeek-V3.

Not a gold-standard accuracy test. Temperature 0. D_d = definition + inclusion
(no Exclusion). Production MiniLM mapping is compared only as Agree@1.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutTimeout
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parents[1] / "output" / "D_mapping_auto"
CACHE = OUT / "llm_cache"
TOPICS_CSV = ROOT / "impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1/topics_named_modobj.csv"
MAIN = (
    ROOT
    / "impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1"
    / "viz_main_noexcl_ny_v2/three_models"
)
DIM_JSON = {
    "oxford": ROOT / "9三模型代入与对照/dimensions/oxford_oegci.json",
    "kearney": ROOT / "9三模型代入与对照/dimensions/kearney_gci.json",
    "gcim": ROOT / "9三模型代入与对照/dimensions/gcim.json",
}
INDEX_TITLE = {
    "oxford": "Oxford Economics Global Cities Index (OEGCI)",
    "kearney": "Kearney Global Cities Index (GCI)",
    "gcim": "Global Cities Index Model (GCIM)",
}

SYSTEM = (
    "You map a city-web discourse topic onto official city-index dimensions. "
    "Choose exactly one primary dimension, and optionally 0 to 2 secondary dimensions. "
    "Use only the provided dimension names. Secondary dimensions must not repeat the primary. "
    "If the topic is a poor fit, still pick the closest primary. "
    "Output JSON only."
)


def load_dotenv(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.exists():
        return vals
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def merged_env() -> dict[str, str]:
    vals: dict[str, str] = {}
    home = Path(os.environ.get("USERPROFILE") or "")
    for p in (
        ROOT / "2LLM 迭代合并相似主题" / ".env",
        ROOT / "impression_units" / ".env",
        home / "WorkBuddy/2026-07-29-22-44-47/research-workbench/.env",
    ):
        vals.update(load_dotenv(p))
    for k, v in os.environ.items():
        if v:
            vals[k] = v
    return vals


def resolve_providers() -> dict[str, dict]:
    env = merged_env()
    openai_key = env.get("OPENAI_API_KEY") or ""
    ds_key = env.get("DEEPSEEK_API_KEY") or env.get("AI_API_KEY") or ""
    ds_base = env.get("DEEPSEEK_BASE_URL") or env.get("AI_API_BASE") or "https://api.deepseek.com/v1"
    ds_model = env.get("DEEPSEEK_MODEL") or env.get("AI_API_MODEL") or "deepseek-chat"
    if not openai_key:
        raise SystemExit("OPENAI_API_KEY missing")
    if not ds_key:
        raise SystemExit("DeepSeek key missing (DEEPSEEK_API_KEY or AI_API_KEY)")
    return {
        "chatgpt": {
            "api_key": openai_key,
            "base_url": env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
            "model": "gpt-4o",
            "proxy": env.get("HTTPS_PROXY") or env.get("HTTP_PROXY") or _local_proxy(),
        },
        "deepseek": {
            "api_key": ds_key,
            "base_url": ds_base,
            "model": ds_model,
            "proxy": None,
        },
    }


def _local_proxy() -> str | None:
    """Use a live local HTTP proxy if one is listening (Clash etc.)."""
    import socket

    for port in (7897, 7890, 7891, 10809, 10808):
        s = socket.socket()
        s.settimeout(0.3)
        try:
            s.connect(("127.0.0.1", port))
            return f"http://127.0.0.1:{port}"
        except OSError:
            continue
        finally:
            s.close()
    return None


def _openai_up(provider: dict) -> bool:
    url = provider["base_url"].rstrip("/") + "/models"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {provider['api_key']}"},
        method="GET",
    )
    proxy = provider.get("proxy")
    if proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
    else:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=12) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def dim_payload(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    dims = raw["dimensions"] if isinstance(raw, dict) and "dimensions" in raw else raw
    return sorted(dims, key=lambda d: int(d["dimension_id"]))


def format_dims(dims: list[dict]) -> str:
    blocks = []
    for d in dims:
        blocks.append(
            f"- {d['name']} (id={d['dimension_id']}, key={d['key']})\n"
            f"  Definition: {d.get('definition', '').strip()}\n"
            f"  Inclusion: {d.get('inclusion', '').strip()}"
        )
    return "\n".join(blocks)


def user_prompt(index_key: str, dims: list[dict], label: str, keywords: str) -> str:
    names = ", ".join(d["name"] for d in dims)
    return (
        f"Index: {INDEX_TITLE[index_key]}\n"
        f"Allowed dimension names: {names}\n\n"
        f"Dimensions:\n{format_dims(dims)}\n\n"
        f"Topic label: {label}\n"
        f"Topic keywords: {keywords}\n\n"
        "Return JSON with keys:\n"
        '  "primary": string (exact dimension name),\n'
        '  "secondary": array of 0-2 exact dimension names.\n'
    )


def parse_json_obj(text: str) -> dict:
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def chat_completion(provider: dict, messages: list[dict], json_mode: bool = True, timeout: int = 50) -> str:
    url = provider["base_url"].rstrip("/") + "/chat/completions"
    payload = {
        "model": provider["model"],
        "messages": messages,
        "temperature": 0,
        "max_tokens": 256,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {provider['api_key']}",
        },
        method="POST",
    )
    proxy = provider.get("proxy")
    if proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
    else:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _do() -> dict:
        try:
            with opener.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {e.code}: {body[:500]}") from e

    with ThreadPoolExecutor(max_workers=1) as ex:
        try:
            data = ex.submit(_do).result(timeout=timeout + 5)
        except FutTimeout as e:
            raise TimeoutError(f"LLM call exceeded {timeout}s") from e
    return data["choices"][0]["message"]["content"]


def call_llm(provider: dict, messages: list[dict]) -> str:
    last = None
    for json_mode in (True, False):
        for attempt in range(2):
            try:
                return chat_completion(provider, messages, json_mode=json_mode, timeout=55)
            except Exception as exc:  # noqa: BLE001
                last = exc
                msg = str(exc)
                print(f"  retry json_mode={json_mode} attempt={attempt} {type(exc).__name__}: {msg[:160]}", flush=True)
                if json_mode and ("response_format" in msg or "400" in msg):
                    break
                time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(last)


def norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def resolve_dim(raw, dims: list[dict]) -> dict | None:
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        did = int(raw)
        for d in dims:
            if int(d["dimension_id"]) == did:
                return d
    text = str(raw).strip()
    if not text:
        return None
    aliases = {}
    for d in dims:
        aliases[norm_name(d["name"])] = d
        aliases[norm_name(d["key"])] = d
        aliases[str(d["dimension_id"])] = d
        aliases[norm_name(d.get("name_zh") or "")] = d
    # common shortenings
    aliases["qol"] = aliases.get(norm_name("Quality of Life"))
    aliases["culturaltech"] = aliases.get(norm_name("Cultural + Technological"))
    aliases["culturalandtechnological"] = aliases.get(norm_name("Cultural + Technological"))
    hit = aliases.get(norm_name(text)) or aliases.get(text)
    if hit:
        return hit
    for d in dims:
        if norm_name(d["name"]) in norm_name(text) or norm_name(text) in norm_name(d["name"]):
            return d
    return None


def parse_assignment(obj: dict, dims: list[dict]) -> dict:
    primary = resolve_dim(obj.get("primary") or obj.get("primary_dimension") or obj.get("main"), dims)
    if primary is None:
        raise ValueError(f"unresolved primary: {obj}")
    sec_raw = obj.get("secondary") or obj.get("secondary_dimensions") or obj.get("secondaries") or []
    if isinstance(sec_raw, str):
        sec_raw = [sec_raw]
    secondary = []
    seen = {int(primary["dimension_id"])}
    for item in sec_raw:
        d = resolve_dim(item, dims)
        if d is None:
            continue
        did = int(d["dimension_id"])
        if did in seen:
            continue
        seen.add(did)
        secondary.append(d["name"])
        if len(secondary) >= 2:
            break
    return {
        "primary": primary["name"],
        "primary_id": int(primary["dimension_id"]),
        "secondary": secondary,
        "set": [primary["name"]] + secondary,
    }


def cache_path(provider_name: str, index_key: str, tid: int) -> Path:
    return CACHE / f"{provider_name}__{index_key}__{tid}.json"


def load_topics(limit: int | None) -> list[dict]:
    df = pd.read_csv(TOPICS_CSV)
    rows = []
    for r in df.itertuples(index=False):
        kws = ", ".join([k.strip() for k in str(r.units).split(",") if k.strip()][:10])
        rows.append({"topic_id": int(r.topic_id), "label": str(r.label), "keywords": kws})
    rows.sort(key=lambda x: x["topic_id"])
    if limit:
        rows = rows[:limit]
    return rows


def miniml_argmax(index_key: str, dims: list[dict]) -> dict[int, str]:
    df = pd.read_csv(MAIN / index_key / "similarity_matrix.csv")
    dim_cols = [c for c in df.columns if c != "topic_id"]
    names = {int(d["dimension_id"]): d["name"] for d in dims}
    out = {}
    for _, row in df.iterrows():
        scores = [float(row[c]) for c in dim_cols]
        j = int(max(range(len(scores)), key=lambda i: scores[i]))
        out[int(row["topic_id"])] = names[int(dim_cols[j])]
    return out


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    labels = set(a) | set(b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def run_one(provider_name: str, provider: dict, index_key: str, dims: list[dict], topic: dict, sleep_s: float) -> dict:
    path = cache_path(provider_name, index_key, topic["topic_id"])
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt(index_key, dims, topic["label"], topic["keywords"])},
    ]
    raw = call_llm(provider, messages)
    obj = parse_json_obj(raw)
    parsed = parse_assignment(obj, dims)
    rec = {
        "provider": provider_name,
        "model": provider["model"],
        "index": index_key,
        "topic_id": topic["topic_id"],
        "label": topic["label"],
        **parsed,
        "raw": obj,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    if sleep_s:
        time.sleep(sleep_s)
    return rec


def dump_provider(name: str, recs: list[dict], path: Path) -> None:
    payload = {
        "provider": name,
        "n": len(recs),
        "assignments": recs,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--indexes", default="oxford,kearney,gcim")
    ap.add_argument("--limit", type=int, default=0, help="if >0, first N topics only")
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--providers", default="chatgpt,deepseek")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    indexes = [s.strip() for s in args.indexes.split(",") if s.strip()]
    want = [s.strip() for s in args.providers.split(",") if s.strip()]
    limit = args.limit or None
    providers = resolve_providers()
    if "chatgpt" in want and not _openai_up(providers["chatgpt"]):
        print(
            "WARNING: gpt-4o unreachable (api.openai.com timed out; local Clash 7897 is down). "
            "Skipping chatgpt this run. Start the proxy and rerun — DeepSeek cache will be reused.",
            flush=True,
        )
        want = [w for w in want if w != "chatgpt"]
    if not want:
        raise SystemExit("no reachable LLM providers")
    topics = load_topics(limit)
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    chatgpt_all: list[dict] = []
    deepseek_all: list[dict] = []
    consist_rows = []
    agree_rows = []

    for index_key in indexes:
        dims = dim_payload(DIM_JSON[index_key])
        mini = miniml_argmax(index_key, dims)
        gpt_recs, ds_recs = [], []
        jobs = []
        if "chatgpt" in want:
            jobs.append(("chatgpt", providers["chatgpt"]))
        if "deepseek" in want:
            jobs.append(("deepseek", providers["deepseek"]))

        def _job(item):
            pname, prov, topic = item
            rec = run_one(pname, prov, index_key, dims, topic, args.sleep)
            print(f"{index_key} tid={topic['topic_id']} {pname} -> {rec['primary']}", flush=True)
            return pname, rec

        work = [(pname, prov, t) for pname, prov in jobs for t in topics]
        if args.workers <= 1:
            results = [_job(w) for w in work]
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                results = list(ex.map(_job, work))
        for pname, rec in results:
            if pname == "chatgpt":
                gpt_recs.append(rec)
            else:
                ds_recs.append(rec)
        gpt_by = {r["topic_id"]: r for r in gpt_recs}
        ds_by = {r["topic_id"]: r for r in ds_recs}
        have_both = bool(gpt_by) and bool(ds_by)
        n_mini_ds = sum(mini[t["topic_id"]] == ds_by[t["topic_id"]]["primary"] for t in topics) if ds_by else None
        n_mini_gpt = (
            sum(mini[t["topic_id"]] == gpt_by[t["topic_id"]]["primary"] for t in topics) if gpt_by else None
        )
        row = {
            "index": index_key,
            "n_topics": len(topics),
            "chatgpt_model": providers["chatgpt"]["model"] if gpt_by else None,
            "deepseek_model": providers["deepseek"]["model"] if ds_by else None,
            "minilm_agree_chatgpt": None if n_mini_gpt is None else round(n_mini_gpt / len(topics), 4),
            "minilm_agree_deepseek": None if n_mini_ds is None else round(n_mini_ds / len(topics), 4),
        }
        if have_both:
            prim_g = [gpt_by[t["topic_id"]]["primary"] for t in topics]
            prim_d = [ds_by[t["topic_id"]]["primary"] for t in topics]
            k = cohen_kappa(prim_g, prim_d)
            js = [jaccard(gpt_by[t["topic_id"]]["set"], ds_by[t["topic_id"]]["set"]) for t in topics]
            n_agree = sum(a == b for a, b in zip(prim_g, prim_d))
            row.update(
                {
                    "consist_kappa": round(k, 4),
                    "primary_agree": round(n_agree / len(topics), 4),
                    "n_primary_agree": n_agree,
                    "consist_jaccard": round(sum(js) / len(js), 4),
                }
            )
        consist_rows.append(row)
        for t in topics:
            tid = t["topic_id"]
            g = gpt_by.get(tid)
            d = ds_by.get(tid)
            agree_rows.append(
                {
                    "index": index_key,
                    "topic_id": tid,
                    "label": t["label"],
                    "minilm_primary": mini[tid],
                    "chatgpt_primary": None if g is None else g["primary"],
                    "deepseek_primary": None if d is None else d["primary"],
                    "chatgpt_secondary": "" if g is None else "|".join(g["secondary"]),
                    "deepseek_secondary": "" if d is None else "|".join(d["secondary"]),
                    "llm_primary_agree": None if not (g and d) else int(g["primary"] == d["primary"]),
                    "minilm_eq_chatgpt": None if g is None else int(mini[tid] == g["primary"]),
                    "minilm_eq_deepseek": None if d is None else int(mini[tid] == d["primary"]),
                    "set_jaccard": None if not (g and d) else round(jaccard(g["set"], d["set"]), 4),
                }
            )
        chatgpt_all.extend(gpt_recs)
        deepseek_all.extend(ds_recs)

    if chatgpt_all:
        dump_provider("chatgpt", chatgpt_all, OUT / "chatgpt_dimensions.json")
    if deepseek_all:
        dump_provider("deepseek", deepseek_all, OUT / "altllm_dimensions.json")
    pd.DataFrame(consist_rows).to_csv(OUT / "consist_kappa_jaccard.csv", index=False, encoding="utf-8-sig")
    (OUT / "consist_kappa_jaccard.json").write_text(
        json.dumps(
            {
                "chatgpt": providers["chatgpt"]["model"] if chatgpt_all else None,
                "deepseek": providers["deepseek"]["model"] if deepseek_all else None,
                "deepseek_base": providers["deepseek"]["base_url"],
                "temperature": 0,
                "Dd_fields": ["definition", "inclusion"],
                "include_exclusion": False,
                "chatgpt_ran": bool(chatgpt_all),
                "note": "Agreement between LLMs, not accuracy vs human gold.",
                "by_index": consist_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(agree_rows).to_csv(OUT / "minilm_vs_chatgpt_agree.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(consist_rows).to_string(index=False))


if __name__ == "__main__":
    main()
