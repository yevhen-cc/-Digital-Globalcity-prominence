# -*- coding: utf-8 -*-
"""Export 68-topic naming annotation sheet (human fills match_1to4)."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1"
OCC = RUN / "occurrence_topics.jsonl"
OUT = Path(__file__).resolve().parents[1] / "output" / "C_naming_human"

TOKEN_RE = re.compile(r"[a-z0-9]+")


def toks(s: str) -> set[str]:
    return set(TOKEN_RE.findall((s or "").lower()))


def jaccard(a: str, b: str) -> float:
    sa, sb = toks(a), toks(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def form_ok(label: str) -> int:
    w = TOKEN_RE.findall((label or "").lower())
    return int(2 <= len(w) <= 6)


def redact(sent: str, city_name: str, city_id: str) -> str:
    s = sent or ""
    for raw in (city_name, city_id.replace("_", " ") if city_id else ""):
        raw = (raw or "").strip()
        if len(raw) < 3:
            continue
        s = re.sub(re.escape(raw), "[CITY]", s, flags=re.I)
    return " ".join(s.split())[:280]


def collect_evidence(top_kws: dict[int, list[str]]) -> dict[int, list[str]]:
    """Keep 3 sentences whose units rank highest among the topic's top keywords."""
    rank_of = {tid: {u: i for i, u in enumerate(kws[:8])} for tid, kws in top_kws.items()}
    best: dict[int, list[tuple[int, str]]] = defaultdict(list)
    seen: dict[int, set[str]] = defaultdict(set)
    with OCC.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            tid = int(o.get("topic_id", -1))
            if tid not in rank_of:
                continue
            unit = str(o.get("unit_text") or "").strip().lower()
            if unit not in rank_of[tid]:
                continue
            sent = redact(str(o.get("source_sentence") or ""), str(o.get("city_name") or ""), str(o.get("city_id") or ""))
            key = sent.lower()
            if len(sent) < 24 or key in seen[tid]:
                continue
            if unit not in key and unit.replace("-", " ") not in key:
                continue
            seen[tid].add(key)
            rank = rank_of[tid][unit]
            items = best[tid]
            if len(items) < 3:
                items.append((rank, sent))
                items.sort()
            elif rank < items[-1][0]:
                items[-1] = (rank, sent)
                items.sort()
    return {tid: [s for _, s in items] for tid, items in best.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shown = pd.read_csv(RUN / "topics_named_modobj.csv")
    llm = pd.read_csv(RUN / "topics_named_modobj_llm.csv")
    llm_map = {int(r.topic_id): str(r.label) for r in llm.itertuples(index=False)}

    labels = {int(r.topic_id): str(r.label) for r in shown.itertuples(index=False)}
    near = {tid: [] for tid in labels}
    for a, la in labels.items():
        for b, lb in labels.items():
            if a >= b:
                continue
            if jaccard(la, lb) >= 0.50:
                near[a].append(lb)
                near[b].append(la)

    top_kws = {}
    for r in shown.itertuples(index=False):
        kws = [k.strip().lower() for k in str(r.units).split(",") if k.strip()][:10]
        top_kws[int(r.topic_id)] = kws
    evidence = collect_evidence(top_kws)

    rows = []
    for r in shown.itertuples(index=False):
        tid = int(r.topic_id)
        kws = [k.strip() for k in str(r.units).split(",") if k.strip()][:10]
        evid = evidence.get(tid, [])
        e1 = evid[0] if len(evid) > 0 else ""
        e2 = evid[1] if len(evid) > 1 else ""
        e3 = evid[2] if len(evid) > 2 else ""
        lab = str(r.label)
        rows.append(
            {
                "topic_id": tid,
                "label_shown": lab,
                "label_llm": llm_map.get(tid, ""),
                "relabeled": int(lab != llm_map.get(tid, lab)),
                "n_unique_units": int(r.n_unique_units),
                "kw_1": kws[0] if len(kws) > 0 else "",
                "kw_2": kws[1] if len(kws) > 1 else "",
                "kw_3": kws[2] if len(kws) > 2 else "",
                "kw_4": kws[3] if len(kws) > 3 else "",
                "kw_5": kws[4] if len(kws) > 4 else "",
                "kw_6": kws[5] if len(kws) > 5 else "",
                "kw_7": kws[6] if len(kws) > 6 else "",
                "kw_8": kws[7] if len(kws) > 7 else "",
                "kw_9": kws[8] if len(kws) > 8 else "",
                "kw_10": kws[9] if len(kws) > 9 else "",
                "evidence_1": e1,
                "evidence_2": e2,
                "evidence_3": e3,
                "form_ok_auto": form_ok(lab),
                "distinct_ok_auto": 0 if near[tid] else 1,
                "near_labels": "; ".join(near[tid]),
                "match_1to4": "",
                "form_ok": "",
                "distinct_ok": "",
                "note": "",
            }
        )
    df = pd.DataFrame(rows).sort_values("topic_id")
    df.to_csv(OUT / "annotation_sheet.csv", index=False, encoding="utf-8-sig")
    (OUT / "ANNOTATE.md").write_text(
        """# 主题命名人工标注说明（约 1.5–2 小时）

文件：`annotation_sheet.csv`

只看 **label_shown + kw_1…kw_10**（证据句若为空可忽略）。不要看城市、不要看维度。

问：这个名字是否概括了词表里的核心对象？

| 分 | 标准 |
| --- | --- |
| 4 | 几乎就是簇内高频对象 |
| 3 | 方向对，略宽或略窄 |
| 2 | 只抓住套话或次要词 |
| 1 | 与词表明显不符 |

请填：`match_1to4`（必填整数）。`form_ok` / `distinct_ok` 可直接抄 `_auto` 列，有异议再改。`note` 可选。

`relabeled=1` 表示展示名相对 LLM 原名改过，仍只给 **展示名** 打分。
""",
        encoding="utf-8",
    )
    print(f"wrote {OUT / 'annotation_sheet.csv'} n={len(df)} relabeled={int(df.relabeled.sum())}")


if __name__ == "__main__":
    main()
