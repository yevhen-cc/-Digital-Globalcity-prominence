# -*- coding: utf-8 -*-
"""Export SI Table 8–style lineage for the 68 unit topics (no LLM merge)."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1"
OCC = RUN / "occurrence_topics.jsonl"
NAMED = RUN / "topics_named_modobj.csv"
SCORES = Path(__file__).resolve().parents[1] / "output/C_naming_human/scores_final.csv"
MAP_DIR = (
    ROOT
    / "impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1"
    / "viz_main_noexcl_ny_v2/three_models"
)
OUT = Path(__file__).resolve().parents[1] / "output/E_topic_lineage"

N_KW = 10


def primary_dim(model: str) -> pd.DataFrame:
    long = pd.read_csv(MAP_DIR / model / "topic_dimension_mapping_long.csv")
    idx = long.groupby("topic_id")["M_kd"].idxmax()
    prim = long.loc[idx, ["topic_id", "dimension_name", "M_kd"]].rename(
        columns={
            "dimension_name": f"{model}_primary",
            "M_kd": f"{model}_M",
        }
    )
    return prim


def city_stats() -> dict[int, dict]:
    counts: dict[int, Counter] = defaultdict(Counter)
    with OCC.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            tid = int(o.get("topic_id", -1))
            if tid < 0:
                continue
            city = str(o.get("city_name") or "").strip()
            if city:
                counts[tid][city] += 1
    out = {}
    for tid, vc in counts.items():
        n = sum(vc.values())
        top_city, top_n = vc.most_common(1)[0]
        out[tid] = {
            "n_occurrences": n,
            "n_cities": len(vc),
            "top_city": top_city,
            "top_city_n": top_n,
            "top_city_share": round(top_n / n, 4) if n else 0.0,
            "dominant_city_of_source": f"{tid}:{top_city}",
        }
    return out


def md_escape(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    named = pd.read_csv(NAMED)
    scores = pd.read_csv(SCORES)
    label = {int(r.topic_id): str(r.label_shown) for r in scores.itertuples(index=False)}
    stats = city_stats()
    kearney = primary_dim("kearney")
    oxford = primary_dim("oxford")
    gcim = primary_dim("gcim")

    rows = []
    for r in named.itertuples(index=False):
        tid = int(r.topic_id)
        kws = [k.strip() for k in str(r.units).split(",") if k.strip()][:N_KW]
        st = stats.get(tid, {})
        rows.append(
            {
                "Final ID": tid,
                "Final label": label.get(tid, str(r.label)),
                "Domain": "",  # filled after merge
                "N sources": 1,
                "BERTopic IDs absorbed": str(tid),
                "Dominant city of each source": st.get("dominant_city_of_source", f"{tid}:"),
                "Top keywords after merge": ", ".join(kws),
                "n_unique_units": int(r.n_unique_units),
                "n_occurrences": st.get("n_occurrences", int(r.n_occurrences)),
                "n_cities": st.get("n_cities", 0),
                "top_city": st.get("top_city", ""),
                "top_city_share": st.get("top_city_share", 0.0),
            }
        )
    df = pd.DataFrame(rows).sort_values("Final ID")
    df = df.merge(kearney, left_on="Final ID", right_on="topic_id", how="left").drop(columns=["topic_id"])
    df = df.merge(oxford, left_on="Final ID", right_on="topic_id", how="left").drop(columns=["topic_id"])
    df = df.merge(gcim, left_on="Final ID", right_on="topic_id", how="left").drop(columns=["topic_id"])
    df["Domain"] = df["kearney_primary"]

    si_cols = [
        "Final ID",
        "Final label",
        "Domain",
        "N sources",
        "BERTopic IDs absorbed",
        "Dominant city of each source",
        "Top keywords after merge",
    ]
    df[si_cols].to_csv(OUT / "lineage_68.csv", index=False, encoding="utf-8-sig")
    df.to_csv(OUT / "lineage_68_full.csv", index=False, encoding="utf-8-sig")

    lines = [
        "---",
        "title: 68-topic lineage table (SI Table 8 analog)",
        "created: 2026-09-08",
        "author: AI-assisted",
        "last_updated: 2026-09-08",
        "updated_by: AI-assisted",
        "status: active",
        "---",
        "",
        "# Supplementary Table | Lineage of the 68 topics used downstream",
        "",
        "主聚类：`unit_ctx_enlocal_tr_v1`（HDBSCAN `mcs20_eom`，**K=68**）。",
        "展示名：`unit_ctx_enlocal_tr_down_relabel_v1`（含人工 relabel）。",
        "",
        "**与 37 题 SI Table 8 的差别：** 本臂没有 LLM 同域合并，每一行就是一个 HDBSCAN 簇，因此 **N sources = 1**，**BERTopic IDs absorbed** 即该簇自身 ID。",
        "**Domain** 不是旧管线的 heritage/art/food 标签，而是生产映射下 Kearney GCI 2025 的 MiniLM **主维**（不拼 Exclusion）。",
        "**Top keywords** 是簇内代表 impression units（与命名表 `units` 相同，取前 10），不是合并后重算。",
        "**Dominant city** 按 `occurrence_topics.jsonl` 中该题出现次数最多的城市；格式与 SI Table 8 相同（`ID:City`）。",
        "",
        "| Final ID | Final label | Domain | N sources | BERTopic IDs absorbed | Dominant city of each source | Top keywords after merge |",
        "| --- | --- | --- | ---: | --- | --- | --- |",
    ]
    for rec in df.to_dict(orient="records"):
        lines.append(
            "| {id} | {lab} | {dom} | {n} | {ids} | {city} | {kw} |".format(
                id=rec["Final ID"],
                lab=md_escape(rec["Final label"]),
                dom=md_escape(rec["Domain"] or ""),
                n=rec["N sources"],
                ids=rec["BERTopic IDs absorbed"],
                city=md_escape(rec["Dominant city of each source"]),
                kw=md_escape(rec["Top keywords after merge"]),
            )
        )

    n_geo = int((df["top_city_share"] >= 0.60).sum())
    kearney_vc = df["kearney_primary"].value_counts()
    kearney_txt = "; ".join(f"{k} {v}" for k, v in kearney_vc.items())
    lines.extend(
        [
            "",
            f"*Source:* `topics_named_modobj.csv`; `occurrence_topics.jsonl`; `scores_final.csv`; Kearney `topic_dimension_mapping_long.csv`. CSV：`lineage_68.csv`。",
            "",
            f"**Notes:** a, 68 题均未合并（N sources = 1）。b, {n_geo}/68 题的主导城占比 ≥ 60%。c, Kearney 主维分布：{kearney_txt}。",
            "",
        ]
    )
    (OUT / "lineage_68.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} n={len(df)} geo60={n_geo}")


if __name__ == "__main__":
    main()
