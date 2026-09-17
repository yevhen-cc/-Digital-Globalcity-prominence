# -*- coding: utf-8 -*-
"""Audit BERTopic → 48 clusters → LLM name → 37 merged topics. Write appendix tables."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.worksheet.table import Table, TableStyleInfo

PIPE = Path(__file__).resolve().parents[2]
ROOT = PIPE.parent
RUN = PIPE / "output" / "pipeline" / "runs" / "down_v2"
DOC = PIPE / "output" / "doc_bertopic"
CTF = PIPE / "output" / "topic_repr_unit_ctfidf" / "runs" / "best_mcs65_eom_unit_ctfidf"
OUT = RUN / "appendix_k37_process"
REPORT = ROOT / "research" / "reports" / "k37-process-appendix"

GENERIC = {
    "public transport",
    "public transportation",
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
}


def parse_kw_field(s: str) -> list[str]:
    out = []
    if not s or (isinstance(s, float) and pd.isna(s)):
        return out
    for part in str(s).split("|"):
        m = re.match(r"\s*(.+?)\(", part.strip())
        u = (m.group(1) if m else part.split("(")[0]).strip()
        if u:
            out.append(u)
    return out


def load_assignments() -> pd.DataFrame:
    rows = []
    path = DOC / "runs" / "best_mcs65_eom" / "document_topic_assignments.jsonl"
    with path.open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            rows.append(
                {
                    "city_name": o.get("city_name"),
                    "topic_id": int(o["topic_id"]),
                    "is_outlier": bool(o.get("is_outlier")),
                }
            )
    return pd.DataFrame(rows)


def city_stats(assign: pd.DataFrame) -> pd.DataFrame:
    d = assign[assign["topic_id"] >= 0]
    recs = []
    for tid, g in d.groupby("topic_id"):
        n = len(g)
        vc = g["city_name"].value_counts()
        top_city, top_n = vc.index[0], int(vc.iloc[0])
        share = top_n / n
        hhi = float(((vc / n) ** 2).sum())
        n_cities = int(vc.shape[0])
        recs.append(
            {
                "bertopic_id": int(tid),
                "n_docs": n,
                "n_cities": n_cities,
                "top_city": top_city,
                "top_city_docs": top_n,
                "top_city_share": round(share, 4),
                "city_hhi": round(hhi, 4),
                "likely_geographic": share >= 0.60,
            }
        )
    return pd.DataFrame(recs).sort_values("bertopic_id")


def style_header(ws, ncols: int) -> None:
    fill = PatternFill("solid", fgColor="1F4E79")
    font = Font(bold=True, color="FFFFFF", name="Calibri", size=10)
    for col in range(1, ncols + 1):
        cell = ws.cell(1, col)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def autosize(ws, max_w: int = 42) -> None:
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        width = 10
        for cell in col[:80]:
            if cell.value is None:
                continue
            width = max(width, min(max_w, len(str(cell.value)) + 2))
        ws.column_dimensions[letter].width = width


def write_df(ws, df: pd.DataFrame) -> None:
    clean = df.copy()
    for c in clean.columns:
        clean[c] = clean[c].map(
            lambda x: ", ".join(map(str, x)) if isinstance(x, (list, tuple, set)) else x
        )
    for r in dataframe_to_rows(clean, index=False, header=True):
        ws.append(list(r))
    if clean.shape[1]:
        style_header(ws, clean.shape[1])
    autosize(ws)


def main() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)

    sweep = pd.read_csv(DOC / "runs" / "best_select_v1" / "model_selection_table.csv")
    ctf = pd.read_csv(CTF / "topics.csv")
    named = pd.read_csv(RUN / "02_merged" / "topics_named.csv")
    merged = pd.read_csv(RUN / "02_merged" / "topics_merged.csv")
    hist = pd.read_json(RUN / "02_merged" / "merge_history.jsonl", lines=True)
    lineage = json.loads((RUN / "02_merged" / "topic_lineage.json").read_text(encoding="utf-8"))
    ctf_report = json.loads((CTF / "report.json").read_text(encoding="utf-8"))
    merge_report = json.loads((RUN / "02_merged" / "report.json").read_text(encoding="utf-8"))
    doc_report = json.loads((DOC / "runs" / "best_mcs65_eom" / "report.json").read_text(encoding="utf-8"))

    assign = load_assignments()
    city = city_stats(assign)

    kw20 = []
    for _, r in ctf.iterrows():
        kws = parse_kw_field(r["representative_keywords_unit_ctfidf"])
        kw20.append(
            {
                "bertopic_id": int(r["topic_id"]),
                "n_unique_units_in_cluster": int(r["n_unique_units"]),
                "n_unit_occurrences": int(r["n_unit_occurrences"]),
                "n_ctfidf_keywords": len(kws),
                "keywords_top20": " | ".join(kws),
                "n_generic_in_top20": sum(1 for k in kws if k.lower() in GENERIC),
            }
        )
    kw_df = pd.DataFrame(kw20)
    kw_df = kw_df.merge(city, on="bertopic_id", how="left")
    kw_df = kw_df.merge(
        named[["topic_id", "label", "domain", "top_keywords"]].rename(columns={"topic_id": "bertopic_id"}),
        on="bertopic_id",
        how="left",
    )

    sets = {int(r.topic_id): set(parse_kw_field(r.representative_keywords_unit_ctfidf)[:10]) for _, r in ctf.iterrows()}
    pairs = []
    ids = sorted(sets)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            inter = sets[a] & sets[b]
            union = sets[a] | sets[b]
            jac = len(inter) / len(union) if union else 0.0
            if jac >= 0.15 or len(inter) >= 2:
                pairs.append(
                    {
                        "topic_a": a,
                        "topic_b": b,
                        "n_shared_top10": len(inter),
                        "jaccard_top10": round(jac, 4),
                        "shared_keywords": ", ".join(sorted(inter)),
                    }
                )
    overlap = pd.DataFrame(pairs).sort_values(["jaccard_top10", "n_shared_top10"], ascending=False)

    all_kw = []
    for s in sets.values():
        all_kw.extend(s)
    kw_freq = Counter(all_kw)
    shared_kw = pd.DataFrame(
        [{"keyword": k, "n_topics_in_top10": n} for k, n in kw_freq.most_common() if n >= 3]
    )

    named_out = named.copy()
    named_out["n_keywords_to_llm"] = named_out["top_keywords"].fillna("").map(
        lambda s: len([x for x in str(s).split(",") if x.strip()])
    )

    merge_rows = hist.copy()
    merge_rows["n_sources_a"] = merge_rows["sources_a"].map(len)
    merge_rows["n_sources_b"] = merge_rows["sources_b"].map(len)
    merge_rows["n_after"] = merge_rows["n_before"] - 1
    merge_rows["keywords_str"] = merge_rows["keywords"].map(lambda x: ", ".join(x) if isinstance(x, list) else str(x))
    merge_rows["sources_a_str"] = merge_rows["sources_a"].map(lambda x: ",".join(map(str, x)))
    merge_rows["sources_b_str"] = merge_rows["sources_b"].map(lambda x: ",".join(map(str, x)))
    merge_export = merge_rows[
        [
            "n_before",
            "n_after",
            "merge",
            "sources_a_str",
            "sources_b_str",
            "domain",
            "label",
            "reason",
            "keywords_str",
            "fallback",
        ]
    ].copy()
    merge_export["merge"] = merge_export["merge"].map(
        lambda x: ",".join(map(str, x)) if isinstance(x, (list, tuple)) else str(x)
    )
    merge_export = merge_export.rename(columns={"merge": "merged_pair_ids", "keywords_str": "new_keywords"})

    lin_rows = []
    for mid, srcs in lineage.items():
        mrow = merged[merged["topic_id"] == int(mid)].iloc[0]
        src_cities = []
        for s in srcs:
            hit = city[city["bertopic_id"] == int(s)]
            if len(hit):
                src_cities.append(f"{int(s)}:{hit.iloc[0]['top_city']}")
        lin_rows.append(
            {
                "merged_id": int(mid),
                "label": mrow["label"],
                "domain": mrow["domain"],
                "n_source_bertopic": len(srcs),
                "source_bertopic_ids": ", ".join(map(str, srcs)),
                "source_top_cities": "; ".join(src_cities),
                "n_unit_occurrences_merged": int(mrow["count"]),
                "top_keywords": mrow["top_keywords"],
            }
        )
    lin_df = pd.DataFrame(lin_rows).sort_values("merged_id")

    n_geo = int(city["likely_geographic"].sum())
    n_kw_slots = int(kw_df["n_ctfidf_keywords"].sum())
    n_unique_top20 = len({k for ks in kw_df["keywords_top20"] for k in ks.split(" | ") if k})
    n_unique_top10 = len(set(all_kw))
    n_generic_topics = int((kw_df["n_generic_in_top20"] >= 5).sum())

    summary_facts = pd.DataFrame(
        [
            ["documents_prepared", int(doc_report["preparation_stats"]["total_documents"])],
            ["pages", int(doc_report["preparation_stats"]["total_pages"])],
            ["hdbscan_clusters_excl_outlier", int(doc_report["best"]["n_topics"])],
            ["hdbscan_outliers", int(doc_report["best"]["n_outliers"])],
            ["hdbscan_min_cluster_size", int(doc_report["best"]["min_cluster_size"])],
            ["silhouette_cosine", float(doc_report["best"]["silhouette_cosine"])],
            ["param_sweep_configs", int(len(sweep))],
            ["ctfidf_top_k_per_topic", int(ctf_report["top_k"])],
            ["ctfidf_min_tf", int(ctf_report["min_tf"])],
            ["ctfidf_keyword_slots_48x20", n_kw_slots],
            ["unique_keywords_across_top20", n_unique_top20],
            ["unique_keywords_across_top10", n_unique_top10],
            ["units_in_topics", int(ctf_report["join_stats"]["units_in_topics"])],
            ["units_outlier_topic", int(ctf_report["join_stats"]["units_outlier_topic"])],
            ["llm_named_topics", int(len(named))],
            ["llm_keywords_shown_per_topic", 10],
            ["llm_merge_target_k", int(merge_report["target_k"])],
            ["llm_merge_iterations", int(merge_report["merge_iterations"])],
            ["llm_final_topics", int(merge_report["final_topics"])],
            ["clusters_top_city_share_ge_0.60", n_geo],
            ["topics_with_ge5_generic_kw_in_top20", n_generic_topics],
        ],
        columns=["item", "value"],
    )

    # CSVs
    sweep.to_csv(OUT / "A1_hdbscan_param_sweep.csv", index=False, encoding="utf-8-sig")
    kw_df.to_csv(OUT / "A2_48_clusters_keywords_and_city.csv", index=False, encoding="utf-8-sig")
    named_out.to_csv(OUT / "A3_llm_named_48.csv", index=False, encoding="utf-8-sig")
    merge_export.to_csv(OUT / "A4_llm_merge_history.csv", index=False, encoding="utf-8-sig")
    lin_df.to_csv(OUT / "A5_37_lineage.csv", index=False, encoding="utf-8-sig")
    overlap.to_csv(OUT / "A6_keyword_overlap_pairs.csv", index=False, encoding="utf-8-sig")
    shared_kw.to_csv(OUT / "A7_keywords_shared_across_topics.csv", index=False, encoding="utf-8-sig")
    summary_facts.to_csv(OUT / "A0_counts.csv", index=False, encoding="utf-8-sig")
    city.to_csv(OUT / "A2b_city_concentration.csv", index=False, encoding="utf-8-sig")

    # Excel
    wb = Workbook()
    thin = Border(
        left=Side(style="thin", color="D9D9D9"),
        right=Side(style="thin", color="D9D9D9"),
        top=Side(style="thin", color="D9D9D9"),
        bottom=Side(style="thin", color="D9D9D9"),
    )
    note_fill = PatternFill("solid", fgColor="FFF2CC")
    blue = Font(color="0000FF", name="Calibri", size=11)
    black = Font(name="Calibri", size=11)
    title_font = Font(bold=True, name="Calibri", size=16, color="1F4E79")

    ws0 = wb.active
    ws0.title = "00_readme"
    ws0["A1"] = "附录：从文档聚类到 37 主题的过程结果（k37_down_v2）"
    ws0["A1"].font = title_font
    ws0.merge_cells("A1:B1")
    notes = [
        ("数据版本", "impression_units / down_v2；文档聚类 best_mcs65_eom；词表 unit c-TF-IDF"),
        ("聚类对象", "网页文档（非关键词）。关键词是簇形成之后用 adj+noun 单元做 c-TF-IDF 提取的。"),
        ("48 的来源", "HDBSCAN 在选定参数下自动产生的簇数，不是事先指定 K=48。"),
        ("37 的来源", "LLM 在同域约束下从 48 合并 11 次后无法再合，停在 37（目标曾是 25）。"),
        ("地理簇警告", "若某簇 top_city_share≥0.60，更像“同一座城的网页”而不是跨城主题。"),
        ("附件表", "01 计数；02 参数扫描；03 48 簇词+城市；04 LLM 命名；05 合并日志；06 37 谱系；07 词重叠"),
    ]
    ws0["A3"] = "说明"
    ws0["B3"] = "内容"
    style_header(ws0, 2)
    for i, (k, v) in enumerate(notes, start=4):
        ws0[f"A{i}"] = k
        ws0[f"B{i}"] = v
        ws0[f"B{i}"].alignment = Alignment(wrap_text=True)
    ws0.column_dimensions["A"].width = 18
    ws0.column_dimensions["B"].width = 88
    ws0.row_dimensions[1].height = 22
    for r in range(4, 10):
        ws0.row_dimensions[r].height = 36

    ws1 = wb.create_sheet("01_counts")
    ws1["A1"] = "item"
    ws1["B1"] = "value"
    ws1["C1"] = "note"
    style_header(ws1, 3)
    count_notes = {
        "hdbscan_clusters_excl_outlier": "文档簇数（不含离群）",
        "ctfidf_keyword_slots_48x20": "每簇提取 20 个代表词，48×20 个词槽（词可跨簇重复）",
        "llm_named_topics": "LLM 归纳主题名，此时尚未合并",
        "llm_final_topics": "同域合并停止后的主题数",
        "clusters_top_city_share_ge_0.60": "由 03 表公式汇总",
    }
    for i, row in enumerate(summary_facts.itertuples(index=False), start=2):
        ws1[f"A{i}"] = row.item
        item = row.item
        if item == "clusters_top_city_share_ge_0.60":
            ws1[f"B{i}"] = '=COUNTIF(\'03_clusters_kw_city\'!H:H,TRUE())'
            ws1[f"B{i}"].font = black
        elif item == "hdbscan_clusters_excl_outlier":
            ws1[f"B{i}"] = "=COUNTA('03_clusters_kw_city'!A2:A100)"
            ws1[f"B{i}"].font = black
        elif item == "llm_named_topics":
            ws1[f"B{i}"] = "=COUNTA('04_llm_named_48'!A2:A100)"
            ws1[f"B{i}"].font = black
        elif item == "llm_final_topics":
            ws1[f"B{i}"] = "=COUNTA('06_lineage_37'!A2:A100)"
            ws1[f"B{i}"].font = black
        elif item == "llm_merge_iterations":
            ws1[f"B{i}"] = "=COUNTA('05_merge_history'!A2:A50)"
            ws1[f"B{i}"].font = black
        elif item == "param_sweep_configs":
            ws1[f"B{i}"] = "=COUNTA('02_param_sweep'!A2:A200)"
            ws1[f"B{i}"].font = black
        else:
            ws1[f"B{i}"] = row.value
            ws1[f"B{i}"].font = blue
        ws1[f"C{i}"] = count_notes.get(item, "")
    last = 1 + len(summary_facts)
    ws1[f"A{last + 2}"] = "mean_top_city_share"
    ws1[f"B{last + 2}"] = "=AVERAGE('03_clusters_kw_city'!G2:G100)"
    ws1[f"B{last + 2}"].number_format = "0.0%"
    ws1[f"C{last + 2}"] = "48 簇主导城市占比均值"
    ws1[f"A{last + 3}"] = "n_merged_from_gt1_source"
    ws1[f"B{last + 3}"] = "=COUNTIF('06_lineage_37'!D2:D100,\">1\")"
    ws1[f"C{last + 3}"] = "由多于 1 个 BERTopic 簇合并而来的最终主题数"
    ws1.column_dimensions["A"].width = 42
    ws1.column_dimensions["B"].width = 18
    ws1.column_dimensions["C"].width = 52
    ws1["A25"] = "黄色备注：B 列蓝字为原始记录值；黑字为引用其他工作表的公式。"
    ws1["A25"].fill = note_fill

    ws2 = wb.create_sheet("02_param_sweep")
    write_df(ws2, sweep)
    ws2["Q1"] = "is_selected"
    ws2["Q1"].fill = PatternFill("solid", fgColor="1F4E79")
    ws2["Q1"].font = Font(bold=True, color="FFFFFF")
    for i in range(2, len(sweep) + 2):
        ws2[f"Q{i}"] = f'=IF(A{i}="mcs65_eom","SELECTED","")'

    ws3 = wb.create_sheet("03_clusters_kw_city")
    cols = [
        "bertopic_id",
        "label",
        "domain",
        "n_docs",
        "n_cities",
        "top_city",
        "top_city_share",
        "likely_geographic",
        "city_hhi",
        "n_unique_units_in_cluster",
        "n_ctfidf_keywords",
        "n_generic_in_top20",
        "top_keywords",
        "keywords_top20",
    ]
    write_df(ws3, kw_df[cols])
    n = len(kw_df)
    ws3[f"G{n + 3}"] = f"=AVERAGE(G2:G{n + 1})"
    ws3[f"F{n + 3}"] = "mean share"
    ws3[f"G{n + 3}"].number_format = "0.0%"
    for i in range(2, n + 2):
        ws3[f"G{i}"].number_format = "0.0%"
        if ws3[f"H{i}"].value is True:
            ws3[f"H{i}"].fill = PatternFill("solid", fgColor="FCE4D6")

    ws4 = wb.create_sheet("04_llm_named_48")
    write_df(ws4, named_out)

    ws5 = wb.create_sheet("05_merge_history")
    write_df(ws5, merge_export)

    ws6 = wb.create_sheet("06_lineage_37")
    write_df(ws6, lin_df)
    for i in range(2, len(lin_df) + 2):
        if (ws6[f"D{i}"].value or 0) > 1:
            for col in range(1, 8):
                ws6.cell(i, col).fill = PatternFill("solid", fgColor="DDEBF7")

    ws7 = wb.create_sheet("07_kw_overlap")
    write_df(ws7, overlap)
    ws8 = wb.create_sheet("08_shared_keywords")
    write_df(ws8, shared_kw)

    xlsx_path = OUT / "k37_process_appendix.xlsx"
    wb.save(xlsx_path)
    wb.save(REPORT / "k37_process_appendix.xlsx")

    summary = {
        "n_docs": int((assign["topic_id"] >= 0).sum()) + int((assign["topic_id"] < 0).sum()),
        "n_clusters": int(len(city)),
        "n_geo_clusters": n_geo,
        "mean_top_city_share": float(city["top_city_share"].mean()),
        "median_top_city_share": float(city["top_city_share"].median()),
        "n_kw_slots": n_kw_slots,
        "n_unique_top20": n_unique_top20,
        "n_unique_top10": n_unique_top10,
        "n_named": int(len(named)),
        "n_merged": int(len(merged)),
        "n_merge_steps": int(len(hist)),
        "stop_reason": merge_report["stop_reason"],
        "n_final_from_multi_source": int((lin_df["n_source_bertopic"] > 1).sum()),
        "mega_topic_sources": int(lin_df.loc[lin_df["merged_id"] == 0, "n_source_bertopic"].iloc[0]),
        "xlsx": str(xlsx_path),
        "csv_dir": str(OUT),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("geo examples:")
    print(city.sort_values("top_city_share", ascending=False).head(12).to_string(index=False))
    print("low geo (thematic candidates):")
    print(city.sort_values("top_city_share").head(8).to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
