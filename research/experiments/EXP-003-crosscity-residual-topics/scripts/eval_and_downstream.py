"""
EXP-003 downstream slice after geo-ablation clustering.

cluster assignments
  → city purity table
  → unit c-TF-IDF top20
  → offline distinctive names (no Cultural Heritage / Urban Experiences)
  → identity 'merged' topics (no LLM merge)
  → city-topic scores + heatmap (__residual / __nocite)

Does not overwrite down_v2 or best_mcs65_eom.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
PIPE = ROOT / "impression_units"
SRC = PIPE / "src"
PIPE_SRC = SRC / "pipeline"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPE_SRC))

from rename_topics_distinctive import (  # noqa: E402
    distinctive_map,
    load_ctfidf,
    offline_labels,
)

A_ASSIGN = PIPE / "output" / "doc_bertopic" / "runs" / "best_mcs65_eom" / "document_topic_assignments.jsonl"
A_PURITY = ROOT / "research" / "reports" / "k37-process-appendix" / "A2b_city_concentration.csv"
A_MATRIX = PIPE / "output" / "pipeline" / "runs" / "down_v2" / "03_city_topic_scores" / "city_topic_score_matrix.csv"
UNITS = PIPE / "output" / "latest" / "units.jsonl"


def run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


def py() -> str:
    return str(PY if PY.exists() else sys.executable)


def city_stats(assign_path: Path) -> pd.DataFrame:
    rows = []
    with assign_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            tid = int(o["topic_id"])
            if tid < 0:
                continue
            rows.append(
                {
                    "bertopic_id": tid,
                    "city_name": o.get("city_name") or o.get("city_id"),
                    "city_id": o.get("city_id"),
                }
            )
    df = pd.DataFrame(rows)
    recs = []
    for tid, g in df.groupby("bertopic_id"):
        n = len(g)
        vc = g["city_name"].value_counts()
        top_city, top_n = vc.index[0], int(vc.iloc[0])
        share = top_n / n
        recs.append(
            {
                "bertopic_id": int(tid),
                "n_docs": n,
                "n_cities": int(vc.shape[0]),
                "top_city": top_city,
                "top_city_docs": top_n,
                "top_city_share": round(share, 4),
                "city_hhi": round(float(((vc / n) ** 2).sum()), 4),
                "likely_geographic": share >= 0.60,
            }
        )
    return pd.DataFrame(recs).sort_values("bertopic_id")


def purity_summary(city: pd.DataFrame, outlier_ratio: float | None = None) -> dict:
    shares = city["top_city_share"]
    return {
        "n_clusters": int(len(city)),
        "median_top_city_share": float(shares.median()),
        "mean_top_city_share": float(shares.mean()),
        "n_clusters_share_ge_0.60": int((shares >= 0.60).sum()),
        "n_clusters_share_lt_0.50": int((shares < 0.50).sum()),
        "median_n_cities": float(city["n_cities"].median()),
        "outlier_ratio": outlier_ratio,
    }


def heatmap_city_metrics(matrix_path: Path) -> dict:
    mat = pd.read_csv(matrix_path)
    cols = [c for c in mat.columns if c.startswith("topic_")]
    X = mat[cols].to_numpy(dtype=float)
    row = X.sum(axis=1, keepdims=True)
    P = np.divide(X, row, out=np.zeros_like(X), where=row > 0)
    max_share = P.max(axis=1)
    pclip = np.clip(P, 0, None)
    logp = np.zeros_like(pclip)
    np.log(pclip, out=logp, where=pclip > 0)
    H = -np.sum(pclip * logp, axis=1)
    n_eff = np.exp(H)
    return {
        "city_max_share_median": float(np.median(max_share)),
        "city_max_share_mean": float(np.mean(max_share)),
        "city_N_eff_median": float(np.median(n_eff)),
        "city_N_eff_mean": float(np.mean(n_eff)),
        "n_cities": int(P.shape[0]),
        "n_topics_in_matrix": int(P.shape[1]),
    }


def write_identity_merged(
    topics_initial: Path,
    ctf_json: Path,
    city_csv: Path,
    out_csv: Path,
    lineage_path: Path,
    assignments_src: Path,
    assignments_dst: Path,
) -> list[dict]:
    with topics_initial.open(encoding="utf-8-sig", newline="") as f:
        init_rows = list(csv.DictReader(f))
    ctf = load_ctfidf(ctf_json)
    city = {}
    with city_csv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            city[int(r["bertopic_id"])] = r

    topic_kws = {int(r["topic_id"]): ctf.get(int(r["topic_id"]), []) for r in init_rows}
    dist = distinctive_map(topic_kws)
    records = []
    for row in init_rows:
        tid = int(row["topic_id"])
        kws = topic_kws[tid]
        st = city.get(tid, {"top_city": "?", "top_city_share": "0", "n_docs": "0", "n_cities": "0"})
        rec = {
            "topic_id": tid,
            "old_label": row.get("label") or "",
            "domain": "",
            "n_sources": 1,
            "sources": [
                {
                    "bertopic_id": tid,
                    "top_city": st.get("top_city", "?"),
                    "share": float(st.get("top_city_share") or 0),
                    "n_docs": int(float(st.get("n_docs") or 0)),
                    "keywords": kws,
                }
            ],
            "all_keywords": kws,
            "distinctive": dist[tid],
        }
        records.append(rec)
    labels = offline_labels(records)

    lineage = {str(r["topic_id"]): [int(r["topic_id"])] for r in init_rows}
    lineage_path.write_text(json.dumps(lineage, indent=2), encoding="utf-8")

    out_rows = []
    for row in init_rows:
        tid = int(row["topic_id"])
        kws = topic_kws[tid]
        out = {
            "topic_id": tid,
            "count": row.get("count", ""),
            "label": labels[tid],
            "name": row.get("name", ""),
            "domain": "",
            "top_keywords": ", ".join(kws[:20]),
            "source_bertopic_ids": str(tid),
            "source_original_names": row.get("name", ""),
        }
        for i in range(1, 21):
            out[f"kw_{i}"] = kws[i - 1] if i <= len(kws) else ""
        out_rows.append(out)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(out_rows[0].keys())
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)

    shutil.copyfile(assignments_src, assignments_dst)
    return out_rows


def interpretable_cross_city(city: pd.DataFrame, named: list[dict]) -> pd.DataFrame:
    labels = {int(r["topic_id"]): r["label"] for r in named}
    rows = []
    for r in city.itertuples(index=False):
        if r.top_city_share >= 0.50:
            continue
        lab = labels.get(int(r.bertopic_id), "")
        rows.append(
            {
                "bertopic_id": int(r.bertopic_id),
                "label": lab,
                "top_city": r.top_city,
                "top_city_share": r.top_city_share,
                "n_cities": r.n_cities,
                "n_docs": r.n_docs,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", choices=["residual", "nocite"], required=True)
    ap.add_argument("--doc-run-id", type=str, required=True)
    ap.add_argument("--pipe-run-id", type=str, required=True)
    args = ap.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    doc_dir = PIPE / "output" / "doc_bertopic" / "runs" / args.doc_run_id
    assign = doc_dir / "document_topic_assignments.jsonl"
    if not assign.exists():
        raise SystemExit(f"missing assignments: {assign}")

    exp_out = EXP / "runs" / args.tag
    exp_out.mkdir(parents=True, exist_ok=True)
    fig_dir = EXP / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("1. City purity...")
    city = city_stats(assign)
    city.to_csv(exp_out / "city_concentration.csv", index=False, encoding="utf-8-sig")
    report = json.loads((doc_dir / "report.json").read_text(encoding="utf-8"))
    outlier_ratio = (report.get("best") or {}).get("outlier_ratio")
    pur = purity_summary(city, outlier_ratio)
    print(json.dumps(pur, indent=2))
    (exp_out / "purity_summary.json").write_text(
        json.dumps(pur, indent=2), encoding="utf-8"
    )

    ctf_id = f"{args.doc_run_id}_unit_ctfidf"
    print("2. Unit c-TF-IDF...")
    run(
        [
            py(),
            str(SRC / "represent_unit_ctfidf.py"),
            "--units",
            str(UNITS),
            "--doc-topics",
            str(assign),
            "--run-id",
            ctf_id,
            "--top-k",
            "20",
            "--no-mirror-latest",
        ]
    )
    ctf_json = PIPE / "output" / "topic_repr_unit_ctfidf" / "runs" / ctf_id / "topics.json"

    print("3. Export topics_initial (20 keywords)...")
    run(
        [
            py(),
            str(PIPE_SRC / "export_topics_for_llm.py"),
            "--topics-json",
            str(ctf_json),
            "--run-id",
            args.pipe_run_id,
            "--max-keywords",
            "20",
            "--no-mirror-latest",
        ]
    )
    pipe_dir = PIPE / "output" / "pipeline" / "runs" / args.pipe_run_id
    merged_dir = pipe_dir / "02_merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    print("4. Offline distinctive names + identity merge...")
    named = write_identity_merged(
        pipe_dir / "01_topics_initial" / "topics_initial.csv",
        ctf_json,
        exp_out / "city_concentration.csv",
        merged_dir / "topics_merged.csv",
        merged_dir / "topic_lineage.json",
        assign,
        merged_dir / "document_topic_assignments_merged.jsonl",
    )
    shutil.copyfile(merged_dir / "topics_merged.csv", merged_dir / "topics_merged_distinctive.csv")

    print("5. City-topic scores...")
    run(
        [
            py(),
            str(PIPE_SRC / "score_city_topics.py"),
            "--run-id",
            args.pipe_run_id,
            "--topics-merged",
            str(merged_dir / "topics_merged.csv"),
            "--assignments-merged",
            str(merged_dir / "document_topic_assignments_merged.jsonl"),
            "--topics-initial",
            str(pipe_dir / "01_topics_initial" / "topics_initial.csv"),
            "--lineage",
            str(merged_dir / "topic_lineage.json"),
            "--no-expand-lineage",
            "--no-mirror-latest",
        ]
    )
    matrix = pipe_dir / "03_city_topic_scores" / "city_topic_score_matrix.csv"
    heat = heatmap_city_metrics(matrix)
    print(json.dumps(heat, indent=2))
    (exp_out / "heatmap_city_metrics.json").write_text(
        json.dumps(heat, indent=2), encoding="utf-8"
    )

    print("6. Heatmap...")
    viz = pipe_dir / "viz"
    run(
        [
            py(),
            str(PIPE_SRC / "plot_k37_semantic.py"),
            "--topics",
            str(merged_dir / "topics_merged.csv"),
            "--matrix",
            str(matrix),
            "--out-dir",
            str(viz),
            "--stem-suffix",
            f"__{args.tag}",
            "--tag",
            args.tag,
            "--footer",
            f"EXP-003 {args.tag}  ·  no LLM merge  ·  distinctive offline names",
            "--heatmap-only",
        ]
    )
    src_png = viz / "semantic" / "figures" / f"fig_a_topic_heatmap__{args.tag}.png"
    if src_png.exists():
        shutil.copyfile(src_png, fig_dir / src_png.name)

    cross = interpretable_cross_city(city, named)
    cross.to_csv(exp_out / "cross_city_topics.csv", index=False, encoding="utf-8-sig")

    a_city = pd.read_csv(A_PURITY)
    a_pur = purity_summary(a_city)
    a_heat = heatmap_city_metrics(A_MATRIX)
    a_cross_n = int((a_city["top_city_share"] < 0.50).sum())

    comparison = {
        "A": {
            **a_pur,
            **a_heat,
            "n_cross_city_topics_share_lt_0.50": a_cross_n,
            "note": "NYC distinctive name is honest column label, not a cross-city topic",
        },
        args.tag: {
            **pur,
            **heat,
            "n_cross_city_topics_share_lt_0.50": int(len(cross)),
            "cross_city_labels": cross["label"].tolist() if len(cross) else [],
        },
    }
    (exp_out / "comparison_vs_A.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2, ensure_ascii=False))
    print(f"\nDone. {exp_out}")


if __name__ == "__main__":
    main()
