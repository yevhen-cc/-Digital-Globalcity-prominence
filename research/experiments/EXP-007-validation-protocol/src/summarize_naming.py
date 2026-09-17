# -*- coding: utf-8 -*-
"""After annotation_sheet.csv is filled, compute Mean match / %≥3."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SHEET = Path(__file__).resolve().parents[1] / "output" / "C_naming_human" / "annotation_sheet.csv"
OUT = SHEET.with_name("summary.json")


def main() -> None:
    df = pd.read_csv(SHEET)
    scores = pd.to_numeric(df["match_1to4"], errors="coerce")
    n_filled = int(scores.notna().sum())
    if n_filled == 0:
        print("match_1to4 is empty — fill annotation_sheet.csv first")
        return
    vals = scores.dropna()
    summary = {
        "n_topics": int(len(df)),
        "n_scored": n_filled,
        "mean_match": round(float(vals.mean()), 3),
        "pct_ge3": round(float((vals >= 3).mean()), 4),
        "pct_eq1": round(float((vals == 1).mean()), 4),
        "form_ok_auto_rate": round(float(df["form_ok_auto"].mean()), 4) if "form_ok_auto" in df else None,
        "distinct_ok_auto_rate": round(float(df["distinct_ok_auto"].mean()), 4) if "distinct_ok_auto" in df else None,
        "topic_id_score_1": [int(i) for i in df.loc[scores == 1, "topic_id"].tolist()],
    }
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
