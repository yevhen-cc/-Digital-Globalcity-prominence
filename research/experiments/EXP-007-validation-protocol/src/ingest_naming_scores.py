# -*- coding: utf-8 -*-
"""Ingest two human naming score CSVs into EXP-007 output/C_naming_human/."""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "C_naming_human"
SRC1 = Path(r"c:\Users\Lenovo\Downloads\label_match_scored1.csv")
SRC2 = Path(r"c:\Users\Lenovo\Downloads\label_match_scored_second.csv")


def cohen_kappa(x, y) -> float | None:
    x = [int(v) for v in x]
    y = [int(v) for v in y]
    n = len(x)
    po = sum(i == j for i, j in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    labels = set(x) | set(y)
    pe = sum((cx[l] / n) * (cy[l] / n) for l in labels)
    if pe >= 1:
        return 1.0 if po >= 1 else 0.0
    return (po - pe) / (1.0 - pe)


def pack(df: pd.DataFrame, s: pd.Series) -> dict:
    return {
        "n_topics": int(len(s)),
        "n_scored": int(s.notna().sum()),
        "mean_match": round(float(s.mean()), 3),
        "pct_ge3": round(float((s >= 3).mean()), 4),
        "pct_eq4": round(float((s == 4).mean()), 4),
        "pct_eq3": round(float((s == 3).mean()), 4),
        "pct_eq2": round(float((s == 2).mean()), 4),
        "pct_eq1": round(float((s == 1).mean()), 4),
        "n_ge3": int((s >= 3).sum()),
        "n_eq2": int((s == 2).sum()),
        "n_eq1": int((s == 1).sum()),
        "score_counts": {str(int(k)): int(v) for k, v in s.value_counts().sort_index().items()},
        "topic_id_score_2": [int(i) for i in df.loc[s == 2, "topic_id"]],
        "labels_score_2": df.loc[s == 2, "label_shown"].tolist(),
        "topic_id_score_1": [int(i) for i in df.loc[s == 1, "topic_id"]],
        "labels_score_1": df.loc[s == 1, "label_shown"].tolist(),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = pd.read_csv(SRC1, encoding="utf-8-sig")
    b = pd.read_csv(SRC2, encoding="utf-8-sig")
    if len(a) != 68 or len(b) != 68:
        raise SystemExit(f"expected 68 rows, got {len(a)} and {len(b)}")
    shutil.copy2(SRC1, OUT / "label_match_scored1.csv")
    shutil.copy2(SRC2, OUT / "label_match_scored_second.csv")
    a.to_csv(OUT / "annotation_sheet_rater1.csv", index=False, encoding="utf-8-sig")
    b.to_csv(OUT / "annotation_sheet_rater2.csv", index=False, encoding="utf-8-sig")
    a.to_csv(OUT / "annotation_sheet.csv", index=False, encoding="utf-8-sig")

    sa = pd.to_numeric(a["match_1to4"], errors="coerce")
    sb = pd.to_numeric(b["match_1to4"], errors="coerce")
    if sa.isna().any() or sb.isna().any():
        raise SystemExit("missing match_1to4")

    cmp = pd.DataFrame(
        {
            "topic_id": a["topic_id"].astype(int),
            "label_shown": a["label_shown"],
            "relabeled": a["relabeled"],
            "match_rater1": sa.astype(int),
            "match_rater2": sb.astype(int),
            "note_rater1": a["note"].fillna("").astype(str),
            "note_rater2": b["note"].fillna("").astype(str),
        }
    )
    cmp["exact_agree"] = (cmp["match_rater1"] == cmp["match_rater2"]).astype(int)
    cmp["pair_mean"] = (cmp["match_rater1"] + cmp["match_rater2"]) / 2
    cmp.to_csv(OUT / "two_rater_comparison.csv", index=False, encoding="utf-8-sig")

    k4 = cohen_kappa(sa, sb)
    kb = cohen_kappa((sa >= 3).astype(int), (sb >= 3).astype(int))
    dis = cmp.loc[cmp.exact_agree == 0, ["topic_id", "label_shown", "match_rater1", "match_rater2"]]
    bin_dis = cmp.loc[
        (sa >= 3).astype(int) != (sb >= 3).astype(int),
        ["topic_id", "label_shown", "match_rater1", "match_rater2"],
    ]
    notes1 = a.loc[a["note"].fillna("").astype(str).str.strip() != "", ["topic_id", "label_shown", "match_1to4", "note"]]
    notes2 = b.loc[b["note"].fillna("").astype(str).str.strip() != "", ["topic_id", "label_shown", "match_1to4", "note"]]

    p1, p2 = pack(a, sa), pack(b, sb)
    summary = {
        "primary_rater": "rater1 = label_match_scored1.csv",
        "secondary_rater": "rater2 = label_match_scored_second.csv",
        "n_topics": 68,
        "rater1": p1,
        "rater2": p2,
        "pair_mean_match": round(float(cmp["pair_mean"].mean()), 3),
        "exact_agree": round(float(cmp["exact_agree"].mean()), 4),
        "n_exact_agree": int(cmp["exact_agree"].sum()),
        "cohen_kappa_4class": None if k4 is None else round(k4, 4),
        "cohen_kappa_binary_ge3": None if kb is None else round(kb, 4),
        "n_binary_agree_ge3": int(((sa >= 3) == (sb >= 3)).sum()),
        "disagreements_4class": dis.to_dict("records"),
        "disagreements_accept_ge3": bin_dis.to_dict("records"),
        "notes_rater1": notes1.to_dict("records"),
        "notes_rater2": notes2.to_dict("records"),
        "form_ok_auto_rate": round(float(a["form_ok_auto"].mean()), 4),
        "distinct_ok_auto_rate": round(float(a["distinct_ok_auto"].mean()), 4),
        "paper_primary": {
            "mean_match": p1["mean_match"],
            "pct_ge3": p1["pct_ge3"],
            "n": 68,
            "source": "rater1",
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("rater1", "rater2", "pair_mean_match", "exact_agree", "cohen_kappa_4class", "cohen_kappa_binary_ge3", "n_exact_agree")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
