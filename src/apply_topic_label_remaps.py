# -*- coding: utf-8 -*-
"""Apply manual topic-label remaps; refresh labeled TopicScore tables.

Does not change TopicScore numbers, clustering, or Visibility.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

CLUSTER = ROOT / "impression_units" / "output" / "bertopic" / "runs" / "unit_ctx_enlocal_tr_v1"
NEW_RUN = (
    ROOT
    / "impression_units"
    / "output"
    / "pipeline"
    / "runs"
    / "unit_ctx_enlocal_tr_down_relabel_v1"
)
SRC_DOWN = (
    ROOT
    / "impression_units"
    / "output"
    / "pipeline"
    / "runs"
    / "unit_ctx_enlocal_tr_down_v1"
)
SRC_TRENDS = (
    ROOT
    / "impression_units"
    / "output"
    / "pipeline"
    / "runs"
    / "unit_ctx_enlocal_tr_down_trends_v1"
)

# User mapping; InfrastructureInvestment → spaced Title Case to match other labels.
REMAPS: dict[str, str] = {
    "Ancient Ruins": "Ancient Heritage",
    "Grand Mosque": "Islamic Heritage and Architecture",
    "Public Parks": "Urban Parks and Gardens",
    "Green Spaces Oasis": "Urban Green Spaces",
    "Gothic Quarter": "Gothic Architecture and Heritage",
    "Underground Tunnels": "Underground Infrastructure and Heritage",
    "Electric Boat": "Urban Water Transport",
    "Smart City Elements": "Smart City Development",
    "Private Investment Project": "Infrastructure Investment",
    "Outdoor Concerts": "Outdoor Cultural Events",
    "Grand Entrance": "Monumental Interior Architecture",
}


def apply_named_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            old = (row.get("label") or "").strip()
            if old in REMAPS:
                row["label"] = REMAPS[old]
            rows.append(row)
    found = {(r.get("label") or "") for r in rows}
    missing = [old for old in REMAPS if REMAPS[old] not in found]
    if missing:
        raise SystemExit(f"remap targets not written: {missing}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return [
        {
            "topic_id": int(r["topic_id"]),
            "old": next(k for k, v in REMAPS.items() if v == r["label"]),
            "new": r["label"],
        }
        for r in rows
        if r.get("label") in REMAPS.values()
        and next((k for k, v in REMAPS.items() if v == r["label"]), None)
    ]


def topic_id_map(named: Path) -> dict[int, tuple[str, str]]:
    """topic_id -> (old_if_remapped or current, new)."""
    out: dict[int, tuple[str, str]] = {}
    inv = {v: k for k, v in REMAPS.items()}
    with named.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            tid = int(row["topic_id"])
            lab = (row.get("label") or "").strip()
            if lab in inv:
                out[tid] = (inv[lab], lab)
            else:
                out[tid] = (lab, lab)
    return out


def relabel_csv_file(path: Path, id_to_new: dict[int, str], old_to_new: dict[str, str]) -> None:
    if not path.exists():
        return
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    new_fields = []
    for col in fieldnames:
        replaced = col
        for old, new in old_to_new.items():
            token = f"_{old}"
            if replaced.endswith(token) or f"_{old}" in replaced:
                replaced = replaced.replace(old, new)
        new_fields.append(replaced)
    out_rows = []
    for row in rows:
        new_row = {}
        for old_c, new_c in zip(fieldnames, new_fields):
            val = row[old_c]
            if old_c == "label" and val in old_to_new:
                val = old_to_new[val]
            new_row[new_c] = val
        if "topic_id" in new_row and new_row["topic_id"] != "":
            tid = int(new_row["topic_id"])
            if "label" in new_row and tid in id_to_new:
                new_row["label"] = id_to_new[tid]
        out_rows.append(new_row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=new_fields)
        w.writeheader()
        w.writerows(out_rows)


def main() -> None:
    named = CLUSTER / "topics_named_modobj.csv"
    with named.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows_in = list(reader)

    inv = {v: k for k, v in REMAPS.items()}
    applied: list[dict] = []
    have_old = False
    for row in rows_in:
        lab = (row.get("label") or "").strip()
        if lab in REMAPS:
            have_old = True
            applied.append(
                {
                    "topic_id": int(row["topic_id"]),
                    "old_label": lab,
                    "new_label": REMAPS[lab],
                    "n_occurrences": int(row.get("n_occurrences") or 0),
                }
            )
        elif lab in inv:
            applied.append(
                {
                    "topic_id": int(row["topic_id"]),
                    "old_label": inv[lab],
                    "new_label": lab,
                    "n_occurrences": int(row.get("n_occurrences") or 0),
                }
            )
    if {a["old_label"] for a in applied} != set(REMAPS):
        have = sorted({a["old_label"] for a in applied})
        raise SystemExit(f"expected {len(REMAPS)} remaps, got {have}")

    if have_old:
        rows: list[dict] = []
        for row in rows_in:
            old = (row.get("label") or "").strip()
            if old in REMAPS:
                row["label"] = REMAPS[old]
            rows.append(row)
        with named.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

        report_path = CLUSTER / "naming_modobj_report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for item in report.get("labels") or []:
            old = (item.get("label") or "").strip()
            if old in REMAPS:
                item["label"] = REMAPS[old]
        report["manual_relabel_2026_08_31"] = applied
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # New run dirs + copy 03 / 05 / keywords extras
    for sub in (
        "keywords",
        "02_merged",
        "03_city_topic_scores",
        "04_topic_dimension_mapping",
        "05_city_dimension_scores",
    ):
        (NEW_RUN / sub).mkdir(parents=True, exist_ok=True)

    import shutil

    for f in (
        "topics.csv",
        "topics.json",
        "topics_named_modobj.csv",
        "topics_named_modobj_llm.csv",
        "naming_modobj_report.json",
        "best_params.json",
        "README_RUN.md",
        "best_explanation.txt",
        "unique_unit_topics.jsonl",
        "embed_meta.json",
        "model_selection_table.csv",
    ):
        src = CLUSTER / f
        if src.exists():
            shutil.copy2(src, NEW_RUN / "keywords" / f)

    for src in (SRC_DOWN / "03_city_topic_scores").iterdir():
        if src.is_file():
            shutil.copy2(src, NEW_RUN / "03_city_topic_scores" / src.name)

    vis_src = SRC_TRENDS / "05_city_dimension_scores"
    if not (vis_src / "city_visibility.csv").exists():
        vis_src = SRC_DOWN / "05_city_dimension_scores"
    vis_file = vis_src / "city_visibility.csv"
    if not vis_file.exists():
        raise SystemExit(f"missing visibility table: {vis_file}")
    shutil.copy2(vis_file, NEW_RUN / "05_city_dimension_scores" / "city_visibility.csv")
    serp = vis_src / "city_visibility_serp.csv"
    if serp.exists():
        shutil.copy2(serp, NEW_RUN / "05_city_dimension_scores" / "city_visibility_serp.csv")

    id_to_new = {a["topic_id"]: a["new_label"] for a in applied}
    old_to_new = {a["old_label"]: a["new_label"] for a in applied}
    score_dir = NEW_RUN / "03_city_topic_scores"
    for name in (
        "city_topic_scores_long.csv",
        "city_topic_scores_by_source.csv",
        "city_topic_scores_mixed_long.csv",
        "city_topic_score_matrix_labeled.csv",
        "city_topic_scores_matrix_labeled.csv",
        "city_topic_scores_mixed_matrix_labeled.csv",
    ):
        relabel_csv_file(score_dir / name, id_to_new, old_to_new)

    used = json.loads((score_dir / "topics_used.json").read_text(encoding="utf-8"))
    for item in used:
        if int(item["topic_id"]) in id_to_new:
            item["label"] = id_to_new[int(item["topic_id"])]
    (score_dir / "topics_used.json").write_text(
        json.dumps(used, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    (NEW_RUN / "label_remaps.json").write_text(
        json.dumps({"remaps": applied, "note": "TopicScore numbers unchanged; M and S re-fit via labels."}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (NEW_RUN / "02_merged" / "document_topic_assignments_merged.jsonl").write_text("", encoding="utf-8")
    print(json.dumps(applied, ensure_ascii=False, indent=2))
    print("named table + new run staged:", NEW_RUN)


if __name__ == "__main__":
    main()
