# -*- coding: utf-8 -*-
"""Post-translation pipeline for en+local corpus (do NOT run until translate finishes).

Steps:
  extract → filter → contextual cluster → LLM name → two-source TopicScore
  → visibility blend → topic-dim map → three models

Does not overwrite unit_ctx_minilm_v1 / unit_ctx_down_v1 / down_v2 /
en_plus_local_v1 (untranslated extract).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from paths import REPO_ROOT as ROOT, PIPE_DIR as PIPE, SRC_DIR, CONFIGS_DIR, THREE_MODELS_DIR, CITIES_CSV, LEGACY_DIR, OFFICIAL_SCORES_DIR

PY = ROOT / ".venv" / "Scripts" / "python.exe"
NINE = THREE_MODELS_DIR

EXTRACT_ID = "en_plus_local_v1_translated"
CLUSTER_ID = "unit_ctx_enlocal_tr_v1"
DOWN_ID = "unit_ctx_enlocal_tr_down_v1"
PAGES = ROOT / "data" / "corpus_en_plus_local_v1_translated" / "pages"
REPORT = ROOT / "data" / "corpus_en_plus_local_v1_translated" / "translate_report.json"


def run(cmd: list[str]) -> None:
    print("\n>>>", " ".join(str(c) for c in cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


def run_if_present(cmd: list[str]) -> None:
    script = Path(cmd[1])
    if not script.exists():
        print("skip (not in method trunk)", script, flush=True)
        return
    run(cmd)


def translation_done() -> tuple[bool, dict]:
    if not REPORT.exists():
        return False, {}
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    stats = rep.get("stats") or {}
    pending = int(stats.get("pending_limit") or 0)
    would = int(stats.get("would_translate") or 0)
    ok = pending == 0 and would == 0 and int(stats.get("pages") or 0) >= 7000
    return ok, rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-stage", choices=["extract", "filter", "cluster", "name", "score", "models"], default="extract")
    ap.add_argument("--source-blend", default="effective_pages", choices=["mixed", "equal", "effective_pages"])
    ap.add_argument("--force", action="store_true", help="Run even if translate_report still has pending pages")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ok, rep = translation_done()
    if not ok and not args.force:
        print("Translation not finished. report=", json.dumps(rep.get("stats"), ensure_ascii=False))
        raise SystemExit(2)

    py = str(PY if PY.exists() else sys.executable)
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("MPLBACKEND", "Agg")

    extract_dir = PIPE / "output" / "runs" / EXTRACT_ID
    units = extract_dir / "units.jsonl"
    filtered = extract_dir / "units_filtered_modobj.jsonl"
    cluster = PIPE / "output" / "bertopic" / "runs" / CLUSTER_ID
    down = PIPE / "output" / "pipeline" / "runs" / DOWN_ID
    named = cluster / "topics_named_modobj.csv"

    stages = ["extract", "filter", "cluster", "name", "score", "models"]
    start = stages.index(args.from_stage)

    if start <= 0:
        run(
            [
                py,
                str(SRC_DIR / "extract_units.py"),
                "--pages-dir",
                str(PAGES),
                "--run-id",
                EXTRACT_ID,
                "--no-update-latest",
            ]
        )
    if start <= 1:
        run(
            [
                py,
                str(SRC_DIR / "filter_units_modobj.py"),
                "--units",
                str(units),
                "--out",
                str(filtered),
            ]
        )
    if start <= 2:
        run(
            [
                py,
                str(SRC_DIR / "select_best_unit_clustering.py"),
                "--run-id",
                CLUSTER_ID,
                "--no-filter",
                "--units",
                str(filtered),
                "--embed-field",
                "sentence",
                "--mask-cities",
            ]
        )
    if start <= 3:
        run([py, str(SRC_DIR / "name_unit_topics_modobj.py"), "--run-dir", str(cluster)])
        llm = cluster / "topics_named_modobj_llm.csv"
        if named.exists():
            llm.write_bytes(named.read_bytes())
    if start <= 4:
        run(
            [
                py,
                str(SRC_DIR / "score_city_topics_from_units.py"),
                "--occurrence",
                str(cluster / "occurrence_topics.jsonl"),
                "--topics-named",
                str(named),
                "--run-id",
                DOWN_ID,
                "--source-blend",
                args.source_blend,
            ]
        )
        vis = down / "05_city_dimension_scores" / "city_visibility.csv"
        run(
            [
                py,
                str(SRC_DIR / "score_city_visibility_by_source.py"),
                "--pages-dir",
                str(PAGES),
                "--out",
                str(vis),
                "--source-blend",
                args.source_blend,
            ]
        )
    if start <= 5:
        run(
            [
                py,
                str(SRC_DIR / "bridge_named_topics_to_merged.py"),
                "--topics-named",
                str(named),
                "--run-id",
                DOWN_ID,
            ]
        )
        # optional 10-dim map (also refreshes topic_keywords_expanded.csv)
        run(
            [
                py,
                str(SRC_DIR / "pipeline" / "map_topics_to_dimensions.py"),
                "--run-id",
                DOWN_ID,
            ]
        )
        viz = down / "viz_enlocal_tr"
        models_out = viz / "three_models"
        run(
            [
                py,
                str(NINE / "run_three_models.py"),
                "--topics-merged",
                str(down / "02_merged" / "topics_merged.csv"),
                "--topic-keywords",
                str(down / "04_topic_dimension_mapping" / "topic_keywords_expanded.csv"),
                "--assignments",
                str(down / "02_merged" / "document_topic_assignments_merged.jsonl"),
                "--city-topic-scores",
                str(down / "03_city_topic_scores" / "city_topic_scores.csv"),
                "--visibility",
                str(down / "05_city_dimension_scores" / "city_visibility.csv"),
                "--output-dir",
                str(models_out),
                "--only",
                "oxford,kearney,gcim",
                "--tau",
                "0.20",
            ]
        )
        corr = viz / "correlation"
        reg = viz / "regression"
        sfx = "__enlocal_tr"
        tag = f"enlocal_tr  ·  translated en+local  ·  {DOWN_ID}"
        run_if_present(
            [
                py,
                str(NINE / "run_dimension_correlations.py"),
                "--models-dir",
                str(models_out),
                "--out",
                str(corr),
                "--skip-net10",
            ]
        )
        run_if_present(
            [
                py,
                str(NINE / "plot_correlation_forest.py"),
                "--src",
                str(corr / "model_dimension_vs_semantic_S.csv"),
                "--fig",
                str(corr / "figures"),
                "--stem-suffix",
                sfx,
                "--tag",
                tag,
            ]
        )
        run_if_present(
            [
                py,
                str(NINE / "run_residual_regression.py"),
                "--models-dir",
                str(models_out),
                "--out",
                str(reg),
            ]
        )
        run_if_present(
            [
                py,
                str(NINE / "plot_residual_figures.py"),
                "--reg",
                str(reg),
                "--fig",
                str(reg / "figures"),
                "--stem-suffix",
                sfx,
                "--tag",
                tag,
            ]
        )
        print("pipeline complete", cluster, down, viz)


if __name__ == "__main__":
    main()
