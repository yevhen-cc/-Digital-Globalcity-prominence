# -*- coding: utf-8 -*-
"""Redraw all previous figures from 37 LLM-merged topics (down_v2).

Outputs stay under impression_units/output/pipeline/runs/down_v2/viz_k37/
so the older 25-topic figures are not overwritten.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PIPE = Path(__file__).resolve().parents[2]
ROOT = PIPE.parent
TAG = "k37_down_v2"
STEM_SUFFIX = "__k37_down_v2"
FOOTER = "k37_down_v2  ·  37 LLM-merged topics  ·  impression_units/pipeline/runs/down_v2"
RUN = PIPE / "output" / "pipeline" / "runs" / "down_v2"
OUT = RUN / "viz_k37"
NINE = ROOT / "9三模型代入与对照"
PY = ROOT / ".venv" / "Scripts" / "python.exe"


def run(cmd: list[str]) -> None:
    print("\n>>", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def write_provenance(semantic_summary: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "tag": TAG,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_topics": 37,
        "llm_run": "down_v2",
        "do_not_confuse_with": {
            "k25_old_llm": str(ROOT / "2LLM 迭代合并相似主题" / "output" / "topics_merged.csv"),
            "k48_named_unmerged": str(RUN / "02_merged" / "topics_named.csv"),
            "k49_older_unit_ctfidf": str(
                PIPE / "output" / "topic_repr_unit_ctfidf" / "runs" / "full_v1_unit_ctfidf" / "topics.csv"
            ),
        },
        "inputs": {
            "step1_doc_clustering": str(PIPE / "output" / "doc_bertopic" / "runs" / "best_mcs65_eom"),
            "step1_adj_noun_keywords": str(
                PIPE / "output" / "topic_repr_unit_ctfidf" / "runs" / "best_mcs65_eom_unit_ctfidf" / "topics.csv"
            ),
            "llm_merged_topics": str(RUN / "02_merged" / "topics_merged.csv"),
            "city_topic_matrix": str(RUN / "03_city_topic_scores" / "city_topic_score_matrix.csv"),
            "city_topic_scores": str(RUN / "03_city_topic_scores" / "city_topic_scores.csv"),
            "topic_keywords_expanded": str(RUN / "04_topic_dimension_mapping" / "topic_keywords_expanded.csv"),
            "assignments_merged": str(RUN / "02_merged" / "document_topic_assignments_merged.jsonl"),
            "visibility": str(RUN / "05_city_dimension_scores" / "city_visibility.csv"),
        },
        "outputs": {
            "root": str(OUT),
            "semantic_figures": str(OUT / "semantic" / "figures"),
            "three_models": str(OUT / "three_models"),
            "correlation_figures": str(OUT / "correlation" / "figures"),
            "residual_figures": str(OUT / "regression" / "figures"),
        },
        "filename_suffix": STEM_SUFFIX,
        "figure_footer": FOOTER,
        "semantic_summary": semantic_summary,
        "scripts": {
            "semantic": str(PIPE / "src" / "pipeline" / "plot_k37_semantic.py"),
            "three_models": str(NINE / "run_three_models.py"),
            "correlation": str(NINE / "run_dimension_correlations.py"),
            "forest": str(NINE / "plot_correlation_forest.py"),
            "residual": str(NINE / "run_residual_regression.py"),
            "residual_figures": str(NINE / "plot_residual_figures.py"),
        },
    }
    (OUT / "provenance.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_manifest() -> None:
    rows = [
        ("semantic a", f"fig_a_topic_heatmap{STEM_SUFFIX}", "city × 37-topic heatmap"),
        ("semantic b", f"fig_b_pca{STEM_SUFFIX}", "PCA of cities in 37-topic space"),
        ("semantic c", f"fig_c_pca_loadings{STEM_SUFFIX}", "PC1/PC2 top-|loading| topics"),
        ("semantic d", f"fig_d_shannon_entropy{STEM_SUFFIX}", "Shannon entropy of topic mix"),
        ("forest a", f"fig_spearman_forest{STEM_SUFFIX}", "Spearman forest, 3 models"),
        ("forest b", f"fig_pearson_forest{STEM_SUFFIX}", "Pearson forest, 3 models"),
        ("residual a", f"fig_a_heatmap_residual_z{STEM_SUFFIX}", "residual-z heatmap"),
        ("residual b", f"fig_b_residual_z_scatter{STEM_SUFFIX}", "pairwise residual-z scatter"),
        ("residual c", f"fig_c_sign_pattern_counts{STEM_SUFFIX}", "sign-pattern counts"),
        ("residual abc", f"fig_abc_residual_z{STEM_SUFFIX}", "combined residual figure"),
    ]
    lines = [
        "# k37_down_v2 figure manifest",
        "",
        "All files use suffix `__k37_down_v2`. Older 25-topic figures were not overwritten.",
        "",
        "| panel | stem | meaning |",
        "| --- | --- | --- |",
    ]
    for panel, stem, meaning in rows:
        lines.append(f"| {panel} | `{stem}` | {meaning} |")
    lines.append("")
    (OUT / "MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    py = str(PY if PY.exists() else sys.executable)
    sys.path.insert(0, str(PIPE / "src" / "pipeline"))
    from plot_k37_semantic import main as plot_semantic

    print("=== 1/4 semantic a–d ===")
    summary = plot_semantic()

    models_dir = OUT / "three_models"
    print("=== 2/4 three-model mapping from 37 topics ===")
    run(
        [
            py,
            str(NINE / "run_three_models.py"),
            "--topics-merged",
            str(RUN / "02_merged" / "topics_merged.csv"),
            "--topic-keywords",
            str(RUN / "04_topic_dimension_mapping" / "topic_keywords_expanded.csv"),
            "--assignments",
            str(RUN / "02_merged" / "document_topic_assignments_merged.jsonl"),
            "--city-topic-scores",
            str(RUN / "03_city_topic_scores" / "city_topic_scores.csv"),
            "--visibility",
            str(RUN / "05_city_dimension_scores" / "city_visibility.csv"),
            "--output-dir",
            str(models_dir),
            "--only",
            "oxford,kearney,gcim",
        ]
    )

    print("=== 3/4 correlations + forest plots ===")
    corr_dir = OUT / "correlation"
    run(
        [
            py,
            str(NINE / "run_dimension_correlations.py"),
            "--models-dir",
            str(models_dir),
            "--out",
            str(corr_dir),
            "--skip-net10",
        ]
    )
    run(
        [
            py,
            str(NINE / "plot_correlation_forest.py"),
            "--src",
            str(corr_dir / "model_dimension_vs_semantic_S.csv"),
            "--fig",
            str(corr_dir / "figures"),
            "--stem-suffix",
            STEM_SUFFIX,
            "--tag",
            FOOTER,
        ]
    )

    print("=== 4/4 residual regression + figures ===")
    reg_dir = OUT / "regression"
    run(
        [
            py,
            str(NINE / "run_residual_regression.py"),
            "--models-dir",
            str(models_dir),
            "--out",
            str(reg_dir),
        ]
    )
    run(
        [
            py,
            str(NINE / "plot_residual_figures.py"),
            "--reg",
            str(reg_dir),
            "--fig",
            str(reg_dir / "figures"),
            "--stem-suffix",
            STEM_SUFFIX,
            "--tag",
            FOOTER,
        ]
    )

    write_provenance(summary)
    write_manifest()
    print(f"\nDone. tagged outputs -> {OUT}")


if __name__ == "__main__":
    main()
