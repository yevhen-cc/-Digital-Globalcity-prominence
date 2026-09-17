---
title: Pipeline reproduction
created: 2026-09-17
author: AI-assisted
last_updated: 2026-09-17
updated_by: AI-assisted
status: active
---

# Pipeline

Locked paper run: contextual unit clustering `unit_ctx_enlocal_tr_v1` (68 topics) and downstream `unit_ctx_enlocal_tr_down_relabel_v1` / `viz_main_noexcl_ny_v2`.

Run all commands from the repository root. On Windows, `python` below means `.venv\Scripts\python.exe`.

## 1. Corpus

Each city is a JSONL file under a pages directory. Required fields:

| Field | Meaning |
| --- | --- |
| `city_id` | City name matching the 50-city list (file stem is used if missing) |
| `rank` | SERP rank (1 = top result) |
| `url` | Source URL |
| `text` | Page body |
| `language` | e.g. `en` |
| `corpus_source` | `en` or `local` (used when blending two sources) |

The paper corpus is English Google results plus local-language results translated to English (`data/corpus_en_plus_local_v1_translated/pages` in the working archive). That archive is not on GitHub.

A two-city toy set is in `data/sample/pages`.

## 2. Extract and filter units

```bash
python impression_units/src/extract_units.py \
  --pages-dir data/corpus_en_plus_local_v1_translated/pages \
  --run-id en_plus_local_v1_translated \
  --no-update-latest

python impression_units/src/filter_units_modobj.py \
  --units impression_units/output/runs/en_plus_local_v1_translated/units.jsonl
```

Configs: `impression_units/configs/rules.yaml`.

## 3. Contextual clustering (main method)

Embed each unique unit by its source sentence, mask city tokens, mean-pool up to five distinct sentences, UMAP + HDBSCAN scan (no target \(K\)).

```bash
python impression_units/src/select_best_unit_clustering.py --run-id unit_ctx_enlocal_tr_v1
python impression_units/src/name_unit_topics_modobj.py \
  --run-dir impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1
```

Locked scan: `mcs20_eom`, 68 topics. UMAP seed 42. Released labels: `results/topics/topics_named_modobj.csv`.

Orchestrator (extract → models) if the translated corpus is already on disk:

```bash
python impression_units/src/run_enlocal_translated_pipeline.py --from-stage extract
```

## 4. City–topic scores and dimension mapping

```bash
python impression_units/src/score_city_topics_from_units.py
python impression_units/src/pipeline/run_downstream.py \
  --run-id unit_ctx_enlocal_tr_down_relabel_v1 --from-stage 04
```

Rank weight \(w = 1/\log_2(\mathrm{rank}+1)\). Mapping encoder `all-MiniLM-L6-v2`, \(\tau=0.20\). Dimension texts: `9三模型代入与对照/dimensions/*.json`. Exclusion phrases are **not** concatenated into \(D_d\) for the paper display run (`--no-exclusion`).

## 5. Three-model comparison and figures

```bash
python "9三模型代入与对照/run_three_models.py" \
  --topics-merged impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1/02_merged/topics_merged.csv \
  --city-topic-scores impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1/03_city_topic_scores/city_topic_scores.csv \
  --output-dir impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1/viz_main_noexcl_ny_v2/three_models \
  --only oxford,kearney,gcim --tau 0.20 --no-exclusion

python "9三模型代入与对照/run_dimension_correlations.py" \
  --models-dir .../viz_main_noexcl_ny_v2/three_models \
  --out .../viz_main_noexcl_ny_v2/correlation --skip-net10

python "9三模型代入与对照/run_residual_regression.py" \
  --models-dir .../viz_main_noexcl_ny_v2/three_models \
  --out .../viz_main_noexcl_ny_v2/regression

python impression_units/src/plot_fig1_semantic_vs_official.py \
  --models-dir .../viz_main_noexcl_ny_v2/three_models \
  --corr .../viz_main_noexcl_ny_v2/correlation/model_dimension_vs_semantic_S.csv \
  --out-dir .../viz_main_noexcl_ny_v2/figures
```

Replace `...` with `impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1`. Fig.2–3: `plot_fig2_residual_worldmaps.py`, `plot_fig3_residual_topic_prominence.py`.

Headline Spearman values for `overall_S` vs official rank (display run) are stored with the tables in `results/scores/`.

## 6. Historical document-clustering path

The numbered folders (`1bert_topic` … `78…`) and `src/` implement the earlier document-BERTopic → 48 clusters → 37 merged topics path (`down_v2`). That path is **not** the paper’s main 68-topic result. Supplementary write-up of the 48→37 process: `research/reports/si_topic_pipeline/`.

## 7. Validation experiments

- EXP-004: contextual unit vs isolated phrase vs page-chunk — `research/experiments/EXP-004-contextual-unit-clustering/`
- EXP-006: unit extraction evaluation — `research/experiments/EXP-006-unit-extraction-eval/`
- EXP-007: naming and mapping checks — `research/experiments/EXP-007-validation-protocol/`
