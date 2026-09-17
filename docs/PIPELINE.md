---
title: Pipeline reproduction
created: 2026-09-17
author: AI-assisted
last_updated: 2026-09-17
updated_by: AI-assisted
status: active
---

# Pipeline

Main method only: contextual unit clustering `unit_ctx_enlocal_tr_v1` (68 topics), then topic–dimension mapping with \(\tau=0.20\) and `--no-exclusion`.

Run from the repository root. On Windows, `python` means `.venv\Scripts\python.exe`.

## 1. Pages

JSONL, one object per line: `city_id`, `rank`, `url`, `text`, `language`, `corpus_source`.

The paper corpus is not in this repository. A two-city toy set is in `data/sample/pages`.

If you start from mixed-language pages, translate first:

```bash
python src/translate_pages_to_en.py
```

## 2. Units and clustering

```bash
python src/extract_units.py \
  --pages-dir data/corpus_en_plus_local_v1_translated/pages \
  --run-id en_plus_local_v1_translated \
  --no-update-latest

python src/filter_units_modobj.py \
  --units impression_units/output/runs/en_plus_local_v1_translated/units.jsonl

python src/select_best_unit_clustering.py --run-id unit_ctx_enlocal_tr_v1
python src/name_unit_topics_modobj.py \
  --run-dir impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1
```

Locked scan: `mcs20_eom`, 68 topics, UMAP seed 42. Configs: `configs/rules.yaml`, `configs/bertopic.yaml`.

One-shot after translation has finished:

```bash
python src/run_enlocal_translated_pipeline.py --from-stage extract
```

## 3. Scores and mapping

```bash
python src/score_city_topics_from_units.py
python src/bridge_named_topics_to_merged.py
python src/apply_topic_label_remaps.py
python src/pipeline/map_topics_to_dimensions.py \
  --run-id unit_ctx_enlocal_tr_down_relabel_v1
python src/three_models/run_three_models.py \
  --topics-merged impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1/02_merged/topics_merged.csv \
  --city-topic-scores impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1/03_city_topic_scores/city_topic_scores.csv \
  --only oxford,kearney,gcim --tau 0.20 --no-exclusion
```

Dimension texts: `src/three_models/dimensions/*.json`. Official ranks: `data/official_scores/`.

The mapping module used by the three-model script is `legacy/topic_dimension_mapping/run_topic_dimension_mapping.py` (threshold, row-normalise, fallback). That file is the mapping definition, not a separate experiment.

Figures, derived ranking tables, and exploratory scripts stay on the working copy and are not part of this repository.
