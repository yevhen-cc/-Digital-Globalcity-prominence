---
title: Pipeline reproduction
created: 2026-09-17
author: AI-assisted
last_updated: 2026-09-18
updated_by: AI-assisted
status: active
---

# Pipeline

Contextual unit clustering `unit_ctx_enlocal_tr_v1` (68 topics), then topic–dimension mapping with \(\tau=0.20\) and `--no-exclusion`.

Run from the repository root. On Windows, `python` means `.venv\Scripts\python.exe`.

Optional LLM steps (translate, topic names) use **your** key: copy `.env.example` to `.env` and set `OPENAI_API_KEY`. Without a key, naming uses an offline rule; translation will stop.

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

python src/select_best_unit_clustering.py \
  --run-id unit_ctx_enlocal_tr_v1 \
  --no-filter \
  --units impression_units/output/runs/en_plus_local_v1_translated/units_filtered_modobj.jsonl \
  --embed-field sentence \
  --mask-cities

python src/name_unit_topics_modobj.py \
  --run-dir impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1
```

Locked scan: `mcs20_eom`, 68 topics, UMAP seed 42. Configs: `configs/rules.yaml`, `configs/bertopic.yaml`.

One-shot after translation has finished:

```bash
python src/run_enlocal_translated_pipeline.py --from-stage extract
```

## 3. Scores, Visibility, mapping

Each parameter is written to a file, then a later command reads that file.

| Parameter | Computed by | Output file | Used by |
| --- | --- | --- | --- |
| \(S_{c,k}\) (TopicScore) | `score_city_topics_from_units.py` | `…/03_city_topic_scores/city_topic_scores.csv` | `run_three_models.py --city-topic-scores` |
| Visibility'_c (online network effect) | `score_city_visibility_by_source.py` | `…/05_city_dimension_scores/city_visibility.csv` | `run_three_models.py --visibility` |
| \(M_{k,d}\), \(S_{c,d}\), overall_adjusted | `three_models/run_three_models.py` | model output dir | comparison with official ranks |

`overall_adjusted = overall_S × Visibility'_c`.

```bash
python src/score_city_topics_from_units.py \
  --occurrence impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1/occurrence_topics.jsonl \
  --topics-named impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1/topics_named_modobj.csv \
  --run-id unit_ctx_enlocal_tr_down_v1 \
  --source-blend effective_pages

python src/score_city_visibility_by_source.py \
  --pages-dir data/corpus_en_plus_local_v1_translated/pages \
  --out impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_v1/05_city_dimension_scores/city_visibility.csv \
  --source-blend effective_pages

python src/three_models/run_three_models.py \
  --topics-named impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1/topics_named_modobj.csv \
  --city-topic-scores impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_v1/03_city_topic_scores/city_topic_scores.csv \
  --visibility impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_v1/05_city_dimension_scores/city_visibility.csv \
  --only oxford,kearney,gcim --tau 0.20 --no-exclusion
```

If you have Google Trends series locally (not in this repository), you can write the same Visibility file instead:

```bash
python src/build_trends_visibility.py \
  --src data/google_trends \
  --cities impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_v1/03_city_topic_scores/city_topic_scores.csv \
  --out impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_v1/05_city_dimension_scores/city_visibility.csv
```

Then pass that `--out` path to `run_three_models.py --visibility`.

Dimension texts: `src/three_models/dimensions/oxford_oegci.json`, `kearney_gci.json`, `gcim.json`.

Official ranks:

- `data/official_scores/01_oxford_economics_gci_2025_50cities.csv`
- `data/official_scores/02_kearney_gci_gco_2025_50cities.csv`
- `data/official_scores/03_gcim_2025_50cities.csv`

Figures, derived ranking tables, and exploratory scripts stay on the working copy and are not part of this repository.
