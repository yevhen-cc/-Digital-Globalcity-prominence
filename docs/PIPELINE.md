# Pipeline

Run from the repository root with the installed environment active. Use Python 3.10 or later. A first clustering or mapping run may download `sentence-transformers/all-MiniLM-L6-v2`. For translation or LLM naming, set your own `OPENAI_API_KEY`, and optionally `OPENAI_MODEL` and `OPENAI_BASE_URL`, in the process environment or the repository-root `.env`. Use already translated pages and `--offline-naming` to run without an LLM.

## Expanded multilingual method

The expanded experiment uses an external roster and external data. The runner is independent of the number of cities. Replace the example paths with your local copies:

```bash
python src/run_method_pipeline.py --run-id multilingual_v1 --raw-pages path/to/source_pages --cities path/to/cities.csv --trends-dir path/to/trends_batches --official-dir path/to/official_scores
```

Use `--pages-dir path/to/translated_pages` **instead of** `--raw-pages` if the pages have already been translated. Use `--to-stage filter` for an extraction/filter check and `--from-stage cluster` to resume a run stopped after filtering. Keep the same inputs and settings when resuming; give comparisons and changed inputs separate run IDs. The runner records stage completion in `impression_units/output/pipeline/runs/<run-id>/method_run.json` and stops on a failed stage. Intermediate output is split across `impression_units/output/runs/<run-id>/`, `impression_units/output/bertopic/runs/<run-id>/`, and `impression_units/output/pipeline/runs/<run-id>/`.

### Input contracts

- Pages: one UTF-8 `.jsonl` file per city; one object per line with `city_id`, `city_name`, `rank` (positive, 1-based), `url`, `text`, `language`, and `corpus_source`. Set the source to `en_crawl` or `local_language_crawl` at collection time. Translation checks the text rather than trusting language tags and preserves the source label. For legacy inputs with no label, translation falls back to the original language tag and scoring treats unknown sources as English; provide explicit provenance for the two-source design.
- City roster: UTF-8 CSV with `City` or `city_name` and a unique `city_id` matching the JSONL. If `city_id` is omitted, anchored Visibility uses the city name with spaces replaced by underscores.
- Trends: one wide UTF-8 CSV per comparison batch, with `Time` or `Date` followed by city-name columns. Use comparable search definitions, geography, time windows and sampling grain. Blank and nonnumeric observations are skipped; zero is retained. The calibrator does not resample or align dates across batches.
- Official benchmarks: one file per model matching `01_oxford*.csv`, `02_kearney*.csv`, and `03_gcim*.csv`. All have `city` matching page `city_name`; the other required fields are Oxford `overall_rank`, `economics_rank`, `human_capital_rank`, `quality_of_life_rank`, `environment_rank`, `governance_rank`; Kearney `gci_rank_2025`; and GCIM `global_rank_in_top150`, `gcim_rating`. A missing GCIM global rank is allowed where a rating exists.

### Method and checks

1. **Translate.** Use script and function-word heuristics to identify text for translation, not as a guarantee of language or fidelity. Preserve crawl source and original text. Retry translations failing the language/format gate; inspect `translate_report.json` before extraction. Model and prompt changes can alter the output.
2. **Extract and filter.** Extract lexicon-based adjective–noun and noun–noun bigrams, normalize selected head variants, and count a normalized unit at most once per page. Remove generic slogans and boilerplate with `filter_units_modobj.py`. Classify listing/utility pages from URL, title and boilerplate; use the same translated pages as input to clustering and scoring. Shell pages do not contribute to either stage.
3. **Cluster and name.** Mask city names in source sentences; encode, average up to five contexts per unit, and reduce with UMAP (`random_state: 42`). Units with at least two occurrences enter the HDBSCAN sweep (by default `min_cluster_size` 15–100 in steps of five, EOM and leaf; capped by the number of eligible units). Rarer units are assigned to the nearest centroid if one exists. Select by silhouette, coverage, DBCV, and size-imbalance criteria, with soft penalties outside 5–150 topics but no target topic count. The clustering stage writes settings, the selection table and the occurrence-to-topic assignments. LLM naming can fall back to rule-based names; inspect its naming report to see which method was used.
4. **Score.** For a page with assigned units, `theta[p,k] = n[p,k] / sum_j n[p,j]`. Aggregate within a city/source by a weighted mean with `w[p] = 1/log2(rank[p]+1)`. With both sources represented, `equal` averages source scores 50/50; a single available source gets full weight. Pages without assigned units are excluded. Compare `--source-blend mixed` or `effective_pages` in separate runs if checking sensitivity to the blend.
5. **Calibrate Visibility.** The default anchor is Beijing; `--baseline first` uses the first anchor-bearing file sorted by filename (or give the exact filename). Each anchor-bearing batch gets `k_b = mean(anchor, baseline) / mean(anchor, b)`. For other batches, use `k_b = calibrated_mean(bridge) / mean(bridge, b)` from a positively calibrated overlap city, preferring New York for the Beijing anchor. If a non-anchor city recurs in anchor-bearing batches, use the series with the most valid observations (first filename on ties); overlap-only batches fill missing cities. `V_c = mean(c,b) * k_b`, and `Visibility'_c = V_c / max_c(V_c)` over calibrated cities including the anchor. Review the saved bridge factors and compare anchor choices or time windows in separate runs; unlinked batches and missing roster cities fail the step.
6. **Map and compare.** Remove topic–dimension cosine similarities below `0.20`, row-normalize the remaining values (fall back to the largest cosine if all cut), and omit Exclusion text. Compute `S[c,d] = sum_k TopicScore[c,k] * M[k,d]`, `overall_S = sum_d w[d] * S[c,d]` and `overall_adjusted = overall_S * Visibility'_c`. Compare semantic-only, Visibility-only, and adjusted ranks against the three benchmarks using matched observations, Spearman, Kendall, and top-ten overlap. GCIM rating ordinals are a separate comparison from available global ranks. The GCIM dimension weights are research assumptions, not official weights.

To reproduce a run, record the Git commit, actual input snapshots, configuration files and CLI options, Python/package versions, MiniLM snapshot, translation/naming model, and UMAP seed. Keep them with the local run outputs. Check city coverage at the page, scoring, Visibility, and official-match stages; comparisons may have different sample sizes. The synthetic smoke test checks plumbing, not the published experiment or its findings.

## Earlier 50-city baseline

The earlier workflow uses `effective_pages` and a page-derived Visibility proxy. The commands below document that baseline; the current extraction rules differ from the original 50-city rules. Use the original commit and matching inputs to reproduce historical numbers.

### 1. Pages

JSONL, one object per line: `city_id`, `city_name`, `rank`, `url`, `text`, `language`, `corpus_source`.

`city_name` must match the official-score `city` column (e.g. `New York`). `corpus_source` is `en_crawl` or `local_language_crawl`; any other value is treated as English for the two-source blend.

The paper corpus is not in this repository. A two-city toy set is in `data/sample/pages`.

If you start from mixed-language pages, translate first:

```bash
python src/translate_pages_to_en.py
```

### 2. Units and clustering

```bash
python src/extract_units.py \
  --pages-dir data/corpus_en_plus_local_v1_translated/pages \
  --run-id en_plus_local_v1_translated \
  --no-update-latest

python src/filter_units_modobj.py \
  --units impression_units/output/runs/en_plus_local_v1_translated/units.jsonl \
  --out impression_units/output/runs/en_plus_local_v1_translated/units_filtered_modobj.jsonl

python src/select_best_unit_clustering.py \
  --run-id unit_ctx_enlocal_tr_v1 \
  --no-filter \
  --units impression_units/output/runs/en_plus_local_v1_translated/units_filtered_modobj.jsonl \
  --embed-field sentence \
  --mask-cities

python src/name_unit_topics_modobj.py \
  --run-dir impression_units/output/bertopic/runs/unit_ctx_enlocal_tr_v1
```

One-shot after translation has finished:

```bash
python src/run_enlocal_translated_pipeline.py --from-stage extract
```

### 3. Scores, Visibility, mapping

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

If you have Google Trends series already on a comparable scale, you can write the same Visibility file instead. This command **does not** calibrate independent batches; use `build_anchored_visibility.py` for that:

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
