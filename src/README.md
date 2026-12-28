# Method scripts

Main path only. Parameters are in `../configs/`.

| Step | Script | Writes | Later step that reads it |
| --- | --- | --- | --- |
| Optional translate | `translate_pages_to_en.py` | translated pages | extract |
| Extract units | `extract_units.py` | `units.jsonl` | filter |
| Filter slogans | `filter_units_modobj.py` | `units_filtered_modobj.jsonl` (same folder as `units.jsonl`) | cluster `--units` |
| Contextual HDBSCAN | `select_best_unit_clustering.py` (`--embed-field sentence --mask-cities --no-filter`) | `occurrence_topics.jsonl`, `topics.json` | name, score |
| Name topics | `name_unit_topics_modobj.py` | `topics_named_modobj.csv` | score, three models |
| City–topic scores | `score_city_topics_from_units.py` | `city_topic_scores.csv` | three models |
| Anchored Trends Visibility | `build_anchored_visibility.py` | `city_visibility.csv`, batch bridge factors | three models (`--visibility`) |
| Visibility baselines | `score_city_visibility_by_source.py`; `build_trends_visibility.py` (already comparable series) | `city_visibility.csv` | three models (`--visibility`) |
| Official-index scores | `three_models/run_three_models.py` | model comparison tables | — |
| Orchestrator | `run_method_pipeline.py` | runs the expanded workflow with caller-provided inputs | — |

`unit_ctx_common.py` holds the city-name mask, MiniLM encoder, and HDBSCAN selection metrics used by clustering. `pipeline/llm_settings.py` reads **your** `OPENAI_API_KEY` from the environment or a local `.env` (copy `.env.example`).

Outputs go to `impression_units/output/` on a local working copy.
