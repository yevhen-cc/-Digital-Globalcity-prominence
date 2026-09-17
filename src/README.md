# Method scripts

Main path only. Parameters are in `../configs/`.

| Step | Script |
| --- | --- |
| Optional translate | `translate_pages_to_en.py` |
| Extract units | `extract_units.py` |
| Filter slogans | `filter_units_modobj.py` |
| Contextual HDBSCAN | `select_best_unit_clustering.py` |
| Name topics | `name_unit_topics_modobj.py` |
| City–topic scores | `score_city_topics_from_units.py` |
| Visibility | `score_city_visibility_by_source.py` |
| Official-index scores | `three_models/run_three_models.py` |
| Orchestrator | `run_enlocal_translated_pipeline.py` |

`unit_ctx_common.py` holds the city-name mask, MiniLM encoder, and HDBSCAN selection metrics used by clustering. `pipeline/llm_settings.py` is used only for optional LLM naming and translation.

Outputs go to `impression_units/output/` on a local working copy.
