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
| Label remaps | `apply_topic_label_remaps.py` |
| Topic–dimension map | `pipeline/map_topics_to_dimensions.py` |
| Official-index scores | `three_models/run_three_models.py` |
| Orchestrator | `run_enlocal_translated_pipeline.py` |

`unit_ctx_common.py`, `run_bertopic_units.py`, `select_best_doc_clustering.py`, and `run_geo_ablation_bertopic.py` are helpers used by clustering (city-name mask and scan metrics), not separate experiments.

Outputs go to `impression_units/output/` on a local working copy.
