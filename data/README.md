---
title: Data notes for the public repository
created: 2026-09-17
author: AI-assisted
last_updated: 2026-09-17
updated_by: AI-assisted
status: active
---

# Data

## In this repository

| Path | Contents |
| --- | --- |
| `city_intersection_top150_plus_africa_sa.csv` | 50-city analysis list |
| `data/sample/pages/` | Synthetic JSONL pages for a smoke test |
| `research/survey/model_scores_50cities/` | Derived official scores for those 50 cities |
| `results/` | Released tables from the locked 68-topic run |

## Not in this repository

- English and local-language Google result pages (working archive: `data/corpus_en_plus_local_v1/` and `…_translated/`)
- Google Trends time series (`data/在线关注度/`)
- Embeddings, HDBSCAN models, page–topic JSONL dumps

Page JSONL schema (one object per line):

```json
{
  "city_id": "London",
  "city_name": "London",
  "rank": 1,
  "url": "https://example.org/london",
  "text": "Page body…",
  "language": "en",
  "corpus_source": "en"
}
```

Official ranking CSVs are compilations for the 50-city sample. They are not a substitute for the publishers’ full indices. See the `source_url` column in each file.
