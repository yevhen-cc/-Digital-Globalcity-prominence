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
| `data/cities.csv` | 50-city analysis list |
| `data/sample/pages/` | Synthetic JSONL pages for a smoke test |
| `data/official_scores/01_oxford_economics_gci_2025_50cities.csv` | Oxford Economics GCI 2025 ranks for the 50 cities |
| `data/official_scores/02_kearney_gci_gco_2025_50cities.csv` | Kearney GCI / GCO 2025 ranks for the 50 cities |
| `data/official_scores/03_gcim_2025_50cities.csv` | GCIM 2025 ranks for the 50 cities |

## Not in this repository

- English and local-language Google result pages (working archive: `data/corpus_en_plus_local_v1/` and `…_translated/`)
- Google Trends time series (working archive, e.g. `data/google_trends/`; not redistributed). Use `src/build_trends_visibility.py` if you have your own series.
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
