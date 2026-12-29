# Digital Global City Prominence

Method code for building a **shared topic space** from city web pages and mapping it onto Oxford, Kearney, and GCIM dimensions.

Repository: [https://github.com/yevhen-cc/-Digital-Globalcity-prominence](https://github.com/yevhen-cc/-Digital-Globalcity-prominence)

This repository contains the **main analysis path**. The expanded experiment's corpus, city roster, benchmark tables, Trends downloads, and results are not included. The existing 50-city reference inputs and synthetic pages are retained.

## Method

```text
pages
  → translate non-English page text, retaining crawl provenance
  → extract and normalize two-token impression units
  → remove boilerplate units and shell pages
  → embed source sentences (MiniLM, city names masked)
  → UMAP + HDBSCAN (no pre-set K)
  → name topics
  → rank-weighted city–topic scores S_{c,k}, with equal source blending
  → calibrate Google Trends batches to an anchor and compute Visibility'_c
  → topic–dimension map M_{k,d} (cosine, τ = 0.20, no Exclusion text)
  → compare semantic, Visibility-only, and adjusted ranks with official indices
```

## Layout

```text
src/                 # method scripts
  three_models/      # Oxford / Kearney / GCIM substitution
configs/             # extraction rules and clustering YAML
data/cities.csv      # 50-city list
data/official_scores/  # 01 Oxford, 02 Kearney, 03 GCIM ranks for the 50 cities
data/sample/         # tiny synthetic pages
docs/PIPELINE.md     # commands, input schemas, and reproducibility notes
```

## Install

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows
.venv/bin/pip install -r requirements.txt       # Linux / macOS
```

Optional LLM topic naming / page translation uses **your** key:

```bash
copy .env.example .env      # Windows
cp .env.example .env        # Linux / macOS
```

Then put `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`, `OPENAI_MODEL`) in `.env`, or export them in the shell. Do not commit `.env`. Without a key, naming falls back to an offline rule.

## Verify the method locally

```bash
python -m unittest discover -s tests -v
python src/run_method_pipeline.py --pages-dir data/sample/pages --cities data/cities.csv --run-id sample_v1 --to-stage filter
```

The synthetic pages exercise extraction and filtering, not statistical replication. For the expanded workflow and the earlier 50-city baseline, see [docs/PIPELINE.md](docs/PIPELINE.md).

## Manuscript snippet

```text
Code is available at https://github.com/yevhen-cc/-Digital-Globalcity-prominence
(MIT License). The web corpus is available from the authors upon reasonable request.
```

## License

[MIT](LICENSE)
