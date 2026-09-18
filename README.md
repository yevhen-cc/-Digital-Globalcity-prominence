# Digital Global City Prominence

Method code for building a **shared topic space** from city web pages and mapping it onto Oxford, Kearney, and GCIM dimensions.

Repository: [https://github.com/yevhen-cc/-Digital-Globalcity-prominence](https://github.com/yevhen-cc/-Digital-Globalcity-prominence)

This repository contains only the **main analysis path**. Plotting, derived tables, and exploratory variants are not included.

## Method

```text
pages
  → extract adj+noun impression units
  → drop slogan-like units
  → embed source sentences (MiniLM, city names masked)
  → UMAP + HDBSCAN (no pre-set K)
  → name topics
  → rank-weighted city–topic scores S_{c,k}
  → online network effect Visibility'_c
  → topic–dimension map M_{k,d} (cosine, τ = 0.20, no Exclusion text)
  → overall_adjusted = overall_S × Visibility'_c vs official indices
```

| Item | Locked setting |
| --- | --- |
| Clustering run | `unit_ctx_enlocal_tr_v1` |
| Selected model | `mcs20_eom` → 68 topics |
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` |
| UMAP seed | 42 |
| Mapping τ | 0.20 |
| Exclusion in \(D_d\) | off (`--no-exclusion`) |

## Layout

```text
src/                 # method scripts
  three_models/      # Oxford / Kearney / GCIM substitution
configs/             # extraction rules and clustering YAML
data/cities.csv      # 50-city list
data/official_scores/  # 01 Oxford, 02 Kearney, 03 GCIM ranks for the 50 cities
data/sample/         # tiny synthetic pages
docs/PIPELINE.md     # commands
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

## Smoke test

```bash
python src/extract_units.py --pages-dir data/sample/pages --run-id sample_v1 --no-update-latest
```

Full corpus commands: [docs/PIPELINE.md](docs/PIPELINE.md).

## Manuscript snippet

```text
Code is available at https://github.com/yevhen-cc/-Digital-Globalcity-prominence
(MIT License). The web corpus is available from the authors upon reasonable request.
```

## License

[MIT](LICENSE)
