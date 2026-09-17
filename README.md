# Digital Global City Prominence

Code for the paper on **digital global-city prominence**: a shared topic space is built from Google web pages about 50 cities, then mapped onto the official dimensions of world-city models (Oxford Economics Global Cities Index, Kearney Global Cities Index, GCIM).

Repository: [https://github.com/yevhen-cc/-Digital-Globalcity-prominence](https://github.com/yevhen-cc/-Digital-Globalcity-prominence)

## What is released

- Extraction and clustering of **contextual impression units** (adjective–noun phrases in their source sentences)
- Downstream scoring: page weights, city–topic scores \(S_{c,k}\), topic–dimension maps \(M_{k,d}\), city dimension scores
- Comparison with Oxford / Kearney / GCIM, residual maps, and paper figures
- Released tables for the locked 68-topic run (`unit_ctx_enlocal_tr_v1` + `unit_ctx_enlocal_tr_down_relabel_v1` / `viz_main_noexcl_ny_v2`)
- A **synthetic sample corpus** so the extraction step can be smoke-tested without the full crawl

The full web-page corpus is **not** in this repository (copyright and size). Official ranking workbooks remain with their publishers; this repo keeps only the 50-city derived tables used in the paper.

## Main result (paper lock)

| Item | Value |
| --- | --- |
| Cities | 50 (see `city_intersection_top150_plus_africa_sa.csv`) |
| Clustering input | Unique impression units, embedded as masked source sentences (MiniLM) |
| Selected HDBSCAN | `mcs20_eom` → **68 topics** (not a pre-set \(K\)) |
| Downstream run | `unit_ctx_enlocal_tr_down_relabel_v1` |
| Display root | `viz_main_noexcl_ny_v2` (no Exclusion text in \(D_d\); Kearney GCI 2025; NY-anchored visibility) |
| Mapping | `sentence-transformers/all-MiniLM-L6-v2`, \(\tau=0.20\) |
| Random seed | 42 (UMAP / clustering configs) |

## Repository layout

```text
impression_units/src/     # current paper pipeline
impression_units/configs/ # rules, BERTopic, downstream YAML, 10-d ontology
9三模型代入与对照/         # Oxford / Kearney / GCIM / GaWC substitution
src/                      # earlier end-to-end scripts (superseded)
1bert_topic/ … 78…/       # original numbered protocol (historical)
Google_api_new/           # optional SERP / page collection
research/experiments/     # EXP-004 (main method) and validation EXP-006/007
research/survey/model_scores_50cities/  # derived 50-city official scores
results/                  # released tables for the locked run
data/sample/              # tiny synthetic pages for a smoke test
```

Chinese folder names follow the original protocol steps and are kept so existing scripts still run.

## Installation

Python 3.10+ recommended. From the repository root:

```bash
python -m venv .venv
# Windows
.venv\Scripts\pip install -r requirements.txt
# Linux / macOS
.venv/bin/pip install -r requirements.txt
```

Optional LLM naming / merge: copy `.env.example` to `.env` and set `OPENAI_API_KEY`. The released 68 topic labels in `results/topics/` can be used without calling an LLM.

## Quick start (sample pages)

```bash
python impression_units/src/extract_units.py --pages-dir data/sample/pages --run-id sample_v1 --no-update-latest
```

This writes `impression_units/output/runs/sample_v1/units.jsonl`. The sample is too small for clustering; it only checks that extraction runs.

## Reproduce the paper tables

Full reproduction needs the unpublished page corpus (or your own crawl with the same schema). Commands, seeds, and file roles are in [docs/PIPELINE.md](docs/PIPELINE.md).

If you only need the numbers behind the figures, start from `results/` (topic labels, city–official comparisons, dimension correlations).

## Data availability

- **Code:** this repository, MIT License
- **Derived 50-city scores:** `research/survey/model_scores_50cities/` (compiled from public GaWC, Kearney, GCIM, and Oxford Economics releases; see each CSV `source_url`)
- **Web pages and Google Trends series:** available from the authors for academic replication, not redistributed here

## Manuscript snippet

Paste into the paper (Code availability / Data availability):

```text
Code is available at https://github.com/yevhen-cc/-Digital-Globalcity-prominence
(MIT License). Derived 50-city ranking tables are in the repository. The web
corpus is available from the authors upon reasonable request.
```

A slightly longer version is in [docs/CODE_AVAILABILITY.md](docs/CODE_AVAILABILITY.md).

## Citation

See `CITATION.cff`. Please also cite the accompanying paper once the publication details are fixed.

## License

[MIT](LICENSE)
