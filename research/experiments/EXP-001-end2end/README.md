# EXP-001: City world-model dimension scoring (end-to-end)

- **Date:** 2026-08-03
- **Status:** running
- **Scheme:** 城市世界模型维度测度流程_20260607
- **Cities:** 50 (`city_intersection_top150_plus_africa_sa.csv`)
- **Corpus:** `1last_data.zip` — 50 × 100 Google result pages (JSONL)

## Hypothesis

Unified topic modeling over Google city web text, followed by rank-weighted aggregation and topic→dimension mapping, yields comparable city scores on world-model dimensions (social identity, daily usage, cultural memory, sensory experience).

## Pipeline

1. E0 audit — corpus ↔ city list alignment
2. E1 preprocess — drop <300 chars; chunk >5000 words
3. E2 BERTopic — one model on all documents
4. E3 LLM merge — deferred until after first BERTopic quality check (optional if K already near target)
5. E4–E7 scoring — page-topic weights, rank weights, mapping, dimension scores

## Dimensions

**Pending.** Official world-model dimension set \(D\) is not listed in the Word
scheme body; do not use unrelated annotation CSVs. Keep `configs/dimensions.yaml`
empty until the research team provides dimension names + definition texts.
E6–E7 wait on that input; E1–E5 do not.

## Success criteria

- All 50 cities share one topic space
- Produce `city_dimension_scores.csv`
- Full commands + configs logged under `runs/`
