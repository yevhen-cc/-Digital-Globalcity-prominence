# EXP-004 对照表

更新：2026-08-25（全量跑完）

| Arm | Run ID | K | score | sil | out | city_med | multi | grand_split | grand_glue | Notes |
|-----|--------|---|-------|-----|-----|----------|-------|-------------|------------|-------|
| A isolated | unit_select_v1 | 103 | 2.12 | 0.24 | 0.12 | 0.079 | 0.90 | fail | 2 | bazaar/hotel/prix 同 T40 |
| B sentence mean5 | unit_ctx_minilm_v1 | 55 | 1.29 | 0.08 | 0.26 | 0.075 | 0.87 | **pass** | 3 | bazaar→购物；hotel→住宿；prix 离群 |
| C sent-chunk | unit_chunk_sent_v1 | 56 | 0.71 | 0.07 | 0.55 | 0.103 | 0.74 | pass | 2 | 离群高；bazaar↔伊斯兰；prix↔海滩 |
| Probe | unit_ctx_probe_v1 | — | — | — | — | — | — | sentence pass | — | 决策 Go B |

成功标准（B）：`grand_split` ✓ · `city_med<0.60` ✓ · `multi≥0.70` ✓

详见 [`RESULTS.md`](RESULTS.md)。
