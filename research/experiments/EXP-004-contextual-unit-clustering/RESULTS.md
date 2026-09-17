# EXP-004 结果摘要（2026-08-25）

## Phase 0 探针

`unit_ctx_probe_v1/probe_report.json`

| 空间 | bazaar↔market | bazaar↔hotel | bazaar↔prix | grand_triple |
|------|---------------|--------------|-------------|--------------|
| 孤立 unit | 0.36 | **0.49** | 0.33 | 失败 |
| 原句+遮城名 | **0.31** | 0.26 | 0.14 | **通过** |

决策：**Go B（MiniLM 原句）**，暂不升 BGE。

## 全量对照

| Arm | Run | K | score | sil | out | city_med | multi | grand_split | 说明 |
|-----|-----|---|-------|-----|-----|----------|-------|-------------|------|
| A 孤立短语 | `unit_select_v1` | 103 | 2.12 | 0.24 | 0.12 | 0.079 | 0.90 | **否**（同 T40） | 基线 |
| B 原句均值≤5 | `unit_ctx_minilm_v1` | **55** | 1.29 | 0.08 | 0.26 | **0.075** | **0.87** | **是** | 主方案，成功标准全过 |
| C 短句簇 | `unit_chunk_sent_v1` | 56 | 0.71 | 0.07 | 0.55 | 0.103 | 0.74 | 是 | 对照；离群高；bazaar 进伊斯兰簇、prix 进海滩簇 |

### B 上 grand* 归属

- `grand bazaar` → T51 购物/市场（与 shopping mall / shopping street）
- `grand hotel` → T12 酒店/客房
- `grand prix` → 离群（−1），不再与 bazaar 同簇
- `food market` / `street market` → 同 T52
- `royal palace` / `imperial palace` → 同 T15

### C 对照结论

短句聚类能拆开 `grand *`，但复合评分与轮廓更差，离群率 0.55；部分主题仍被城/地标语境拉偏（bazaar↔清真寺，prix↔海滩）。**保留 B 为主路径，C 只作对照。**

## 文件入口

见 [`INDEX.md`](INDEX.md)。评测：`eval_exp004.json` 在各 run 目录。

## 下一步

1. ~~对 `unit_ctx_minilm_v1` 做全短语对比命名~~ → **llm_batched 已成功**（Clash 后 API 通；离线备份 `_offline.csv`）
2. ~~按三' 算 θ / TopicScore~~ → `unit_ctx_down_v1`（已用 LLM 标签刷新）
3. ~~人工修订 5 个 label + 六–九~~ → 见下方「下游」
4. 仅当命名后仍大量形容词黏连时，再试 BGE（Phase 2）
5. 可选：画 50×55 热图对照 `down_v2`

### 人工修订 label（2026-08-25）

| topic_id | 旧 | 新 |
|----------|----|----|
| 19 | Sunny Weather | Climate and Weather |
| 30 | Expensive Neighborhoods | Cost and Affordability |
| 2 | Sustainable Development | Environmental Sustainability |
| 29 | Digital Nomads | Digitalization |
| 23 | Safe Space | Urban Safety |

权威表：`topics_named_modobj_llm.csv` → 已同步 `topics_named_modobj.csv`。

## Chunk 全链路（C，已跑通命名）

短句聚类 → `links/`（chunk↔keyword↔topic）→ LLM 命名 56 题 → `chunk_sent_down_v1` TopicScore。  
入口：`impression_units/output/bertopic/runs/unit_chunk_sent_v1/PIPELINE_README.md`。

## 下游（已跑）

| 步骤 | 产物 |
|------|------|
| 命名 | `…/unit_ctx_minilm_v1/topics_named_modobj.csv`（**llm_batched** + 5 处人工修订；离线备份 `_offline.csv`） |
| TopicScore | `impression_units/output/pipeline/runs/unit_ctx_down_v1/03_city_topic_scores/` |
| 桥接（无 merge） | `…/unit_ctx_down_v1/02_merged/topics_merged.csv`（由命名主表生成） |
| 主题→维度 M | `…/unit_ctx_down_v1/04_topic_dimension_mapping/`（通用 10 维桥接，τ=0.30） |
| 城市维度分 | `…/unit_ctx_down_v1/05_city_dimension_scores/`（50 城 × 10 维） |
| **三模型（Oxford/Kearney/GCIM）** | `…/unit_ctx_down_v1/viz_unit55/`（τ=0.20；清单 `MANIFEST.md`、结果 `RESULTS.md`） |

评分口径：θ = 页内 unit 条数归一化；4445 页计分、58 页无已分配 unit、多主题占比 0.873；50 城。未覆盖 `down_v2`。

### 三模型 headline（unit55，overall_S vs 官方）

| 模型 | Spearman ρ | 备注 |
|------|------------|------|
| Oxford | 0.209（p=0.15） | 人力资本分维 ρ=0.46 |
| Kearney | 0.114（p=0.43） | 弱 |
| GCIM 评级序 | 0.243（p=0.09） | 有名次子集 n=38 时 ρ=0.11 |

样例城峰（主主题）：Vienna→Royal Palace；Istanbul→Islamic Art；London/Tokyo→Financial District；New York→Culinary Delights（峰弱 0.07，多主题较平）。
