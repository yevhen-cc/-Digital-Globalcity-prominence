# EXP-003: 去城市名 / 城市残差后再聚类（跨城主题对照）

- **Date:** 2026-08-24
- **Status:** planned
- **Owner:** new-chat agent（本会话只定题，不跑）
- **Related:** `research/notes/2026-08-24-distinctive-topic-naming.md` §3C
- **Starter prompt:** `NEW_CHAT_PROMPT.md`（新窗口整段粘贴）

## 1. Motivation

当前 `down_v2` 的 48 个文档簇有 44 个主导城市占比 ≥60%（中位约 98%）。热图对角线是**单城网页堆**，不是跨城主题。改名（`topics_merged_distinctive.csv`）只能让列名诚实，不能让罗马和布拉格分到不同抽象主题，也不能让「街头食物」成为多城共享列。

本实验检验：去掉地理专名（或减去城均值嵌入）后再 HDBSCAN，簇是否变成跨城主题。

## 2. Hypothesis

若在嵌入前遮蔽城市名/地标，或对文档向量做城市残差 \(e_i - \bar{e}_{city(i)}\)，则：

- 簇的主导城市占比中位数会从 ~0.98 明显下降（目标 **< 0.60**）；
- 热图不再是干净对角线，城的 \(N_{\mathrm{eff}}\) 上升、`max_share` 下降；
- 至少出现若干**多城共享**主题（如 street food、public transport、waterfront），其 top-city share < 0.50。

## 3. Variables

| Kind | Name | Values |
|------|------|--------|
| Independent | 地理信息处理 | A 原样（基线） / C1 文本遮蔽 / C2 城市残差嵌入 |
| Dependent | 簇地理纯度、热图集中度、跨城主题数 | 见 §5 |
| Controlled | 语料、SBERT、UMAP、HDBSCAN 主设置 | 与 `best_mcs65_eom` 对齐后再允许小扫描 |

## 4. Method

### Baseline A（只读，禁止覆盖）

- 文档分配：`impression_units/output/doc_bertopic/runs/best_mcs65_eom/document_topic_assignments.jsonl`
- 纯度表：`research/reports/k37-process-appendix/A2b_city_concentration.csv`
- 热图（改名后）：`impression_units/output/pipeline/runs/down_v2/viz_k37/semantic/figures/fig_a_topic_heatmap__k37_distinctive.png`
- 分数：`impression_units/output/pipeline/runs/down_v2/03_city_topic_scores/city_topic_score_matrix.csv`

### Treatment C1 — 文本遮蔽

1. 从 `city_intersection_top150_plus_africa_sa.csv` + 已有 `extract_units.load_city_names` 建词表。
2. 再加常见地标/别名（manhattan, eiffel, petronas, grand bazaar, tower bridge, colosseum…）——**只用于嵌入文本**，评估时仍用真实 `city_id`。
3. 替换为 `[CITY]` / `[PLACE]` 后再 SBERT。
4. UMAP+HDBSCAN：先固定 `mcs=65, eom`（与基线可比）；若超大簇或离群爆炸，再小扫描 mcs。

### Treatment C2 — 城市残差（优先，若 C1 仍很纯）

1. 用**未遮蔽**文本的同一 SBERT 向量。
2. \(e'_i = e_i - \mathrm{mean}_{j \in city(i)} e_j\)，再 L2 归一化。
3. 同样 UMAP+HDBSCAN。

C2 不删地标词，只去掉「该城网页的平均语义」。若地标仍把同城绑在一起，C1+C2 可叠。

### 下游（最小）

簇形成后：unit c-TF-IDF top20 → **全词**起名（沿用 `rename_topics_distinctive.py` 的独有词逻辑，**不要**再用「尽量抽象可跨城」的旧 prompt）→ `score_city_topics` 新 run id → 热图。

**禁止**覆盖 `down_v2/`。新目录例如：

`impression_units/output/pipeline/runs/nocite_v1/`
`impression_units/output/doc_bertopic/runs/nocite_mcs65_eom/`

## 5. Metrics

| Metric | Definition | Better | Target vs A |
|--------|------------|--------|-------------|
| median_top_city_share | 非离群簇主导城市文档占比中位数 | lower | < 0.60（理想 < 0.40） |
| n_geo_clusters | top_city_share ≥ 0.60 的簇数 | lower | 从 44/48 明显下降 |
| median_n_cities | 每簇出现的城市数中位数 | higher | ≥ 5 |
| city_max_share | 热图每城最大 \(S_{c,k}\) 的中位数 | lower | 低于 A 的 ~0.38 |
| city_N_eff | \(\exp(H_c)\) 中位数 | higher | 高于 A |
| n_cross_city_topics | 命名后 top_city_share < 0.50 且可解释的主题数 | higher | ≥ 5 |

失败模式（预先承认）：遮蔽过猛 → 只剩套话簇；残差过猛 → 噪声、离群上升。记录 outlier 比例。

## 6. Commands（新窗口实现时填真实命令）

```text
venv: e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe
语料: 1last_data.zip / 现有 document 表
不要 git commit，除非用户明确要求
```

## 7. Runs

| Run ID | Config | Key metrics | Notes | Artifacts |
|--------|--------|-------------|-------|-----------|
| A_down_v2 | mcs65_eom 原文 | median share ~0.98 | 基线，只读 | `best_mcs65_eom` |
| C1_mask | 待跑 | | | `nocite_v1` |
| C2_residual | 待跑 | | | `residual_v1` |

## 8. Results

待新窗口填写。

## 9. Decision

对照热图并排：A 对角线 vs C 是否出现跨城条带。若 C 纯度仍 >0.80，停止加 LLM 合并，先查遮蔽词表/残差是否生效。
