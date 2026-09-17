# EXP-007 验证结果（最终）

LLM 提示词原文：[`LLM_PROMPTS.md`](LLM_PROMPTS.md)。  
68 题 lineage 表（SI Table 8 同表头）：[`output/E_topic_lineage/lineage_68.md`](output/E_topic_lineage/lineage_68.md)。

主聚类：`unit_ctx_enlocal_tr_v1`（mcs20_eom，**K=68**）。  
生产映射：MiniLM + τ=0.20 + **不拼 Exclusion**。  



---

## 0. 

| 层 | 指标 | 数字 | 正文怎么写 | 不能写成 |
| --- | --- | --- | --- | --- |
| 抽取 | P_span（过滤后全库） | **0.979**（73,893；CI 0.978–0.980） | 抽出短语几乎都是原句连续片段 | 抽取语义准确率 |
| 抽取 | Rule-filtered vs 词表伪金标准 | P **0.27** / R 0.13；Stop-ngram P 0.08 | 过滤后比通用 n-gram 更准、比 Urban-span 上界召回更低 | 人工准确率 |
| 抽取 | 漏斗 | 147,300 → 73,893（保留 50%）→ fit 8,778 → 68 题 5,616 + 噪声 3,162 | 规模过程 | 准确率 |
| 命名 | Mean match（rater1） | **3.85**；≥3 占 **98.5%**（67/68） | 人工核对展示名 | 聚类切分正确 |
| 命名 | 第二轮 | Mean match 3.81；≥3 占 92.6% | 可作稳健性 | 代替 rater1 |
| 命名 | 两轮完全一致 | 58/68（85%） | 两轮同口 | 用 κ=0.36 说「不一致」 |
| 映射 | τ 主维一致率 | 对 τ∈{0.15,0.20,0.25,0.30} **全为 1.00** | 主维不随阈值改口 | 维选对了 |
| 映射 | 生产软映射 | 存活维 2.3–2.7；Oxford 回退 16% | 支持用 τ=0.20 而非 0.30 | — |
| 映射 | Consist-κ（gpt-4o vs DeepSeek-V3） | Oxford **0.79** / Kearney **0.87** / GCIM **0.84** | 两 LLM 主维高度同口 | 映射正确 |
| 映射 | MiniLM = gpt-4o | 0.32 / 0.75 / 0.63 | Kearney 较齐；Oxford 因无独立文化维而分叉 | MiniLM 算错 |
| 聚类 | 稳定性（已有、非本实验新跑） | 重 embed ARI_nn=1.00；邻域 ≳0.97 | 切分邻域稳健 | — |

---

## 1. 抽取（无人标）

| 集合 | n | unique | P_span | 95% CI |
| --- | ---: | ---: | ---: | --- |
| 原始 | 147,300 | 74,030 | 0.9789 | 0.9782–0.9796 |
| **过滤后（进聚类）** | **73,893** | 36,590 | **0.9786** | 0.9775–0.9796 |

| 方法（4,000 句，Urban 词表伪金标准） | P | R | F1 |
| --- | ---: | ---: | ---: |
| Rule-raw | 0.139 | 0.129 | 0.134 |
| **Rule-filtered** | **0.272** | **0.128** | **0.174** |
| Urban-span（与伪金标准同构，上界） | 1.000 | 1.000 | 1.000 |
| Stop-ngram | 0.079 | 0.289 | 0.124 |



---

## 2. 主题命名（人工；最终打分文件）

**最终文件：** `output/C_naming_human/scores_final.csv`  
列：`topic_id, label_shown, relabeled, match_rater1, match_rater2, pair_mean, exact_agree, note_rater1, note_rater2`  
主口径 **match_rater1**（`label_match_scored1.csv`）。完整 68 卡（含关键词）见 `annotation_sheet.csv`。

| 口径 | Mean match | %≥3 | %=4 | %=2 | %=1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **rater1（正文）** | **3.85** | 98.5%（67/68） | 59 | 1 | 0 |
| rater2 | 3.81 | 92.6%（63/68） | 60 | 5 | 0 |
| 逐题平均 | 3.83 | — | — | — | — |

rater1 唯一 2 分：topic 61 **Public Engagement**。无 1 分。Mean match>3，不必为发文改名。

两轮：完全一致 58/68；跨 3 分线 6 题（Commercial Centers、Environmental Sustainability、Digitalization、Infrastructure Investment、Monumental Interior Architecture、Public Engagement）。四档 κ=0.36 因绝大多数打 4、期望一致率高，**不进正文**。



---

## 3. 主题→维度（无人标）

生产：MiniLM 余弦，τ=0.20，不拼 Exclusion。LLM **不做**生产匹配。

**τ 稳健性（相对 0.20，主维一致率均为 1.00）：**

| 指数 | τ=0.20 回退 | 存活维 | τ=0.15 城 Spearman | τ=0.25 城 Spearman |
| --- | ---: | ---: | ---: | ---: |
| Oxford | 11（16%） | 2.28 | 0.72 | 0.89 |
| Kearney | 0 | 2.74 | 0.88 | 0.82 |
| GCIM | 6（9%） | 2.38 | 0.68 | 0.55 |

**68 题 MiniLM 第一维落点（不是准确率）：** Oxford Environment 24；Kearney Cultural Experience 49；GCIM Cultural+Tech 38。

**gpt-4o vs DeepSeek-V3**（label+keywords+definition/inclusion，温度 0）：

| 指数 | Consist-κ | 主维一致 | Jaccard（主∪次） | MiniLM=gpt-4o |
| --- | ---: | ---: | ---: | ---: |
| Oxford | 0.79 | 60/68（88%） | 0.84 | 0.32 |
| Kearney | 0.87 | 63/68（93%） | 0.73 | 0.75 |
| GCIM | 0.84 | 63/68（93%） | 0.76 | 0.63 |



---

## 4.

**抽取：** Impression units are contiguous token spans of the source sentence (P_span=0.979 on 73,893 filtered occurrences). Relative to a lexicon heuristic, rule+filter is precision-oriented versus stopword n-grams.

**命名：** Two independent 1–4 ratings of the 68 display labels against top keywords gave mean match 3.85 and 3.81 (98.5% and 92.6% ≥3). Exact agreement was 58/68; no label scored 1.

**映射：** Topic–dimension weights are MiniLM cosines, not an LLM classifier. Primary dimension is invariant for τ∈[0.15,0.30]. Two LLMs (gpt-4o, DeepSeek-V3) assigned the same primary dimension for 88–93% of topics (κ=0.79–0.87). MiniLM agrees with gpt-4o on 32%/75%/63% of topics (Oxford/Kearney/GCIM).



## 
