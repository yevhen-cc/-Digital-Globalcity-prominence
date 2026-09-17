---
title: EXP-007 抽取 / 主题命名 / 语义–维度匹配 验证方案（执行稿）
created: 2026-09-07
author: AI-assisted
last_updated: 2026-09-08
updated_by: AI-assisted
status: active
related:
  - research/experiments/EXP-006-unit-extraction-eval/PLAN.md
  - research/experiments/EXP-006-unit-extraction-eval/指标定义与结果.md
  - research/notes/2026-09-03-keywords-and-68topics-overview.md
  - research/notes/2026-09-04-text-s7-semantic-similarity-calculation.md
  - research/notes/2026-09-02-topic-clustering-trustworthiness.md
---

**最终结果总表（2026-09-08）：** [`RESULTS.md`](RESULTS.md) · 数字 [`output/validation_metrics.json`](output/validation_metrics.json) · 命名最终分 [`output/C_naming_human/scores_final.csv`](output/C_naming_human/scores_final.csv)

# EXP-007：验证方案（已按「1+3 只指标 / 2 做人标」改过）

**你的决定（2026-09-07）：**

| 层 | 做什么 | 不做 |
| --- | --- | --- |
| **1 抽取** | 只报**自动指标**说明效果 | 不再新做人工抽检 / 双人 κ |
| **2 主题命名** | **人工标注** 68 个 LLM label | — |
| **3 语义→维度** | 只报**自动指标**（含两模型一致性 + 鲁棒性） | 不做人标金标准 |

**能写进论文的边界：** 第 2 层可以写「人工核对主题名」。第 1、3 层只能写「忠实度 / 相对基线 / 稳定性 / 模型间一致」，**不能**写成「已由人工验证语义正确」。EXP-006 旧试点数字若要用，须标明 *single-annotator pilot, not re-annotated*。

---

## 1. 抽取（无人标）：用哪些指标、怎么算

规则抽取，金标准语义（P_sem / 召回）本来要人。无人标时改成三组**全自动**指标，另附规模漏斗（不当准确率）。

### 1.1 忠实度（可当「抽得像原文」）

| 指标 | 定义 | 怎么算 | 样本 |
| --- | --- | --- | --- |
| **P_span** | 抽出短语是否为 `source_sentence` 中连续 token | 小写、去空白后字符串匹配；允许连字符 | **全库**过滤后 73,893 条，不必抽样 |

已有对照：试点 100 条 P_span=1.00；全库抽查 2000 条 ≈0.977。无人标可把全库 P_span 写成主数字。

### 1.2 相对效果（无新人标，用启发式「伪金标准」对比方法）

在同一批句上跑四个抽取器，用 **Urban 对象词表**当自动真值代理（尾词 ∈ `URBAN_OBJECT` 的 2–4 gram = 伪金标准）：

| 方法 | 自动 P / R / F1 vs 伪金标准 |
| --- | --- |
| Rule-raw | 词典、不过滤 |
| **Rule-filtered（主方法）** | + `filter_units_modobj` |
| Urban-span | 与伪金标准几乎同构，R 会偏高（上界参考） |
| Stop-ngram | 去停用词 2–3 gram |

**主结论句：** 过滤后精确率高于 Stop-ngram；召回低于 Urban-span（精度优先）。这是方法对比，不是人工语义准确率。

复用脚本：`research/experiments/EXP-006-unit-extraction-eval/src/`，把匹配目标改成词表启发式即可，**不打开标注表**。

### 1.3 过程/规模（漏斗，说明「抽了多少」）

已有、直接引用：147,300 → 73,893 / 36,590 unique → fit 8,778 → 68 题 5,616 + 噪声 3,162。  
过滤保留率、英/译后条数一并进同一张表。

### 1.4 本层交付

```
output/A_extraction_auto/
  p_span_full.json              # 全库 P_span + n
  vs_lexicon_baselines.csv      # 四方法自动 P/R/F1
  funnel.csv                    # 规模漏斗
```

---

## 2. 主题命名（做人标）：如何进行

评的是：**现在的 68 个名字**（`topics_named_modobj.csv`，含人工改名后的展示名；对照列保留 `_llm.csv` 原名）是否能从该题关键词和证据核对回来。  
**不评**聚类切分对不对（那是 ARI，已有）。

### 2.1 你要看的材料（每题一张卡片）

从主聚类 run 自动导出 68 行，标注时**只看这些，不看城名、不看维度**：

| 字段 | 来源 |
| --- | --- |
| topic_id | `topics_named_modobj.csv` |
| label_shown | 展示用最终名 |
| label_llm | `topics_named_modobj_llm.csv`（若与展示名不同，另列，便于知道改过名） |
| kw_1 … kw_10 | 该题 top units |
| evidence_1..3 | 代表句/标题（与 Text S7 `E_k` 相同来源即可） |

脚本可后补；未写脚本前用 Excel 从上述 csv/jsonl 粘贴也可以。

### 2.2 量表（1–4，对齐上篇 Mean match）

问句：**「这个名字是否概括了词表里的核心对象？」**

| 分 | 何时打 |
| --- | --- |
| **4** | 名字几乎就是簇内高频对象（可从 kw 直接读出） |
| **3** | 方向对，略宽或略窄，但不跑题 |
| **2** | 只抓住套话或次要词，丢掉主对象 |
| **1** | 与词表明显不符，或空口号 |

只打整数。不确定就选较低分并在 `note` 写一句。

### 2.3 标注表列（请按此建表）

```text
topic_id | label_shown | match_1to4 | form_ok | distinct_ok | note
```

- **form_ok**（0/1）：是否仍是「修饰语+城市对象」、2–4 词（规则可自动预填，你只改异议）  
- **distinct_ok**（0/1）：是否与其他题撞名/近义（可先自动标余弦>0.85 的对，你确认）  
- **note**：可选

**一人标完全部 68 即可**（主方案）。若有第二人，抽 **20 题**独立标，报 Cohen’s κ（四档可合并为 ≥3 vs ≤2 再算 κ，更稳）。

建议一次坐下来标完，约 **1.5–2 小时**；不要对照地图或官方维度，以免把「命名」和「映射」混在一起。

### 2.4 标完后算什么（自动汇总）

| 指标 | 定义 | 建议怎么写 |
| --- | --- | --- |
| **Mean match** | 68 题 1–4 分的均值 | 主数字 |
| **%≥3** | 打 3 或 4 的比例 | 「可接受命名」占比 |
| **% =1** | 明显不符 | 附录点名这些 topic_id |
| form_ok 率、撞名对数 | 形式/区分度 | 辅报 |

不设必须过线才发论文；有数字即可。若 Mean match <3，再考虑改个别 label（另存版本，不覆盖主 run）。

### 2.5 可选：第二模型 vs ChatGPT（命名一致性，仍无人标决策）

同一输入、温度 0，让 **gpt-4o 或 Claude** 再生成 68 个名字，与现用 `gpt-4o-mini` 比：

| 代号 | 定义 |
| --- | --- |
| **Name-Agree@1** | 两名是否同义（你也可在表里加一列 `alt_same_as_mini` 0/1，68 题很快） |
| **Name-κ** | 上列 0/1 的机会校正，或两模型名嵌入余弦的均值 |

这是「输出统一性」，**不能代替**你的 1–4 分。主文以人工 Mean match 为准。

### 2.6 本层交付

```
output/C_naming_human/
  annotation_sheet.csv          # 你填的表
  summary.json                  # Mean match, %≥3, n=68
  (optional) alt_model_labels.csv
```

---

## 3. 语义→维度匹配（无人标）：用哪些指标、怎么算

生产映射仍是 **MiniLM + τ=0.20 + 无 Exclusion**。无人标就不能报 Hit@1 vs 人。改成：**稳定性 + 两套独立输出是否一致**。

### 3.1 鲁棒性（已有一部分，补齐成一张表）

固定 68 个 \(E_k\)，只改 \(D_d\) 或 τ：

| 扰动 | 指标 |
| --- | --- |
| τ = 0.15 / 0.20 / 0.25 / 0.30 | 行 argmax 一致率；`n_fallback`；城 `overall_S` Spearman |
| \(D_d\) = def / def+inc / def+inc+kw（可选） | 同上 |

**不作为验证：** Exclusion 开 vs 关（先前误拼，正确口径从不拼）。

**解读：** 主维指派在邻域 τ 上不变 = 映射对阈值不敏感。这是稳健性，不是「维选对了」。

### 3.2 两个统一性指标（第二模型 vs ChatGPT）

对每个主题，把 **与人工标注相同的材料**（label + keywords + 该指数各维 definition/inclusion）分别交给：

- **ChatGPT**（建议 gpt-4o，温度 0）  
- **第二模型**（Claude 或另一家，温度 0）

输出：每题 1 个主维 + 0–2 个次维（JSON）。Oxford 68 题为必须；Kearney/GCIM 可同题复用 prompt 换维表。

然后**只比较两模型**，也可再与 MiniLM 的 \(\arg\max_d M_{kd}\) 比：

| 代号 | 定义 | 作用 |
| --- | --- | --- |
| **Consist-κ** | 两 LLM 主维的 Cohen’s κ | 你点名的「输出统一性」之一 |
| **Consist-Jaccard** | 两 LLM「主∪次」集合的平均 Jaccard | 统一性之二 |
| （辅）MiniLM-Agree@1 | MiniLM argmax = ChatGPT 主维的比例 | 嵌入映射与 LLM 是否同向 |

**正文可写：** 两模型主维 κ=…、集合 Jaccard=…；MiniLM 与 ChatGPT 主维一致率为…。  
**不可写：** 因此映射已被验证正确（没有人标就没有真值）。

### 3.3 本层交付

```
output/D_mapping_auto/
  robustness_tau_exclusion.csv
  chatgpt_dimensions.json
  altllm_dimensions.json
  consist_kappa_jaccard.json
  miniml_vs_chatgpt_agree.csv
```

---

## 4. 执行顺序与进度（2026-09-08，已完成）

见总表 [`RESULTS.md`](RESULTS.md)。

```
1. A 抽取自动指标     ✅
2. C 68 题命名两轮    ✅ Mean match 3.85 / 3.81
3. D τ + Consist-κ    ✅ κ 0.79 / 0.87 / 0.84
```

---

## 5. 已拍板

1. 第 2 层只标 **展示名**（两轮均已完成）。  
2. 第 3 层第二模型为 **DeepSeek-V3**，ChatGPT 侧为 **gpt-4o**。  
3. 命名量表为 **1–4**（与本轮 Mean match 一致）。
