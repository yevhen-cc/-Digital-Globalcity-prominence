# EXP-006 结果（审稿口径）

- **Date:** 2026-09-03
- **标注：** 单人试点 Annotator A，不是双人 κ
- **语料：** `en_plus_local_v1_translated`（英爬 + 译后）
- **数字文件：** `output/reviewer_table.csv` · `output/reviewer_metrics.json`

## 审稿表（主表）

构念：城市印象单元 = 句中连续 2–4 词，修饰语 + 城市对象。  
匹配：放宽（词干 + 中心名词）。  
**R_imp / F1_imp 只在金标准非空的印象句上算**（本批 35 句 / 80 已标句）。

| 方法 | 是什么 | P_imp | 95% CI | R_imp | 95% CI | F1_imp |
|------|--------|------:|--------|------:|--------|-------:|
| **Rule-filtered** | 词典抽取 + 套话过滤（进聚类） | **0.55** | [0.34, 0.74] | 0.21 | [0.12, 0.34] | 0.31 |
| Rule-raw | 仅词典模式 | 0.36 | [0.23, 0.52] | 0.27 | [0.17, 0.40] | 0.31 |
| Urban-span | 尾词 ∈ 城市对象表的 2–4 gram | 0.23 | [0.16, 0.32] | **0.46** | [0.33, 0.60] | 0.31 |
| Stop-ngram | 去停用词 2–3 gram，每句最多 5 条 | 0.13 | [0.09, 0.19] | 0.44 | [0.32, 0.58] | 0.20 |

另报（与句级表独立）：

| 指标 | 点估计 | 95% CI | n |
|------|------:|--------|--:|
| P_span（抽出词是原文连续跨度） | **1.00** | [0.96, 1.00] | 100 unit |
| 全库抽查 P_span（对照截断原句） | 0.977 | — | 2000 / 147300 |
| P_sem 过滤前（unit 样本） | 0.31 | [0.23, 0.41] | 100 |
| P_sem 过滤后（unit 样本） | 0.45 | [0.33, 0.58] | 60 kept |

过滤后 FP 构成：形式错 58%、套话 38%、切分错 4%。

## 比较之后能对审稿人说什么

1. **忠实度可以报。** 抽出短语是原文连续片段（P_span≈1）。
2. **相对通用关键词，过滤后规则更准。** 印象句上 P_imp：0.55 vs Stop-ngram 0.13，CI 不重叠。
3. **过滤提高精确率、压低召回。** raw→filtered：P 0.36→0.55，R 0.27→0.21。符合「宁可漏、不把套话送进聚类」。
4. **绝对精度仍不够论文里写成「抽取已准确」。** 过滤后 unit 级 P_sem=0.45，CI 上界 0.58，低于预设 0.75；句级 F1≈0.31，与 Urban-span 持平（对方召回更高）。
5. **随机网页句上的 R 不要报成主结果。** 多数句没有印象短语；本表已改为条件召回。

## 论文建议表述（可改写）

> Impression units are verbatim 2–4-word spans (P_span = 1.00, 95% CI 0.96–1.00). A modifier–object filter raises precision over the unfiltered rule extractor and over stopword n-grams on impression-bearing sentences (P = 0.55 vs 0.36 vs 0.13). Residual errors are mainly broken syntax and slogan phrases; recall remains limited (R = 0.21). We treat extraction as a high-precision, incomplete index of web impressions, not as exhaustive keyword gold.

## 下一步（若补强）

- 第二标注者，报 κ。
- 按 FP-form 收紧规则后，在**同一 100 unit + 35 印象句**上重算，看 P_sem 是否进入 0.75 区间。
