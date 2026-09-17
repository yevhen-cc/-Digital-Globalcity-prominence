---
title: 三模型代入主题映射与城市计分
created: 2026-08-16
author: AI-assisted
last_updated: 2026-09-04
updated_by: AI-assisted
status: active
---

# 三模型代入第 6 + 第 7–8 步，并与官方结果对照

把原来 10 个通用维度换成各世界城市模型的官方维度，用同一套网页主题分给 50 城打分，再和官方 CSV 比名次/等级。

Word《世界模型时间及简介》里的模型一是 **GaWC 2024**（不是牛津）。牛津是用户另给的 PDF，已作为对照跑完。GaWC 用 `--only gawc` 单独跑，不覆盖牛津/科尔尼/GCIM 的对照表。

## 重跑

牛津 / 科尔尼 / GCIM：

```powershell
e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe `
  "e:\code\cyy\OnlineCityWorld\9三模型代入与对照\run_three_models.py" --tau 0.20
```

GaWC（Word 模型一，单独计分）：

```powershell
e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe `
  "e:\code\cyy\OnlineCityWorld\9三模型代入与对照\run_three_models.py" --only gawc --tau 0.20
```

输入沿用既有产物，不重跑 BERTopic：

| 输入 | 路径 |
| --- | --- |
| 最终主题 | `2LLM 迭代合并相似主题/output/topics_merged.csv` |
| 城市主题分 TopicScore | `345网页、主题和城市之间的关系/output/city_topic_scores.csv` |
| 可见度 Visibility | `78计算城市世界模型维度分值/output/city_visibility.csv` |
| 官方对照 | `research/survey/model_scores_50cities/01–04_*.csv` |

## 方法要点

- \(S_{c,d}=\sum_k \mathrm{TopicScore}_{c,k} M_{k,d}\)
- \(\mathrm{overall\_S}_c=\sum_d w_d S_{c,d}\)
- \(\mathrm{overall\_adjusted}_c=\mathrm{overall\_S}_c \times \mathrm{Visibility}'_c\)
- 预测名次 `pred_rank_S`：50 城内对 overall 降序，1 最好
- 官方名次 `official_overall_rank`：牛津为 1000 城总分名次；科尔尼为 **GCI 2025**（158 城，残差 \(X=159-\mathrm{rank}\)）；2024 名次仍在 `research/survey/model_scores_50cities/02_kearney_gci_gco_2024_50cities.csv`，并写入 `city_vs_official.csv` 的 `gci_rank_2024` 列。GCIM 用评级序 1-S=1 … 3-B=9（前 150 序号对 3-B 多数缺失，故同时报评级相关）
- `official_rank_in50`：把官方全球名次在这 50 城里重排成 1–50
- `mapped_official_rank`：把 `overall_S` 按分位匹配到原始名次数字（分数最高的城映射为样本中最好的官方名次，如牛津的 1；不是把全球名次压成 1–50）

只换官方名次、不重做主题映射：

```powershell
e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe `
  "e:\code\cyy\OnlineCityWorld\9三模型代入与对照\run_three_models.py" `
  --refresh-official --output-dir <three_models目录>
```

补映射（不重跑 embedding）：

```powershell
e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe `
  "e:\code\cyy\OnlineCityWorld\9三模型代入与对照\apply_rank_mapping.py"
```

残差回归（Y=语义分，X=官方名次取反）：

```powershell
e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe `
  "e:\code\cyy\OnlineCityWorld\9三模型代入与对照\run_residual_regression.py"
```

残差图（期刊规范：Arial、PDF 可编辑字体、PNG 600 dpi）：

```powershell
e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe `
  "e:\code\cyy\OnlineCityWorld\9三模型代入与对照\plot_residual_figures.py"
```

图在 `output/regression/figures/`：`fig_a_heatmap_residual_z`、`fig_b_residual_z_scatter`、`fig_c_sign_pattern_counts`，以及合图 `fig_abc_residual_z`（各有 pdf/png）。

分维相关（Pearson / Spearman / 95% CI / p / FDR q）：

```powershell
e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe `
  "e:\code\cyy\OnlineCityWorld\9三模型代入与对照\run_dimension_correlations.py"
```

产物在 `output/correlation/`。主表 `model_dimension_vs_semantic_S.csv`：各模型每一维的网页语义分 \(S_d\) 对照官方地位（牛津用官方分维名次取反；科尔尼/GCIM/GaWC 无公开分维分，用总分或等级序取反）。FDR 为该表全部检验的 BH q。

森林图（点 = Spearman ρ，横线 = 95% CI，右侧 = ρ / p / q）：

```powershell
e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe `
  "e:\code\cyy\OnlineCityWorld\9三模型代入与对照\plot_correlation_forest.py"
```

`output/correlation/figures/fig_spearman_forest.pdf`（Spearman）与 `fig_pearson_forest.pdf`（Pearson，与表中 pearson_r / pearson_p 对齐）。蓝色方块 = 牛津官方分维；灰色圆点 = 总分/等级代理；实心 = 95% CI 不含 0。

**τ = 0.20**（敏感性分析后选定）。官方维度文本与网页主题的余弦相似度整体低于原先 10 维通用定义；τ=0.30 时几乎全部主题回退到单一 argmax，映射退化。τ=0.20 时每主题约保留 1.6–2.0 个维度，回退主题 4–6 个。

GCIM 权重为研究假设 30/30/25/15，不是官网公布值。

## 产出目录

```text
output/
  oxford|kearney|gcim|gawc/
    topic_dimension_mapping_M.csv     主题→维度
    city_scores.csv                   维内 S、加权总分、预测名次
    city_vs_official.csv              与官方名次/等级并排
    comparison_metrics.csv            Spearman / Kendall / Top-10 重叠
  gawc/
    class_mean_S.csv                  按 GaWC 2024 等级汇总 mean S
    dimension_summary.csv
    run_summary.json
  comparison/
    city_ranks_three_models.csv       50 城牛津/科尔尼/GCIM 预测 vs 官方
    comparison_metrics_all.csv
    gawc_city_ranks.csv
    gawc_comparison_metrics.csv
  run_summary.json                    仅三模型那次运行；GaWC 写在 gawc/run_summary.json
```

## 主要结果（τ=0.20，n=50）

下表是最初 25 题通用主题 × **Kearney GCI 2024** 的对照，未随 2025 名次改版重算。当前主报（68 题 relabel，GCI 2025）见 `impression_units/output/pipeline/runs/unit_ctx_enlocal_tr_down_relabel_v1/`。

总分对照见下；**分维度整理**见 `output/comparison/dimension_summary.csv` 与长表 `dimension_city_scores_long.csv`。

| 对照 | Spearman ρ | p | Top-10 重叠 |
| --- | --- | --- | --- |
| 牛津 overall_S vs 官方总分名次 | **0.32** | 0.024 | 3（Boston, Los Angeles, Seattle） |
| 科尔尼 overall_S vs GCI 2024 | 0.02 | 0.92 | 2 |
| GCIM overall_S vs 评级序 | −0.19 | 0.18 | 2 |
| 可见度基线 vs 牛津官方名次 | −0.25 | 0.07 | 2 |

### 分维度：网页语义占比 vs 模型权重

50 城平均 \(S_{c,d}\)（城内语义构成）与官方权重错位明显——网页大量落到文化/环境，而模型把高权重给经济、商业或政治。

**牛津**（唯一有官方分维名次）

| 维度 | 权重 | mean S | vs 官方维名次 ρ | S 最高 5 城 |
| --- | --- | --- | --- | --- |
| 经济 | 30% | 22.0% | −0.07 | Brussels, Abu Dhabi, Paris, Milan, Dubai |
| 人力资本 | 25% | 19.6% | 0.14 | Los Angeles, Houston, Charlotte, Stockholm, Phoenix |
| 生活质量 | 25% | 4.3% | **−0.35** (p=0.014) | Los Angeles, Phoenix, Houston, Seattle, Miami |
| 环境 | 10% | 32.0% | 0.09 | Toronto, Abu Dhabi, Vancouver, Chicago, Munich |
| 治理 | 10% | 22.1% | −0.11 | Istanbul, Prague, Lima, Geneva, Cairo |

**科尔尼 GCI**（无公开分维名次）

| 维度 | 权重 | mean S | S 最高 5 城 |
| --- | --- | --- | --- |
| 商业活动 | 30% | 40.4% | Abu Dhabi, Dubai, Charlotte, Houston, Riyadh |
| 人力资本 | 30% | 7.6% | Los Angeles, Miami, Philadelphia, Seattle, Boston |
| 信息交流 | 15% | 1.7% | Lagos, Seattle, Houston, Phoenix, Atlanta |
| 文化体验 | 15% | 44.1% | Istanbul, Lima, Berlin, Cairo, Milan |
| 政治事务 | 10% | 6.2% | Hong Kong, Taipei, Atlanta, Kuala Lumpur, Boston |

**GCIM**（无公开分维名次）

| 维度 | 权重 | mean S | S 最高 5 城 |
| --- | --- | --- | --- |
| 经济 | 30% | 7.0% | Abu Dhabi, Dubai, Riyadh, Houston, Lagos |
| 政治 | 30% | 21.3% | Hong Kong, Istanbul, Berlin, Cairo, Taipei |
| 文化+科技 | 25% | 56.3% | Prague, Geneva, Lima, Budapest, Oslo |
| 人口 | 15% | 15.4% | Los Angeles, Phoenix, Miami, Houston, Charlotte |

解读：

- 网页语义结构只与牛津指数有弱但显著的同向关系；与科尔尼、GCIM 对不齐。这符合预期：后两者强调企业网络、地缘政治，Google 城市网页更偏旅游/生活。
- 乘上 Visibility 之后牛津相关变负，说明在这 50 城里，网页覆盖量并不追踪牛津排名（可见度高的往往是旅游话语多的城市）。
- 牛津生活质量维显著负相关：网页 QoL 话语高的是美国城市，官方宜居名次靠前的是北欧/德语城市。
- 因此后续若要提高对齐，应改主题空间或维度文本，而不是再放大可见度。

## 预测 Top-5（overall_S）对照官方

- 牛津预测：Los Angeles, Houston, Charlotte, Atlanta, Boston；官方前五（在 50 城内）：New York, London, Paris, Seattle, Melbourne
- 科尔尼预测：Los Angeles, Abu Dhabi, Charlotte, Houston, Miami；官方前五：New York, London, Paris, Tokyo, Singapore
- GCIM 预测：Milan, Kuala Lumpur, Istanbul, Paris, Brussels；官方评级最高：New York (1-S), London/Paris/Tokyo (1-B)

## GaWC 2024（Word 模型一，单独计分）

方法与另外三套相同：τ=0.20，`S_{c,d}=∑ TopicScore_{c,k} M_{k,d}`。维度是互锁网络里的五个高级生产性服务（APS）行业：会计、广告、金融、法律、管理咨询。官网**没有百分比权重**，五行业通过企业样本进入同一网络；等权 20% 只是研究假设。对照用 GaWC 2024 等级序（Alpha++=1 … High Sufficiency=11），不是 GNC 数值。

**等权总分不可用。** TopicScore 与 \(M\) 都是行归一化，五维 \(S\) 之和恒为 1，等权后 `overall_S≈0.2`，50 城名次只是舍入误差。乘可见度后的总分退化成可见度排序。

网页语义约 **60% 落到广告维**（实际多来自欧洲文化/城市生活主题），会计 3%、法律 1.5%、咨询 1.2%。这与 GaWC 用事务所办公室网络测连通度不是同一件事。

| 对照 | Spearman ρ | p | Top-10 重叠 |
| --- | --- | --- | --- |
| 等权 overall_S vs 等级序 | 0.11 | 0.46 | 1（Tokyo；不可解读） |
| APS 核心（剔除广告）vs 等级序 | 0.05 | 0.74 | 2（Dubai, London） |
| 可见度 vs 等级序 | 0.13 | 0.36 | 3（Istanbul, London, Paris） |
| **法律维 vs 等级序** | **0.29** | **0.044** | 3（London, New York, Sydney） |
| **管理咨询维 vs 等级序** | **0.31** | **0.027** | 4（Hong Kong, Istanbul, Singapore, Tokyo） |
| 会计维 vs 等级序 | 0.15 | 0.31 | 3 |
| 金融维 vs 等级序 | 0.00 | 1.00 | 2 |
| 广告维 vs 等级序 | −0.05 | 0.74 | 1 |

法律、咨询两维与官方等级有弱但显著的同向关系；咨询 Top-10 偏亚太枢纽（吉隆坡、新加坡、香港、东京）。APS 核心分反而被凤凰城、夏洛特等美国城市的「金融」网页话语抬高（High Sufficiency / Gamma- 的 mean APS 核心最高），所以合成后对不齐。

产物：`output/gawc/` 与 `output/comparison/gawc_*.csv`。
