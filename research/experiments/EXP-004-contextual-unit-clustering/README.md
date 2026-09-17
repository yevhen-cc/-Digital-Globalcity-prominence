---
title: EXP-004 情境化 unit 聚类执行方案
created: 2026-08-25
author: AI-assisted
last_updated: 2026-08-25
updated_by: AI-assisted
status: planned
---

# EXP-004: 聚类输入改为情境化语义单元（不是再换算法、也不是整页 chunk）

- **Date:** 2026-08-25
- **Status:** done（Phase 0/1/3 已跑；见 [`RESULTS.md`](RESULTS.md)）
- **Index:** [`INDEX.md`](INDEX.md) · [`COMPARE.md`](COMPARE.md) · [`RESULTS.md`](RESULTS.md)
- **Related:** `impression_units/要求` 一'；`unit_select_v1`；顾问意见「Contextual semantic unit > isolated keyword phrase」
- **禁止覆盖:** `down_v2/`、`best_mcs65_eom/`、`unit_select_v1/`

## 1. Motivation

`unit_select_v1` 已证明：用 **孤立短短语** 做 SBERT 聚类，会被共享形容词黏在一起。典型失败：`grand bazaar` / `grand hotel` / `grand prix` 进同一簇（T40），名字再怎么 LLM 也只是给混簇贴标签。

顾问的两点必须拆开：

1. **不要用 TF-IDF 词面聚 keyword** — 我们已经用的是 MiniLM，不是 TF-IDF；仍失败，说明问题主要在 **输入太短**，不只是算法。
2. **改聚类输入，而不仅仅换模型** — 把 keyword 放回原句再 embed。这与「把每一页切成 500–800 词 chunk 再聚」不是同一件事。

后者会退回原第一步的文档聚类：整段向量仍携带城市专名与页级主题，容易再次变成 **单城网页堆**（`down_v2` 已是 44/48 簇主导城市 ≥60%）。我们要的是跨城、可多标签的 **城市对象主题**（市场、宫殿、街道），不是「伊斯坦布尔那一页」。

## 2. 结论（先定方案，再写步骤）

**主方案（必做）：情境化 unique unit。**  
聚类对象仍是过滤后的 unique impression unit（一页多条 → 自然多主题）。嵌入文本改为该 unit 的 `source_sentence`，而不是 2–4 词的 `unit_text`。

**不作为主方案：整页切长 chunk 再聚类。**  
只作为对照实验 C。若做，chunk 必须是 **句级 / 短窗（约 20–40 词）**，且嵌入前遮蔽城市名；禁止用原第一步的 500–800 词块当主路径。

**模型：先 MiniLM 验证「换输入」是否够用，不够再用 BGE/E5。**  
顾问建议短短语用 BGE/E5 而不是 MiniLM 作最终解。我们的原句中位 **19 词**、最长 54 词，已不是「无语境的 2 词」。先用已缓存的 MiniLM 做探针，避免把「换输入」和「换模型」一次混在一起。若探针上 `grand bazaar` 仍靠近 `grand hotel`，再换 `BAAI/bge-large-en-v1.5` 或 `intfloat/e5-large-v2`。

**先不要对 `unit_select_v1` 的 103 簇做 LLM 命名当主修复。** 混簇命名解决不了输入问题。

## 3. Hypothesis

若对同一批 unique unit 嵌入 **原句**（必要时遮蔽城市名），则：

- `sim(grand bazaar 的原句, food market 的原句) > sim(grand bazaar 的原句, grand hotel 的原句)`；
- 不再出现「grand * 一锅炖」的大簇；
- 簇的主导城市占比中位数仍明显低于文档聚类（目标 **<0.60**，与 EXP-003 同口径）；
- 网页多主题比例仍高（目标 ≥70% 的页有 ≥2 个主题）。

## 4. Variables

| Kind | Name | Values |
|------|------|--------|
| Independent | 嵌入文本 | A 孤立 `unit_text`（已有） / B 原句 / B+ 原句且遮蔽城市名 / C 句级 chunk |
| Independent | 编码器 | MiniLM（基线） / BGE-large 或 E5-large（仅当 B 探针失败） |
| Dependent | 近邻是否按形容词黏连、城市纯度、多标签、可解释 modifier+object |
| Controlled | 过滤规则、freq≥2、UMAP 配置、无目标 K 的 selection_score、禁止覆盖锁定目录 |

## 5. 三种输入的利弊（必须写清）

### A. 孤立短语（现状，基线）

- 对象：`unit_text`（如 `grand bazaar`）
- 已跑：`unit_select_v1`，mcs15_eom，103 主题
- 优点：对象清晰、一页多标签、名字容易是 modifier+object
- 缺点：短短语共享形容词 → 语义偏离（已发生）

### B. 情境化 unit（主方案）

- 对象：**仍是 unique unit**（与 A 相同的 5052 条 freq≥2）
- 嵌入：该 unit 在语料中 **出现次数最多的 `source_sentence`**（过滤后 jsonl 已 100% 有原句）
- 可选加强：对该 unit 最多 5 条互异原句的向量做均值，再 L2 归一化（同一短语多种用法）
- 嵌入前遮蔽：用 50 城名单 + `extract_units.load_city_names` 把句中城市 token 换成 `[CITY]`；**不要**遮蔽 unit 自己的词（Grand Bazaar 必须留下）
- 优点：直接落实「keyword 放回原句」；保留一页=多 unit；算力与 A 同级；原句已在 `units_filtered.jsonl`
- 风险：原句仍可能含地标/城市；故 B+ 遮蔽是默认。遮蔽过猛会丢掉必要地理对象（只遮城名，不遮 palace/bazaar）

### C. 整页切 chunk（对照，非主路径）

- 对象：页内句子或 ≤40 词窗，且该窗至少含一条已过滤 unit
- 不是：500–800 词 / 整页向量（那是 `best_mcs65_eom`，已证明偏单城）
- 用途：检验「不锚定 unit、只按句簇」会不会更好拆混形容词、会不会把城市纯度做差
- 下游：句 → 主题后，页内多句仍可多标签；主题名仍从句内 unit 归纳，不用句本身当 label

## 6. Metrics

| Metric | 定义 | 更好 | 相对 A（unit_select_v1） |
|--------|------|------|-------------------------|
| grand_triple | 上述三对余弦是否满足 bazaar↔market > bazaar↔hotel 且 bazaar↔prix | 满足 | A 不满足（同簇） |
| n_adj_glue_clusters | 人工抽检：簇内 top10 短语主要靠同一个空形容词（grand/beautiful/public…）而对象无关 | 更少 | A 至少 T40 |
| median_top_city_share | 非离群簇主导城市出现占比中位数 | 更低更好，但须 <0.60 | A 约 0.08（已很好，B 不得明显回升到文档簇水平） |
| share_pages_multi | 有 ≥2 个主题的网页比例 | 保持高 | A 约 0.90 |
| n_topics / outlier | 扫描表记录，无目标 K | 不作目标 | 对照即可 |
| name_quality | 簇内短语是否能压成一条真实 modifier+object | 混簇减少后再命名 | 先聚类后命名 |

探针（Phase 0）只算 `grand_triple` 和若干对照对，**不跑全网格 HDBSCAN**。

对照短语对（最少）：

- 应近：grand bazaar ↔ food market / street market；royal palace ↔ imperial palace；narrow streets ↔ pedestrian street
- 应远：grand bazaar ↔ grand hotel；grand bazaar ↔ grand prix；royal palace ↔ public transport

## 7. Method（分阶段，每阶段有 go/no-go）

数据：`impression_units/output/bertopic/runs/unit_select_v1/units_filtered.jsonl`（50562 条，5052 unique freq≥2）。不必重抽 unit。

新 run 目录一律：

`impression_units/output/bertopic/runs/<run-id>/`

建议 id：`unit_ctx_minilm_v1`（主方案 B+MiniLM），失败再 `unit_ctx_bge_v1`。

### Phase 0 — 探针（先做，约数分钟）

对 A 的 `unit_text` 与 B 的 `source_sentence` 各 embed 一次（MiniLM 本地缓存，`HF_HUB_OFFLINE=1`）。

输出：`probe_pairwise.csv`（各对余弦）+ 打印是否满足 grand_triple。

- **Go B：** bazaar 原句明显远离 hotel/prix，靠近 market → 进入 Phase 1，仍用 MiniLM。
- **Go BGE：** 原句仍黏在 grand 上 → Phase 1 改 BGE/E5，仍用原句，不回头用孤立短语。
- **Stop 乱切长 chunk：** 若原句已经分开 grand *，不要上 500 词块。

### Phase 1 — 主方案全量聚类

1. 过滤：沿用 `filter_units_modobj`（已过滤文件可 `--no-filter`）。
2. 每个 unique unit 取众数原句（或 ≤5 句均值）。
3. 遮蔽城市名（B+，默认开）。
4. 嵌入一次 + UMAP 一次 + HDBSCAN 网格（与 `select_best_unit_clustering.py` 相同：eom/leaf × mcs 15–100 步长 5，**无 |K−37|**）。
5. 导出 `topics.json`、`occurrence_topics.jsonl`（unit→簇，页仍是 unit 袋子）。
6. 离线命名：用簇内 **全部** 高频 unit 做对比/独有短语，或 LLM 分批看全部短语；**禁止**只取频次第一名（那是 `topics_named_modobj.csv` 的已知缺陷）。
7. 报告：grand 类簇是否拆开、城市纯度、多标签比例。

成功标准（须同时）：

- grand_triple 在簇归属上成立（bazaar 不与 prix/hotel 同簇）；
- median_top_city_share < 0.60；
- share_pages_multi ≥ 0.70；
- 主题名仍是 modifier+object，且能从簇内短语读出来。

### Phase 2 — 仅当 Phase 1 的 MiniLM 原句仍黏形容词

- 编码器换成 `BAAI/bge-large-en-v1.5`（首选）或 `intfloat/e5-large-v2`（E5 输入需按模型要求加 `query:` / `passage:` 前缀，方案里固定一种）。
- 输入仍是遮蔽后的原句。
- **不要**只把孤立 keyword 换成 BGE 当作「已经听顾问的话」——顾问强调的是输入。

### Phase 3 — 对照 C（可选，Phase 1 成功后可不做）

- 以过滤 unit 的 `source_sentence` 为 document（unique 句），聚类。
- 与 Phase 1 比：混形容词是否更少、城市纯度是否变差。
- 若 C 的城市纯度升回文档簇水平 → 放弃 C，保留 B。

### Phase 4 — 下游（聚类成功之后）

与 `impression_units/要求` 三'–五相同：

- \(\theta_{p,k}=\) 页 p 上落到主题 k 的 unit 数，归一化；**禁止**文档硬簇回退；
- \(w_{c,p}=1/\log_2(\mathrm{rank}+1)\)；
- `TopicScore` 新 run-id，例如 `unit_ctx_down_v1`。

## 8. Commands（实现时填；Phase 0 可先写小脚本）

```powershell
cd E:\code\cyy\OnlineCityWorld
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUNBUFFERED='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:MPLBACKEND='Agg'

# Phase 0 探针（待写 src：probe_unit_context_pairs.py）
.\.venv\Scripts\python.exe impression_units\src\probe_unit_context_pairs.py --units impression_units\output\bertopic\runs\unit_select_v1\units_filtered.jsonl --out impression_units\output\bertopic\runs\unit_ctx_probe_v1

# Phase 1 全量（待将 select_best_unit_clustering.py 扩展 --embed-field sentence --mask-cities）
.\.venv\Scripts\python.exe impression_units\src\select_best_unit_clustering.py --run-id unit_ctx_minilm_v1 --no-filter --units impression_units\output\bertopic\runs\unit_select_v1\units_filtered.jsonl --embed-field sentence --mask-cities
```

Phase 0/1 脚本在本实验批准后编写，不先改 `unit_select_v1` 产物。

## 9. Runs

| Run ID | Config | Key metrics | Notes | Artifacts |
|--------|--------|-------------|-------|-----------|
| unit_select_v1 | A + MiniLM | 103 题；T40 混 grand *；城纯度中位 ~0.08；多标签 0.90 | 基线，只读 | `impression_units/output/bertopic/runs/unit_select_v1/` |
| unit_ctx_probe_v1 | A vs B 成对余弦 | 待跑 | Phase 0 | 待写 |
| unit_ctx_minilm_v1 | B+ MiniLM 扫描 | 待跑 | Phase 1 | 待写 |
| unit_ctx_bge_v1 | B+ BGE | 仅探针失败时 | Phase 2 | 待写 |

## 10. Decision（本方案已拍板、实验未跑）

- **Keep as plan:** 主路径 = 过滤后的 unique unit + **原句嵌入** + 城市名遮蔽 + 无目标 K 扫描。
- **Do not** 用整页长 chunk 替换 unit 作为主聚类对象。
- **Do not** 把 LLM 命名当作对 A 的修复。
- **Iterate:** MiniLM 原句不够再 BGE/E5。
- Next after success: 三' 页权重与 TopicScore。

## 11. References

- 原第一步：`1bert_topic/第一步要求.txt`（整页/长 chunk → 正是本实验要避开的主路径）
- 现行 unit 要求：`impression_units/要求`
- 基线结果：`unit_select_v1/topics_named_modobj.csv`（离线第一名命名，T40=Grand Bazaar 混簇）
- 跨城纯度口径：`research/experiments/EXP-003-crosscity-residual-topics/README.md`
- 顾问：孤立 keyword < 情境化语义单元；短短语最终模型倾向 BGE/E5，本实验用探针决定是否升级
