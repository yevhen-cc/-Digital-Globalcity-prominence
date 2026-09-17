# 第 1 步重跑：有意义形容词 BERTopic

## 本轮拍板（2026-08-07）

| 决策 | 选择 |
|------|------|
| LLM 合并（第 2 步） | **本轮不做** |
| 印象词过滤 | **只用黑名单**（不做白名单） |
| 重跑范围 | **只重跑第 1 步** |
| 代表词展示 | **全部**（过滤后全部正分形容词，不截断 top-K） |

## 与旧结果的关系

- **不覆盖** `1bert_topic/`（旧版形容词结果保留对照）
- 本目录为新一轮独立实验：`1bert_topic_meaningful_adj/`
- 下游 `2LLM…` / `345…` / `6…` / `78…` **本轮不重跑**

## 方法摘要

1. 全城统一语料，文档切分规则同 Word 方案  
2. SBERT + UMAP + HDBSCAN 聚类（多组参数选优）  
3. c-TF-IDF **仅形容词**（WordNet）  
4. 再扣 **空壳/无意义形容词黑名单**  
5. 导出每主题**全部**通过过滤的词（按 c-TF-IDF 降序）

## 如何运行

```powershell
cd E:\code\cyy\OnlineCityWorld\1bert_topic_meaningful_adj
..\ .venv\Scripts\python.exe run_bertopic_meaningful_adj.py
```

（若 `.venv` 在项目根目录：）

```powershell
cd E:\code\cyy\OnlineCityWorld
.\.venv\Scripts\python.exe 1bert_topic_meaningful_adj\run_bertopic_meaningful_adj.py
```

## 产出说明（跑完后见 `output/`）

| 文件 | 含义 |
|------|------|
| `README_OUTPUT.md` | 产出速览 |
| `run_summary.json` | 最优参数与规模摘要 |
| `topics_all_keywords.csv` | 主表：每主题全部印象形容词 |
| `topics_all_keywords_long.csv` | 长表：一行一词，便于筛选 |
| `document_topic_assignments.jsonl` | 文档→主题 |
| `hdbscan_param_comparison.csv` | 参数扫描对比 |
| `param_runs/` | 各组参数的主题词 |
| `bertopic_model_best/` | 最优模型 |
| `embeddings.npy` | 文档向量缓存 |
| `documents_prepared.jsonl` | 预处理后的 documents |
| `preparation_stats.json` | 预处理统计 |
| `impression_blacklist.json` | 本轮使用的黑名单（可复现） |
| `run.log` | 运行日志 |
