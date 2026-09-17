---
title: EXP-005 模型与实现说明（整页 chunk 全编码聚类）
created: 2026-08-25
author: AI-assisted
last_updated: 2026-08-25
updated_by: AI-assisted
status: active
---

# 这一部分用的什么模型、怎么实现

实验 ID：`page_chunk_fullencode_v1`  
目录：`impression_units/output/bertopic/runs/page_chunk_fullencode_v1/`  
脚本：`impression_units/src/run_page_chunk_fullencode.py`

## 1. 模型 / 算法栈

| 步骤 | 模型或算法 | 配置 |
|------|------------|------|
| 文本嵌入 | **sentence-transformers/all-MiniLM-L6-v2** | 本地 HF 缓存加载；mean-pool；L2 归一化；`max_seq_length=256` |
| 降维 | **UMAP** | `n_neighbors=15, n_components=5, min_dist=0, metric=cosine, random_state=42` |
| 聚类 | **HDBSCAN** | 扫描 `eom/leaf` × `mcs=15…100`（步长 5）；无预设主题数 |
| 选模分数 | 与文档扫描相同 | `2×sil + 1.5×(1−outlier) + DBCV − 规模惩罚`（无 \|K−37\|） |
| 主题命名 | **gpt-4o-mini**（OpenAI Chat Completions） | 分批读主题下 keywords，输出 modifier+object |

**最佳聚类参数（扫描选出，非手填）：** `min_cluster_size=85`，`cluster_selection_method=eom` → **51** 个主题。

## 2. 实现流程（对象是「网页文件」，不是 unit 原句）

```text
1last_data.zip 中每页正文
  → 切成约 180 词的 chunk（保证 MiniLM 能完整编码，不截断）
  → 全部 chunk 做 MiniLM 嵌入（38136 条）
  → UMAP 一次 + HDBSCAN 扫描 → 选 mcs85_eom（51 主题）
  → 过滤后的 impression unit（keywords）按「同页 + 文本命中」挂到 chunk/主题
  → LLM 扫描每个主题下的 keywords 起名
  → 按页内 unit 袋计数算 θ / TopicScore（page_chunk_down_v1）
```

与旧「整页当一个 document」的差别：旧法大量整页仍被 MiniLM 截到页首；本实验**每页都切短 chunk**，分段覆盖全文后再聚类。

## 3. 规模与结果摘要

| 项 | 值 |
|----|----|
| 页 | 5000（395 单 chunk / 4605 多 chunk） |
| chunks | 38136 |
| 主题数 | 51 |
| 离群率 | 5.9% |
| keyword 挂接率 | 97.5% |
| LLM 命名 | 51/51（`llm_batched`） |
| TopicScore | `impression_units/output/pipeline/runs/page_chunk_down_v1/03_city_topic_scores/` |

## 4. 关键产物文件

| 文件 | 含义 |
|------|------|
| `chunks.jsonl` | 每个 chunk 的全文与 page/city/rank |
| `embeddings.npy` / `umap_embeddings.npy` | 向量 |
| `chunk_topics.jsonl` | chunk → topic_id |
| `links/keyword_to_topic.csv` | keyword → 主题 |
| `links/topic_to_keywords.csv` | 主题 → keywords |
| `links/occurrence_topics.jsonl` | unit 出现 + chunk + topic |
| `naming/topics_named_modobj_llm.csv` | LLM 主题名 |
| `model_selection_table.csv` / `best_params.json` | 选模 |

## 5. 和其它实验的区别（避免再混）

| Run | 聚类对象 | 嵌入内容 |
|-----|----------|----------|
| `best_mcs65_eom` / `down_v2` | 整页或超长页大块 | 易被 MiniLM 截断页首 |
| `unit_ctx_minilm_v1`（主方案 B） | unique impression unit | unit 的**原句**（遮城市名） |
| `unit_chunk_sent_v1`（误跑对照） | unit 的 source_sentence | 短句，不是整页切分 |
| **`page_chunk_fullencode_v1`（本部分）** | **网页切成的短 chunk** | **chunk 全文** |

本路城纯度中位约 0.97（偏单城网页堆）；跨城、多标签更稳的是 `unit_ctx_minilm_v1`。
