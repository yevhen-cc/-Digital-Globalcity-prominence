# EXP-005: 整页切 chunk 全量编码再聚类

- **Date:** 2026-08-25
- **Status:** done
- **澄清：** 与 `unit_chunk_sent_v1`（unit 原句当 chunk）**不是同一实验**。

## 正确对象

每个**网页文件**的正文 → 切成 MiniLM 窗口内可完整编码的短 chunk（约 **180 词**）→ **全部**嵌入 → HDBSCAN。  
聚类用的是页面全文（分段后覆盖），而不是页首截断、也不是孤立 keyword / unit 原句。

## 结果（`page_chunk_fullencode_v1`）

| 项 | 值 |
|----|----|
| 页 | 5000（全部切分；395 页单 chunk，4605 页多 chunk） |
| chunks | **38136** |
| 最佳 | `mcs85_eom` → **51** 主题 |
| selection_score | 2.10 |
| 离群率 | 0.059 |
| keyword 挂接率 | 0.975（49292/50562） |
| LLM 命名 | 51/51 `llm_batched` |
| TopicScore | `pipeline/runs/page_chunk_down_v1/` |

## 产物目录

`impression_units/output/bertopic/runs/page_chunk_fullencode_v1/`

| 路径 | 含义 |
|------|------|
| `chunks.jsonl` | 全部页内 chunk |
| `chunk_topics.jsonl` | chunk → topic |
| `links/` | chunk↔keyword↔topic |
| `naming/topics_named_modobj_llm.csv` | LLM 主题名 |
| `PIPELINE_README.md` | 流程说明 |
| `model_selection_table.csv` | 选模 |

脚本：`impression_units/src/run_page_chunk_fullencode.py`

禁止覆盖：`down_v2`、`best_mcs65_eom`、`unit_ctx_minilm_v1`。

## 注意

页级 chunk 聚类后，多主题页占比可能低于 unit 袋方案（chunk 硬分一簇；同页多 chunk 仍可多主题）。本轮 `share_pages_multi≈0.14`（TopicScore 报告）。主跨城 unit 方案仍是 `unit_ctx_minilm_v1`。
