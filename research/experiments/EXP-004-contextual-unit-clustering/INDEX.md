# EXP-004 文件索引（方便定位）

实验根目录：`research/experiments/EXP-004-contextual-unit-clustering/`

## 读什么

| 文件 | 用途 |
|------|------|
| [`README.md`](README.md) | 方案、假设、成功标准、阶段 |
| 本文件 `INDEX.md` | 产物与脚本路径一览 |
| [`COMPARE.md`](COMPARE.md) | A / B / C 对照表 |
| [`RESULTS.md`](RESULTS.md) | 跑完后的结论与 grand* 归属 |

## 脚本（代码在 impression_units，本目录只做入口说明）

| 阶段 | 脚本 | 作用 |
|------|------|------|
| 0 | `impression_units/src/probe_unit_context_pairs.py` | 孤立短语 vs 原句余弦探针 |
| 1 | `impression_units/src/select_best_unit_clustering.py --embed-field sentence --mask-cities` | 情境化 unit 扫描 |
| 3 | `impression_units/src/select_best_sentence_chunks.py` | 对照：unique 短句聚类 |
| 评 | `impression_units/src/eval_unit_clustering_run.py` | 城纯度 / 多标签 / grand 拆分 |
| 共用 | `impression_units/src/unit_ctx_common.py` | 遮蔽城市名、众数原句、句袋构造 |

本目录薄封装：`scripts/*.ps1`（一键命令）。

## 产物目录（均在 bertopic/runs，禁止覆盖 unit_select_v1）

| Run ID | 臂 | 路径 |
|--------|----|------|
| unit_select_v1 | A 基线（只读） | `impression_units/output/bertopic/runs/unit_select_v1/` |
| `unit_ctx_probe_v1` | Phase 0 | `…/unit_ctx_probe_v1/` |
| `unit_ctx_minilm_v1` | B 主方案 **（采用）** | `…/unit_ctx_minilm_v1/` |
| `unit_chunk_sent_v1` | C 短句 chunk 全链路 | `…/unit_chunk_sent_v1/`（见其中 `PIPELINE_README.md`、`links/`、`naming/`） |
| `chunk_sent_down_v1` | C 的 TopicScore | `impression_units/output/pipeline/runs/chunk_sent_down_v1/03_city_topic_scores/` |
| `unit_ctx_down_v1` | B 的 TopicScore + 六–九 + **三模型 viz** | `…/unit_ctx_down_v1/`（`03`/`04`/`05`；`viz_unit55/`） |

结果摘要：[`RESULTS.md`](RESULTS.md) · 对照表：[`COMPARE.md`](COMPARE.md)

命名/打分脚本：

- `impression_units/src/name_unit_topics_modobj.py`（`--offline` 或分批 LLM）
- `impression_units/src/score_city_topics_from_units.py`

每个 run 内优先看：

- `README_RUN.md` 或 `README_PROBE.md`
- `best_explanation.txt`
- `model_selection_table.csv`
- `topics.csv` / `topics.json`
- `occurrence_topics.jsonl`
- `eval_exp004.json`（评测后）

## 一键命令（仓库根）

见 `scripts/run_all.ps1`。
