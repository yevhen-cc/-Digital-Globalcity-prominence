# Impression Units Pipeline

独立于旧目录 `1bert_topic/`、`2LLM…`、`345…`（那些仅作对照）。

可追溯步骤（对照原「一、二、三」要求、写明改了什么、怎么跑）：本目录 [`要求`](要求)。

## 改版主流程（unit 聚类，2026-08-25）

替换原第一步（整页 BERTopic）和第二步（合并到目标 K）。K 由扫描产生，不锁 37。禁止覆盖 `down_v2` 与 `best_mcs65_eom`。

```text
网页正文
  〇 抽 adj+noun impression unit（output/latest/units.jsonl）
  一' 过滤套话 → unique unit + SBERT + UMAP + HDBSCAN 扫描
  二' 从簇内短语命名 modifier+object（不合并）
  三' θ_{p,k} = 该页落在主题 k 的 unit 条数（取消硬簇回退）
  四–九 排名权重与维度分公式同旧 345/6/78/9
```

```powershell
# 一' 过滤 + 无偏置扫描（已跑：unit_select_v1 → 103 主题，mcs15_eom）
$env:PYTHONIOENCODING='utf-8'; $env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe impression_units\src\select_best_unit_clustering.py --run-id unit_select_v1

# 二' 命名
.\.venv\Scripts\python.exe impression_units\src\name_unit_topics_modobj.py --run-dir impression_units\output\bertopic\runs\unit_select_v1
```

产物：`output/bertopic/runs/unit_select_v1/`（`model_selection_table.csv`、`topics_named_modobj.csv`、`occurrence_topics.jsonl`）。

## 主流程（文档聚类基线，已锁定 down_v2）

```text
Document
  ① SBERT → ② UMAP → ③ HDBSCAN（优选 mcs65_eom → 48 主题）
  ④ unit 级 c-TF-IDF（代表性 adj+noun 短语）

Downstream（本目录干净重写；公式对齐旧 345/6/78，仅路径更换）
  01 导出 topics_initial.csv（name=原始序号名，label=LLM 归纳名）
  02 LLM 同域合并 → topics_merged
  03 网页–主题权重 + 排名加权城市主题分 S_{c,k}     [=旧345]
  04 主题→维度映射 M_{k,d}（embedding + τ）          [=旧6]
  05 城市维度分 S_{c,d} + Visibility 调整分           [=旧78]
```

## 基线输入（已锁定）

| 用途 | 路径 |
|---|---|
| 文档主题 | `output/doc_bertopic/runs/best_mcs65_eom/` |
| 主题短语 | `output/topic_repr_unit_ctfidf/runs/best_mcs65_eom_unit_ctfidf/topics.csv` |
| Units | `output/latest/units.jsonl` |
| 维度本体（临时 10 维） | `configs/dimensions.json` |

## Downstream 命令

```powershell
# 01→05 全跑（02 需 OPENAI_API_KEY）
.\.venv\Scripts\python.exe impression_units\src\pipeline\run_downstream.py --run-id down_v2

# 已有 01–03 时只跑映射与维度分
.\.venv\Scripts\python.exe impression_units\src\pipeline\run_downstream.py --run-id down_v2 --from-stage 04
```

API：环境变量 `OPENAI_API_KEY`（可选 `OPENAI_BASE_URL` / `OPENAI_MODEL`），或 `impression_units/.env`。

## 输出目录

```text
output/pipeline/
  runs/<run_id>/
    01_topics_initial/
    02_merged/
    03_city_topic_scores/
    04_topic_dimension_mapping/
    05_city_dimension_scores/
  latest/01_…|02_…|03_…|04_…|05_…/
```

## 上游聚类（已完成）

```powershell
.\.venv\Scripts\python.exe impression_units\src\run_doc_bertopic.py --run-id best_mcs65_eom --min-cluster-size 65
.\.venv\Scripts\python.exe impression_units\src\represent_unit_ctfidf.py --run-id best_mcs65_eom_unit_ctfidf ...
.\.venv\Scripts\python.exe impression_units\src\select_best_doc_clustering.py --run-id best_select_v1
```
