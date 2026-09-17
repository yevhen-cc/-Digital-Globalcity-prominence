请在本仓库执行对照实验 **EXP-003**（去城市信号后再聚类）。先读再动手。

- 工作区：`e:\code\cyy\OnlineCityWorld`
- 实验说明：`research/experiments/EXP-003-crosscity-residual-topics/README.md`
- 背景：`research/notes/2026-08-24-distinctive-topic-naming.md`（§3C 聚类层）
- 技能：`C:\Users\Lenovo\.cursor\skills\research-skills\SKILL.md`（Frame → Design → Implement → Run）
- 语言：简体中文
- 不要 git commit
- Python：`e:\code\cyy\OnlineCityWorld\.venv\Scripts\python.exe`
- 作图：Arial、pdf.fonttype 42、≥600 dpi；`$env:MPLBACKEND='Agg'`；`$env:PYTHONIOENCODING='utf-8'`

## 基线 A（只读，禁止覆盖）

- 文档簇：`impression_units/output/doc_bertopic/runs/best_mcs65_eom/document_topic_assignments.jsonl`（HDBSCAN mcs=65, eom，48 簇）
- 纯度：`research/reports/k37-process-appendix/A2b_city_concentration.csv`（44/48 簇主导城市 ≥60%，中位 ~98%）
- 分数：`impression_units/output/pipeline/runs/down_v2/03_city_topic_scores/city_topic_score_matrix.csv`
- 改名后标签（不改簇）：`impression_units/output/pipeline/runs/down_v2/02_merged/topics_merged_distinctive.csv`
- 热图：`impression_units/output/pipeline/runs/down_v2/viz_k37/semantic/figures/fig_a_topic_heatmap__k37_distinctive.png`
- 配置：`impression_units/configs/doc_bertopic.yaml`
- 入口：`impression_units/src/run_doc_bertopic.py`、`impression_units/src/represent_unit_ctfidf.py`
- 城名词表：`impression_units/src/extract_units.py` 的 `load_city_names` + `city_intersection_top150_plus_africa_sa.csv`

改名只换了列名。对角线仍是单城网页堆。本实验要**重聚类**。

## 要跑的处理

禁止覆盖 `down_v2/` 和 `best_mcs65_eom/`。

1. **C2 城市残差嵌入（先做）**  
   同一 SBERT（配置里的 `all-MiniLM-L6-v2`）向量减去该城文档均值，L2 归一化，再 UMAP（与 yaml 相同：n_neighbors=15, n_components=5, min_dist=0, cosine, seed 42）+ HDBSCAN `min_cluster_size=65, eom`。  
   输出：`impression_units/output/doc_bertopic/runs/residual_mcs65_eom/`

2. **C1 文本遮蔽（C2 仍很纯再做）**  
   嵌入前把城市名、别名、明显地标换成 `[CITY]`/`[PLACE]`。评估仍用真实 `city_id`。  
   输出：`impression_units/output/doc_bertopic/runs/nocite_mcs65_eom/`

下游最小切片：簇内 adj+noun c-TF-IDF top20 → 用**全部关键词 + 独有词**起名（可离线；禁止 Cultural Heritage / Urban Experiences）→ 城市–主题分数 → 热图，文件名带 `__residual` / `__nocite`。

Pipeline 新 run 示例：`impression_units/output/pipeline/runs/residual_v1/`

## 成功标准（必须算出对照表）

| 指标 | A | C2 | C1 |
|------|---|----|----|
| median_top_city_share | ~0.98 | ? | ? |
| n_clusters share≥0.60 | 44/48 | ? | ? |
| 热图每城 max_share 中位数 | ~0.38（纽约 T33） | ? | ? |
| 跨城主题数（share<0.50 且可解释） | ~0 | ? | ? |

假设成立 ⇔ C 的 median_top_city_share **< 0.60**，且热图不再是干净对角线。

## 收尾

把结果写入实验 README §7–§9，并在 `context/city-ranking-models-50cities.md` 追加一条日期记录。Windows 长任务需要时 `required_permissions: ["all"]`。
