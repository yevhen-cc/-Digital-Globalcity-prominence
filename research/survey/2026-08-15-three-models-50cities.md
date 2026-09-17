# Survey — 三个评分模型对应 50 城的维度、权重、评分/排名

- **Date:** 2026-08-15
- **Inputs:** 50 城 CSV；Word《世界模型时间及简介》；OEGCI2025 PDF
- **Outputs:** `research/survey/model_scores_50cities/`

## 结论

Word 中的三个模型分别是 GaWC 2024、Kearney 2024 GCI/GCO、GCIM Mid 2025。已为 50 城各做一份 CSV。用户提供的 OEGCI 2025 PDF 不是 Word 里的第三个模型，但含完整五维名次，已另存第四份 CSV。

三个模型均**无法**从公开材料还原全部城市的数值总分：GaWC 给等级，Kearney/GCIM 给名次或评级。OEGCI 给 1000 城名次及五维名次。

## 数据核对（2026-08-16）

对照 GaWC 官网、Kearney Appendix C/D 原文、OEGCI PDF 文本重核。**GCI 2023 曾有 3 处错位，已按附录改正并重写 `02_kearney_gci_gco_2024_50cities.csv`：** Houston 45→39、Stockholm 28→40、São Paulo 32→46。其余 GCI 2024、GCO 2024、GaWC 等级、OEGCI 名次抽查通过。GCIM 以评级为准，`global_rank_in_top150` 对 3-B 多数留空。

**GCIM 权重（2026-08-16 研究假设，非官网）：** Economics 30% + Political 30% + Cultural+Technological 25% + Demographic 15%。已写入 `03_gcim_2025_50cities.csv`。

## 三模型代入计分（2026-08-16）

已把第6步映射与第7–8步计分的维度换成三个模型，输出在 `9三模型代入与对照/`。结论：网页语义结构仅与牛津指数弱对齐（ρ=0.32）；与科尔尼 GCI、GCIM 不对齐。详见该目录 README。

## 下一步

若后续要把这些外部排名接到主题—维度测度实验，先固定用哪一套作为对照（建议 OEGCI 或 Kearney 名次，因为覆盖 50 城且有序）。
