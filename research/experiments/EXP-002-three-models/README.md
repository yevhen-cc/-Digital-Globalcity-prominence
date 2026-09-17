---
title: EXP-002 三模型代入对照
created: 2026-08-16
author: AI-assisted
last_updated: 2026-08-16
updated_by: AI-assisted
status: active
---

# EXP-002: 用牛津 / 科尔尼 / GCIM 维度替换通用世界模型维度

工作目录与全部 CSV 在 `9三模型代入与对照/`。说明、命令、结果见该目录 `README.md`。

- **假设：** 同一套 Google 网页主题分，换成三个模型的维度与权重后，50 城预测名次应与官方名次同向。
- **结果：** 仅牛津 overall_S 与官方名次弱显著相关（Spearman 0.32, p=0.024）；科尔尼、GCIM 对不齐；乘可见度后牛津相关变负。
- **重跑：** `python 9三模型代入与对照/run_three_models.py --tau 0.20`
