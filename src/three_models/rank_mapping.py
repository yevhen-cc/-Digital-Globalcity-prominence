# -*- coding: utf-8 -*-
"""把计算分数映射到原始指数的名次刻度（分位匹配）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def official_rank_in_sample(official_rank: pd.Series) -> pd.Series:
    """原始全球名次在当前样本内重排，1=样本中官方最好。"""
    return official_rank.rank(method="min")


def quantile_map_score_to_ranks(score: pd.Series, official_rank: pd.Series) -> pd.Series:
    """
    分位匹配：分数越高，映射为样本里越好的官方名次数字。

    例如 50 城牛津官方名次为 {1, 2, 4, …, 526}。overall_S 最高的城
    映射为 1（样本中最好的官方名次），分数第 2 映射为 2，依此类推。
    得到的是原始文件里出现过的名次，不是 1–50 压缩名次。

    缺官方名次的城不参与映射（结果为 NA）。
    """
    out = pd.Series(np.nan, index=score.index, dtype="float")
    mask = score.notna() & official_rank.notna()
    n = int(mask.sum())
    if n == 0:
        return out
    order = score[mask].rank(ascending=False, method="first").astype(int)
    assigned = np.sort(official_rank[mask].to_numpy())
    out.loc[mask] = assigned[order.to_numpy() - 1]
    return out
