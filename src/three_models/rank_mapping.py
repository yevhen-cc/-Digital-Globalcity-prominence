# -*- coding: utf-8 -*-
"""Quantile-match computed scores onto the official rank scale."""
from __future__ import annotations

import numpy as np
import pandas as pd


def official_rank_in_sample(official_rank: pd.Series) -> pd.Series:
    """Re-rank official global ranks inside the sample; 1 = best in sample."""
    return official_rank.rank(method="min")


def quantile_map_score_to_ranks(score: pd.Series, official_rank: pd.Series) -> pd.Series:
    """
    Higher score maps to a better official rank number among cities that have one.

    Example: 50 Oxford ranks {1, 2, 4, ..., 526}. The city with the highest
    overall_S is assigned 1 (best official rank in the sample), the next 2, and
    so on. Values are ranks that appear in the source file, not a compressed
    1-50 scale. Cities missing an official rank are left as NA.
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
