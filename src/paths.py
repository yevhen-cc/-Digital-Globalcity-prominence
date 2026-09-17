# -*- coding: utf-8 -*-
"""Repository locations only. Do not put experimental parameters here."""
from __future__ import annotations

from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
PIPE_DIR = REPO_ROOT / "impression_units"
CONFIGS_DIR = REPO_ROOT / "configs"
THREE_MODELS_DIR = SRC_DIR / "three_models"
LEGACY_DIR = REPO_ROOT / "legacy"
CITIES_CSV = REPO_ROOT / "data" / "cities.csv"
OFFICIAL_SCORES_DIR = REPO_ROOT / "data" / "official_scores"
SAMPLE_PAGES = REPO_ROOT / "data" / "sample" / "pages"
