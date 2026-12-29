# -*- coding: utf-8 -*-
"""Repository locations only. Do not put experimental parameters here."""
from __future__ import annotations

import os
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
PIPE_DIR = REPO_ROOT / "impression_units"
CONFIGS_DIR = REPO_ROOT / "configs"
THREE_MODELS_DIR = SRC_DIR / "three_models"
LEGACY_DIR = REPO_ROOT / "legacy"
_cities = os.environ.get("CITIES_CSV", "").strip()
CITIES_CSV = Path(_cities) if _cities else REPO_ROOT / "data" / "cities.csv"
if not CITIES_CSV.is_absolute():
    CITIES_CSV = REPO_ROOT / CITIES_CSV
OFFICIAL_SCORES_DIR = REPO_ROOT / "data" / "official_scores"
SAMPLE_PAGES = REPO_ROOT / "data" / "sample" / "pages"
