"""OpenAI settings and JSON helpers used by topic naming and page translation."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import yaml

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from paths import PIPE_DIR as PIPE, CONFIGS_DIR, LEGACY_DIR

DEFAULT_CFG = CONFIGS_DIR / "downstream.yaml"


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_dotenv_file(path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not path.exists():
        return vals
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k:
            vals[k] = v
    return vals


def resolve_openai_settings(mcfg: dict) -> tuple[str, str, str]:
    file_vals: dict[str, str] = {}
    for p in (
        PIPE / ".env",
        LEGACY_DIR / "llm_merge" / ".env",
    ):
        file_vals.update(load_dotenv_file(p))

    def get(name: str, default: str = "") -> str:
        return os.environ.get(name) or file_vals.get(name) or default

    api_key = get("OPENAI_API_KEY")
    base_url = get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = get(
        str(mcfg.get("model_env", "OPENAI_MODEL")),
        str(mcfg.get("default_model", "gpt-4o-mini")),
    )
    return api_key, base_url, model


def parse_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))
