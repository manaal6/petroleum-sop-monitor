"""Config loading with ${ENV_VAR} / ${ENV_VAR:-default} expansion.

Every path in this project resolves relative to PROJECT_ROOT so nothing is
hardcoded to a machine. Override the data location with GOPETROL_DATA_ROOT.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"

# .env is optional and never committed; real env vars always win.
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except Exception:  # noqa: BLE001 - dotenv is optional at import time
    pass

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(
            lambda m: os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else ""),
            value,
        )
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"expected a mapping at top level: {path}")
    return _expand(data)


def load_config(name: str = "default.yaml") -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / name)


def load_classes() -> dict[str, Any]:
    name = os.environ.get("GOPETROL_CLASSES_CONFIG", "classes_v4.yaml")
    return load_yaml(CONFIG_DIR / name)


def load_rules() -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "rules.yaml")


def resolve_path(path: str | Path) -> Path:
    path = Path(os.path.expandvars(str(path)))
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def data_root() -> Path:
    raw = os.environ.get("GOPETROL_DATA_ROOT", "data")
    return resolve_path(raw)


def ensure_dirs(*paths: str | Path) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        rp = resolve_path(p)
        rp.mkdir(parents=True, exist_ok=True)
        out.append(rp)
    return out


def class_names() -> dict[int, str]:
    names = load_classes().get("names", {})
    return {int(k): str(v) for k, v in names.items()}
