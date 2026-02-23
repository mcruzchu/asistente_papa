"""Carga unificada de configuración para el pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.paths import load_paths, load_yaml


def load_config(config_path: str | Path) -> tuple[dict[str, Any], Any]:
    """
    Carga YAML y devuelve (cfg, paths).
    Atajo para load_paths cuando se usa la misma estructura de config.
    """
    return load_paths(config_path)


__all__ = ["load_config", "load_yaml"]
