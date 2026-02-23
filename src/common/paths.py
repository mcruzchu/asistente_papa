from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


def repo_root(start: Path | None = None) -> Path:
    """
    Busca la raíz del proyecto (contiene pyproject.toml o .git).
    """
    p = (start or Path.cwd()).resolve()
    for _ in range(12):
        if (p / "pyproject.toml").exists() or (p / ".git").exists():
            return p
        if p.parent == p:
            break
        p = p.parent
    return (start or Path.cwd()).resolve()


def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def abs_path(base: Path, p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


@dataclass(frozen=True)
class Paths:
    root: Path
    raw_dir: Path
    processed_dir: Path
    vectorstore_dir: Path
    outputs_dir: Path


def load_paths(config_path: str | Path) -> tuple[Dict[str, Any], Paths]:
    """
    Carga YAML y resuelve rutas absolutas sin hardcodear /Volumes/...
    - project.root: "." (default) o ruta relativa/absoluta
    - data.*: relativo a project.root
    """
    config_path = Path(config_path)
    cfg = load_yaml(config_path)

    root_cfg = cfg.get("project", {}).get("root", ".")
    base = repo_root(config_path.parent)
    root = abs_path(base, root_cfg)

    data_cfg = cfg.get("data", {})
    raw_dir = abs_path(root, data_cfg.get("raw_dir", "data/raw"))
    processed_dir = abs_path(root, data_cfg.get("processed_dir", "data/processed"))
    vectorstore_dir = abs_path(root, data_cfg.get("vectorstore_dir", "data/vectorstore"))
    outputs_dir = abs_path(root, data_cfg.get("outputs_dir", "outputs"))

    return cfg, Paths(
        root=root,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        vectorstore_dir=vectorstore_dir,
        outputs_dir=outputs_dir,
    )