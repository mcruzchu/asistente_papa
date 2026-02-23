"""Tests para src.common.paths."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.common.paths import abs_path, load_paths, load_yaml, repo_root


def test_repo_root_finds_project(tmp_path: Path) -> None:
    """repo_root encuentra pyproject.toml o .git."""
    (tmp_path / "pyproject.toml").touch()
    root = repo_root(tmp_path / "subdir" / "nested")
    assert root == tmp_path


def test_load_yaml_returns_dict(tmp_path: Path) -> None:
    """load_yaml carga un YAML válido."""
    yaml_path = tmp_path / "test.yaml"
    yaml_path.write_text("key: value\nnested:\n  a: 1")
    cfg = load_yaml(yaml_path)
    assert cfg["key"] == "value"
    assert cfg["nested"]["a"] == 1


def test_abs_path_resolves_relative(tmp_path: Path) -> None:
    """abs_path resuelve rutas relativas respecto a base."""
    result = abs_path(tmp_path, "subdir/file.txt")
    assert result == tmp_path / "subdir" / "file.txt"


def test_load_paths_creates_paths(tmp_path: Path) -> None:
    """load_paths devuelve Paths con directorios resueltos."""
    (tmp_path / "pyproject.toml").touch()
    config_path = tmp_path / "config.yaml"
    config_path.write_text("""
project:
  root: "."
data:
  raw_dir: "data/raw"
  processed_dir: "data/processed"
  vectorstore_dir: "data/vectorstore"
  outputs_dir: "outputs/oe1"
""")
    cfg, paths = load_paths(config_path)
    assert paths.raw_dir == tmp_path / "data" / "raw"
    assert paths.processed_dir == tmp_path / "data" / "processed"
    assert paths.vectorstore_dir == tmp_path / "data" / "vectorstore"
    assert paths.outputs_dir == tmp_path / "outputs" / "oe1"
