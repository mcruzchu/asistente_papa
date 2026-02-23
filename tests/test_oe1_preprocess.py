"""Tests para OE1 preprocesamiento (placeholders)."""
from __future__ import annotations

import pytest

from src.oe1_base_conocimiento.preprocess import run_preprocess


def test_run_preprocess_not_implemented() -> None:
    """run_preprocess lanza NotImplementedError hasta implementar."""
    with pytest.raises(NotImplementedError, match="pendiente de implementar"):
        run_preprocess({}, __import__("pathlib").Path("/tmp"), __import__("pathlib").Path("/tmp"))
