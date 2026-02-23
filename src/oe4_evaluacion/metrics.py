"""OE4: Métricas de evaluación."""
from __future__ import annotations

from typing import Any


def compute_metrics(results: list[dict[str, Any]]) -> dict[str, float | None]:
    """
    Calcula promedios por dimensión a partir de resultados del LLM juez.
    """
    metricas = ["relevancia", "exactitud", "claridad", "utilidad", "global"]
    out: dict[str, float | None] = {}

    for m in metricas:
        vals = []
        for r in results:
            v = r.get(m)
            if v is not None and isinstance(v, (int, float)):
                vals.append(float(v))
        out[m] = sum(vals) / len(vals) if vals else None
    return out


def compute_metrics_by_estrato(
    results: list[dict[str, Any]],
) -> dict[str, dict[str, float | None]]:
    """
    Calcula promedios por estrato (P, G, E, M) a partir de resultados del LLM juez.
    """
    from collections import defaultdict

    metricas = ["relevancia", "exactitud", "claridad", "utilidad", "global"]
    by_estrato: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        estrato = r.get("estrato") or r.get("categoria", "")
        if estrato:
            by_estrato[str(estrato)].append(r)

    out: dict[str, dict[str, float | None]] = {}
    for estrato, rows in by_estrato.items():
        out[estrato] = compute_metrics(rows)
    return out
