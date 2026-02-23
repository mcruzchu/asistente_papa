"""OE4: Carga de consultas de evaluación."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.common.paths import abs_path, load_yaml


def load_eval_queries(
    config_path: Path | str | None = None,
    root: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Carga consultas desde YAML (question_id, question, categoria).
    Si no existe el archivo, retorna lista por defecto.
    """
    default_queries = [
        {"question_id": 1, "question": "¿Qué recomendaciones de manejo hay para reducir enfermedades foliares en papa bajo condiciones de alta humedad?", "categoria": "sanidad"},
        {"question_id": 2, "question": "¿Cómo ajustar la fertilización nitrogenada en papa en suelos con alta materia orgánica?", "categoria": "fertilización"},
        {"question_id": 3, "question": "¿Qué prácticas ayudan a mejorar el rendimiento de papa en zonas altoandinas con heladas frecuentes?", "categoria": "clima"},
    ]

    if not config_path:
        return default_queries

    path = Path(config_path)
    if not path.is_absolute() and root:
        path = abs_path(root, path)

    if not path.exists():
        return default_queries

    data = load_yaml(path)
    queries = data.get("queries", [])
    if not queries:
        return default_queries

    # Normalizar: si es string, convertir a dict
    out = []
    for i, q in enumerate(queries):
        if isinstance(q, str):
            out.append({"question_id": i + 1, "question": q, "categoria": ""})
        elif isinstance(q, dict):
            out.append({
                "question_id": q.get("question_id", i + 1),
                "question": q.get("question", ""),
                "categoria": q.get("categoria", q.get("estrato", "")),
                "estrato": q.get("estrato", ""),
            })
        else:
            continue
    return out
