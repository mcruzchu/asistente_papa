"""OE2: Trazabilidad del contenido recuperado."""
from __future__ import annotations

from typing import Any


def trace_sources(result: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Extrae las fuentes (chunks) usadas para generar la respuesta.
    Permite trazabilidad del contenido.
    """
    used_metas = result.get("used_metas", [])
    raw = result.get("raw_results", {})
    ids_list = raw.get("ids", [[]])
    distances_list = raw.get("distances", [[]])
    ids = ids_list[0] if ids_list else []
    distances = distances_list[0] if distances_list else []

    sources = []
    for i, meta in enumerate(used_metas):
        source = {
            "doc_id": meta.get("doc_id", "N/A"),
            "chunk_index": meta.get("chunk_index", "N/A"),
            "txt_path": meta.get("txt_path", ""),
        }
        if i < len(ids):
            source["chromadb_id"] = ids[i]
        if i < len(distances):
            source["distance"] = distances[i]
        sources.append(source)
    return sources
