"""OE3: Asistente virtual que integra retriever y LLM."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.oe2_arquitectura.llm_chain import answer_query
from src.oe2_arquitectura.retriever import build_retriever
from src.oe2_arquitectura.tracer import trace_sources


def run_assistant(
    cfg: dict[str, Any],
    paths: Any,
    query: str | None = None,
) -> None:
    """
    Ejecuta el asistente: modo interactivo o consulta única.
    Integra ChromaDB (OE1) con arquitectura RAG (OE2).
    """
    collection, openai_client, _ = build_retriever(
        cfg=cfg,
        root=paths.root,
        vectorstore_path=paths.vectorstore_dir,
    )

    if query:
        _respond_and_print(query, collection, openai_client, cfg)
        return

    from src.oe3_prototipo.chat_interface import run_interactive

    run_interactive(
        collection=collection,
        openai_client=openai_client,
        cfg=cfg,
        on_response=_maybe_log(cfg, paths),
    )


def _respond_and_print(
    question: str,
    collection: Any,
    openai_client: Any,
    cfg: dict[str, Any],
) -> None:
    """Responde una consulta y muestra el resultado."""
    result = answer_query(question, collection, openai_client, cfg)
    print("\n🔎 Respuesta del asistente:\n")
    print(result["answer"])
    sources = trace_sources(result)
    if sources:
        print("\n📄 Documentos utilizados (doc_id, chunk_index):")
        for s in sources:
            print(f"  - doc_id={s.get('doc_id')}, chunk_index={s.get('chunk_index')}")


def _maybe_log(cfg: dict[str, Any], paths: Any):
    """Retorna callback para registrar consultas si está habilitado."""
    oe3_cfg = cfg.get("oe3", {})
    if not oe3_cfg.get("log_queries", False):
        return None

    log_dir = Path(oe3_cfg.get("log_dir", "outputs/oe3/logs"))
    log_path = paths.root / log_dir
    log_path.mkdir(parents=True, exist_ok=True)

    def on_response(question: str, sources: list) -> None:
        log_file = log_path / "queries.log"
        with log_file.open("a", encoding="utf-8") as f:
            f.write(f"Q: {question}\n")
            f.write(f"  sources: {len(sources)}\n")
            f.write("-" * 40 + "\n")

    return on_response
