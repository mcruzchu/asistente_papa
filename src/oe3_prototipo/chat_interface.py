"""OE3: Interfaz de chat interactivo."""
from __future__ import annotations

from typing import Any, Callable

from src.oe2_arquitectura.llm_chain import answer_query
from src.oe2_arquitectura.tracer import trace_sources


def run_interactive(
    collection: Any,
    openai_client: Any,
    cfg: dict[str, Any],
    on_response: Callable[[str, list], None] | None = None,
) -> None:
    """
    Bucle interactivo: lee consultas por stdin y muestra respuestas.
    Salir con 'salir', 'exit' o 'quit'.
    """
    print("Asistente de manejo de cultivo de papa (RAG). Escribe 'salir' para terminar.\n")

    while True:
        try:
            user_q = input("Pregunta sobre manejo de papa: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nFin de la sesión.")
            break

        if not user_q:
            continue
        if user_q.lower() in ("salir", "exit", "quit"):
            print("Fin de la sesión.")
            break

        result = answer_query(user_q, collection, openai_client, cfg)
        sources = trace_sources(result)

        print("\n🔎 Respuesta del asistente:\n")
        print(result["answer"])
        if sources:
            print("\n📄 Documentos utilizados (doc_id, chunk_index):")
            for s in sources:
                print(f"  - doc_id={s.get('doc_id')}, chunk_index={s.get('chunk_index')}")

        if on_response:
            on_response(user_q, sources)

        print("\n" + "=" * 80 + "\n")
