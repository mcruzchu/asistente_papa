"""OE2: Recuperación semántica desde ChromaDB (alineado con OE1)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from openai import OpenAI


def _get_openai_client() -> OpenAI:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY no está configurada. Configúrala en .env o en el entorno."
        )
    return OpenAI(api_key=api_key)


def _embed_query(client: OpenAI, text: str, model: str) -> list[float]:
    """Genera embedding para una consulta usando OpenAI."""
    resp = client.embeddings.create(model=model, input=[text])
    return resp.data[0].embedding


def semantic_retrieval(
    query: str,
    collection: Any,
    openai_client: OpenAI,
    embedding_model: str,
    k: int = 5,
) -> dict[str, Any]:
    """
    Recuperación semántica en ChromaDB.
    Retorna dict con ids, documents, metadatas, distances.
    """
    query_emb = _embed_query(openai_client, query, embedding_model)
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return results


def build_retriever(
    cfg: dict[str, Any],
    root: Path,
    vectorstore_path: Path,
) -> tuple[Any, Any, dict[str, Any]]:
    """
    Construye cliente ChromaDB, colección y parámetros del retriever.
    Retorna (chroma_collection, openai_client, retriever_params).
    """
    import chromadb

    oe1_cfg = cfg.get("oe1", {})
    embed_cfg = cfg.get("embed", {})
    retriever_cfg = cfg.get("retriever", {})

    collection_name = oe1_cfg.get("collection_name", "papa_cgspace_corpus")
    embedding_model = embed_cfg.get("embedding_model", "text-embedding-3-small")
    top_k = retriever_cfg.get("top_k", 5)
    max_context_tokens = retriever_cfg.get("max_context_tokens", 3500)

    vectorstore_path = Path(vectorstore_path)
    if not vectorstore_path.exists():
        raise FileNotFoundError(
            f"No existe el vector store: {vectorstore_path}. "
            "Ejecuta primero oe1_04_embed.py."
        )

    chroma_client = chromadb.PersistentClient(path=str(vectorstore_path))
    collection = chroma_client.get_or_create_collection(name=collection_name)
    openai_client = _get_openai_client()

    params = {
        "embedding_model": embedding_model,
        "top_k": top_k,
        "max_context_tokens": max_context_tokens,
    }
    return collection, openai_client, params
