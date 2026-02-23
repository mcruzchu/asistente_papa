"""OE1: Generación de embeddings y construcción del vector store."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd
import tiktoken
from openai import OpenAI
from tqdm import tqdm

from src.common.paths import abs_path

logger = logging.getLogger(__name__)


def _read_text_file(path: Path) -> str:
    """Lee un archivo de texto en UTF-8, ignorando errores de codificación."""
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _split_text_into_chunks(
    text: str,
    tokenizer: tiktoken.core.Encoding,
    max_tokens: int = 2000,
    overlap_tokens: int = 200,
) -> list[str]:
    """Divide un texto en chunks basados en tokens con solapamiento."""
    text = text.strip()
    if not text:
        return []

    token_ids = tokenizer.encode(text, allowed_special=set())
    n = len(token_ids)
    chunks = []
    start = 0

    while start < n:
        end = min(start + max_tokens, n)
        chunk_tokens = token_ids[start:end]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)

        if end >= n:
            break

        start = end - overlap_tokens

    return chunks


def _embed_texts(client: OpenAI, texts: list[str], model: str) -> list[list[float]]:
    """Genera embeddings para una lista de textos usando OpenAI."""
    if not texts:
        return []

    response = client.embeddings.create(
        model=model,
        input=texts,
    )
    return [item.embedding for item in response.data]


def run_embed(
    cfg: dict[str, Any],
    root: Path,
    processed_dir: Path,
    vectorstore_dir: Path,
    outputs_dir: Path,
) -> None:
    """
    Genera embeddings y construye ChromaDB desde cero.
    - Lee processed_index.csv
    - Chunking por tokens (tiktoken cl100k_base)
    - Embeddings con OpenAI text-embedding-3-small
    - Persiste en ChromaDB + chunks_index.csv
    """
    import chromadb

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY no está configurada. "
            "Configúrala en el entorno o en un archivo .env"
        )

    oe1_cfg = cfg.get("oe1", {})
    embed_cfg = cfg.get("embed", {})

    processed_index_path = abs_path(root, oe1_cfg.get("processed_index_csv", ""))
    chunks_index_path = abs_path(root, oe1_cfg.get("chunks_index_csv", ""))
    model = embed_cfg.get("embedding_model", "text-embedding-3-small")
    collection_name = embed_cfg.get("collection_name", "papa_cgspace_corpus")
    max_tokens = embed_cfg.get("max_tokens_per_chunk", 2000)
    overlap_tokens = embed_cfg.get("overlap_tokens", 200)
    max_doc_tokens = embed_cfg.get("max_doc_tokens", 250_000)

    if not processed_index_path.exists():
        raise FileNotFoundError(f"No existe el índice de preprocesados: {processed_index_path}")

    df_index = pd.read_csv(processed_index_path)
    logger.info("Documentos en el índice: %d", len(df_index))

    tokenizer = tiktoken.get_encoding("cl100k_base")
    openai_client = OpenAI(api_key=api_key)

    vectorstore_dir = Path(vectorstore_dir)
    vectorstore_dir.mkdir(parents=True, exist_ok=True)

    chroma_client = chromadb.PersistentClient(path=str(vectorstore_dir))

    try:
        chroma_client.delete_collection(collection_name)
        logger.info("Colección '%s' eliminada para crear desde cero", collection_name)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=collection_name,
        metadata={
            "description": "Corpus de publicaciones de papa (CGSpace) para sistema de asistencia virtual"
        },
    )

    all_chunk_rows: list[dict[str, Any]] = []

    for _, row in tqdm(df_index.iterrows(), total=len(df_index), desc="Procesando documentos"):
        doc_id = str(row["doc_id"])
        txt_path = Path(str(row["txt_path"]))

        if not txt_path.exists():
            logger.warning("No se encontró archivo: %s", txt_path)
            continue

        try:
            text = _read_text_file(txt_path)
        except Exception as e:
            logger.warning("No se pudo leer %s: %s", txt_path, e)
            continue

        token_ids = tokenizer.encode(text, allowed_special=set())
        total_tokens = len(token_ids)

        if total_tokens > max_doc_tokens:
            logger.warning(
                "Documento extremadamente largo (%d tokens). Saltando doc_id=%s",
                total_tokens,
                doc_id,
            )
            continue

        chunks = _split_text_into_chunks(text, tokenizer, max_tokens, overlap_tokens)

        if not chunks:
            logger.warning("No se generaron chunks para doc_id=%s. Saltando.", doc_id)
            continue

        long_chunks = [
            i for i, c in enumerate(chunks)
            if len(tokenizer.encode(c, allowed_special=set())) > max_tokens
        ]
        if long_chunks:
            logger.warning(
                "Chunk(s) demasiado largos en doc_id=%s: %s. Saltando documento.",
                doc_id,
                long_chunks,
            )
            continue

        chunk_ids = [f"{doc_id}__chunk_{i}" for i in range(len(chunks))]

        try:
            embeddings = _embed_texts(openai_client, chunks, model)
        except Exception as e:
            logger.error("Falló generación de embeddings para doc_id=%s: %s", doc_id, e)
            continue

        metadatas = [
            {
                "doc_id": doc_id,
                "chunk_index": i,
                "txt_path": str(txt_path),
                "n_chars": len(chunks[i]),
                "n_tokens": len(tokenizer.encode(chunks[i], allowed_special=set())),
            }
            for i in range(len(chunks))
        ]

        all_chunk_rows.extend([
            {
                "chromadb_id": chunk_ids[i],
                "doc_id": doc_id,
                "chunk_index": i,
                "txt_path": str(txt_path),
                "n_chars": len(chunks[i]),
                "n_tokens": len(tokenizer.encode(chunks[i], allowed_special=set())),
            }
            for i in range(len(chunks))
        ])

        try:
            collection.add(
                ids=chunk_ids,
                documents=chunks,
                embeddings=embeddings,  # type: ignore[arg-type]
                metadatas=metadatas,  # type: ignore[arg-type]
            )
        except Exception as e:
            logger.error("Falló inserción en ChromaDB para doc_id=%s: %s", doc_id, e)
            continue

    chunks_index_path.parent.mkdir(parents=True, exist_ok=True)
    if all_chunk_rows:
        df_chunks = pd.DataFrame(all_chunk_rows)
        df_chunks.to_csv(chunks_index_path, index=False)
        logger.info("Índice de chunks guardado en: %s (%d filas)", chunks_index_path, len(df_chunks))
    else:
        logger.warning("No se generaron chunks. Revisa el flujo de procesamiento.")
