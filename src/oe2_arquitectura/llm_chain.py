"""OE2: Cadena RAG (contexto + prompt + LLM)."""
from __future__ import annotations

from typing import Any

import tiktoken

from src.oe2_arquitectura.retriever import semantic_retrieval


def _count_tokens(text: str, model: str = "gpt-4.1-mini") -> int:
    """Cuenta tokens aproximados para el modelo de chat."""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text, allowed_special=set()))


def build_context_from_results(
    results: dict[str, Any],
    max_context_tokens: int = 3500,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Construye contexto concatenando chunks hasta el límite de tokens.
    Retorna (context_text, used_metas).
    """
    docs_list = results.get("documents", [[]])
    metas_list = results.get("metadatas", [[]])
    docs = docs_list[0] if docs_list else []
    metas = metas_list[0] if metas_list else []

    context_parts: list[str] = []
    used_metas: list[dict[str, Any]] = []
    total_tokens = 0

    for doc, meta in zip(docs, metas):
        snippet = (doc or "").strip()
        if not snippet:
            continue
        candidate = "\n\n---\n\n" + snippet
        tokens = _count_tokens(candidate)
        if total_tokens + tokens > max_context_tokens:
            break
        context_parts.append(candidate)
        used_metas.append(meta or {})
        total_tokens += tokens

    return "".join(context_parts).strip(), used_metas


def _build_messages(question: str, context: str) -> list[dict[str, str]]:
    """Construye mensajes para el asistente (system + user)."""
    system_prompt = (
        "Eres un asistente virtual especializado en el manejo del cultivo de papa. "
        "Respondes en español, con un tono claro y técnico, dirigido a técnicos y profesionales agrícolas. "
        "Debes basarte únicamente en el contexto proporcionado sobre el cultivo de papa. "
        "Si el contexto no contiene suficiente información, indícalo explícitamente y evita inventar datos."
    )
    user_content = (
        f"Contexto de documentos (fragmentos recuperados):\n\n{context}\n\n"
        f"Pregunta del usuario sobre manejo de papa:\n{question}\n\n"
        "Responde de forma clara, estructurada (usa viñetas si es útil) y sin salirte del contexto."
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def answer_query(
    question: str,
    collection: Any,
    openai_client: Any,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """
    Ejecuta el pipeline RAG completo.
    Retorna dict con answer, used_metas, raw_results, context_text.
    """
    embed_cfg = cfg.get("embed", {})
    retriever_cfg = cfg.get("retriever", {})
    llm_cfg = cfg.get("llm", {})

    embedding_model = embed_cfg.get("embedding_model", "text-embedding-3-small")
    top_k = retriever_cfg.get("top_k", 5)
    max_context_tokens = retriever_cfg.get("max_context_tokens", 3500)
    model = llm_cfg.get("model", "gpt-4.1-mini")
    temperature = llm_cfg.get("temperature", 0.2)
    max_tokens = llm_cfg.get("max_tokens", 1024)

    results = semantic_retrieval(
        query=question,
        collection=collection,
        openai_client=openai_client,
        embedding_model=embedding_model,
        k=top_k,
    )

    context_text, used_metas = build_context_from_results(
        results, max_context_tokens=max_context_tokens
    )

    if not context_text:
        return {
            "answer": "No se encontró contexto relevante en la base de conocimiento para responder esta pregunta.",
            "used_metas": [],
            "raw_results": results,
            "context_text": "",
        }

    messages = _build_messages(question, context_text)
    completion = openai_client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    answer_text = completion.choices[0].message.content or ""

    return {
        "answer": answer_text,
        "used_metas": used_metas,
        "raw_results": results,
        "context_text": context_text,
    }


def build_chain(collection: Any, openai_client: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    """
    Construye la cadena RAG. Retorna dict con componentes para invoke_chain.
    """
    return {"collection": collection, "openai_client": openai_client, "cfg": cfg}


def invoke_chain(chain: dict[str, Any], query: str) -> str:
    """Ejecuta la cadena con una consulta y devuelve la respuesta."""
    result = answer_query(
        query,
        chain["collection"],
        chain["openai_client"],
        chain["cfg"],
    )
    return result["answer"]
