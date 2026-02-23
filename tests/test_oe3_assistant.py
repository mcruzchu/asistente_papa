"""Tests para OE3 prototipo del asistente virtual."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.oe2_arquitectura.tracer import trace_sources
from src.oe3_prototipo.assistant import run_assistant


def test_trace_sources_extracts_doc_id_and_chunk_index() -> None:
    """trace_sources extrae doc_id, chunk_index y txt_path de used_metas."""
    result = {
        "answer": "Respuesta de prueba",
        "used_metas": [
            {"doc_id": "uuid-1", "chunk_index": 0, "txt_path": "/path/to/doc1.txt"},
            {"doc_id": "uuid-2", "chunk_index": 5, "txt_path": "/path/to/doc2.txt"},
        ],
        "raw_results": {
            "ids": [["id-chunk-1", "id-chunk-2"]],
            "distances": [[0.1, 0.2]],
        },
    }
    sources = trace_sources(result)
    assert len(sources) == 2
    assert sources[0]["doc_id"] == "uuid-1"
    assert sources[0]["chunk_index"] == 0
    assert sources[0]["txt_path"] == "/path/to/doc1.txt"
    assert sources[0]["chromadb_id"] == "id-chunk-1"
    assert sources[0]["distance"] == 0.1
    assert sources[1]["doc_id"] == "uuid-2"
    assert sources[1]["chunk_index"] == 5


def test_trace_sources_handles_empty_result() -> None:
    """trace_sources retorna lista vacía si used_metas está vacío."""
    result = {"answer": "No contexto", "used_metas": [], "raw_results": {}}
    sources = trace_sources(result)
    assert sources == []


def test_trace_sources_handles_missing_meta_fields() -> None:
    """trace_sources usa N/A cuando faltan campos en meta."""
    result = {
        "used_metas": [{}],
        "raw_results": {"ids": [[]], "distances": [[]]},
    }
    sources = trace_sources(result)
    assert len(sources) == 1
    assert sources[0]["doc_id"] == "N/A"
    assert sources[0]["chunk_index"] == "N/A"
    assert sources[0]["txt_path"] == ""


@patch("src.oe3_prototipo.assistant.answer_query")
@patch("src.oe3_prototipo.assistant.build_retriever")
def test_run_assistant_single_query_calls_build_retriever_and_answer_query(
    mock_build: MagicMock,
    mock_answer: MagicMock,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run_assistant con query llama build_retriever y answer_query con args correctos."""
    mock_collection = MagicMock()
    mock_client = MagicMock()
    mock_build.return_value = (mock_collection, mock_client, {})

    mock_answer.return_value = {
        "answer": "Respuesta simulada sobre fertilización.",
        "used_metas": [{"doc_id": "abc", "chunk_index": 3}],
        "raw_results": {"ids": [["abc__chunk_3"]], "distances": [[0.15]]},
        "context_text": "Contexto...",
    }

    cfg: dict[str, Any] = {
        "oe1": {"collection_name": "papa_cgspace_corpus"},
        "embed": {"embedding_model": "text-embedding-3-small"},
        "retriever": {"top_k": 5, "max_context_tokens": 3500},
        "llm": {"model": "gpt-4.1-mini", "temperature": 0.2, "max_tokens": 1024},
    }
    paths = MagicMock()
    paths.root = tmp_path
    paths.vectorstore_dir = tmp_path / "data" / "vectorstore"

    run_assistant(cfg, paths, query="¿Cómo fertilizar la papa?")

    mock_build.assert_called_once_with(
        cfg=cfg,
        root=tmp_path,
        vectorstore_path=paths.vectorstore_dir,
    )
    mock_answer.assert_called_once_with(
        "¿Cómo fertilizar la papa?",
        mock_collection,
        mock_client,
        cfg,
    )

    captured = capsys.readouterr()
    assert "Respuesta simulada sobre fertilización" in captured.out
    assert "doc_id=abc" in captured.out
    assert "chunk_index=3" in captured.out


@patch("src.oe3_prototipo.assistant.answer_query")
@patch("src.oe3_prototipo.assistant.build_retriever")
def test_run_assistant_single_query_handles_no_context(
    mock_build: MagicMock,
    mock_answer: MagicMock,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run_assistant muestra mensaje cuando no hay contexto relevante."""
    mock_build.return_value = (MagicMock(), MagicMock(), {})
    mock_answer.return_value = {
        "answer": "No se encontró contexto relevante en la base de conocimiento.",
        "used_metas": [],
        "raw_results": {"documents": [[]], "metadatas": [[]]},
        "context_text": "",
    }

    cfg = {"oe1": {}, "embed": {}, "retriever": {}, "llm": {}}
    paths = MagicMock()
    paths.root = tmp_path
    paths.vectorstore_dir = tmp_path / "data" / "vectorstore"

    run_assistant(cfg, paths, query="pregunta sin respuesta")

    captured = capsys.readouterr()
    assert "No se encontró contexto relevante" in captured.out


@patch("src.oe3_prototipo.chat_interface.run_interactive")
@patch("src.oe3_prototipo.assistant.build_retriever")
def test_run_assistant_without_query_enters_interactive_mode(
    mock_build: MagicMock,
    mock_interactive: MagicMock,
    tmp_path: Path,
) -> None:
    """run_assistant sin query llama run_interactive."""
    mock_build.return_value = (MagicMock(), MagicMock(), {})

    cfg = {"oe1": {}, "embed": {}, "retriever": {}, "llm": {}, "oe3": {"log_queries": False}}
    paths = MagicMock()
    paths.root = tmp_path
    paths.vectorstore_dir = tmp_path / "data" / "vectorstore"

    run_assistant(cfg, paths, query=None)

    mock_interactive.assert_called_once()
    call_kwargs = mock_interactive.call_args[1]
    assert "collection" in call_kwargs
    assert "openai_client" in call_kwargs
    assert "cfg" in call_kwargs
    assert call_kwargs["on_response"] is None  # log_queries=False


@patch("src.oe3_prototipo.chat_interface.run_interactive")
@patch("src.oe3_prototipo.assistant.build_retriever")
def test_run_assistant_with_log_queries_passes_callback(
    mock_build: MagicMock,
    mock_interactive: MagicMock,
    tmp_path: Path,
) -> None:
    """run_assistant con log_queries=True pasa callback a run_interactive."""
    mock_build.return_value = (MagicMock(), MagicMock(), {})

    cfg = {
        "oe1": {},
        "embed": {},
        "retriever": {},
        "llm": {},
        "oe3": {"log_queries": True, "log_dir": "outputs/oe3/logs"},
    }
    paths = MagicMock()
    paths.root = tmp_path
    paths.vectorstore_dir = tmp_path / "data" / "vectorstore"

    run_assistant(cfg, paths, query=None)

    call_kwargs = mock_interactive.call_args[1]
    assert call_kwargs["on_response"] is not None

    # Ejecutar el callback y verificar que escribe en el log
    on_response = call_kwargs["on_response"]
    on_response("¿Cómo controlar plagas?", [{"doc_id": "x", "chunk_index": 0}])

    log_file = tmp_path / "outputs" / "oe3" / "logs" / "queries.log"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    assert "¿Cómo controlar plagas?" in content
    assert "sources: 1" in content
