"""OE1: Descarga de documentos desde CGSpace (API REST)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.common.paths import abs_path
from src.oe1_base_conocimiento.cgspace_client import CGSpaceClient

logger = logging.getLogger(__name__)


def run_download(
    cfg: dict[str, Any],
    root: Path,
    raw_dir: Path,
    outputs_dir: Path,
) -> None:
    """
    Descarga PDFs desde CGSpace para cada uuid en metadata.csv.
    Consulta la API REST, localiza bitstreams PDF, descarga y registra en corpus_index.csv.
    Omite descarga si el PDF ya existe (reproducibilidad sin re-descargar).
    """
    download_cfg = cfg.get("download", {})
    user_agent = download_cfg.get("user_agent", "asistente_papa/0.1")
    timeout = download_cfg.get("timeout_sec", 60)

    oe1_cfg = cfg.get("oe1", {})
    metadata_csv = abs_path(root, oe1_cfg.get("metadata_csv", "outputs/oe1/metadata.csv"))
    corpus_index_csv = abs_path(root, oe1_cfg.get("corpus_index_csv", "outputs/oe1/corpus_index.csv"))

    if not metadata_csv.exists():
        raise FileNotFoundError(f"No existe metadata: {metadata_csv}")

    df_meta = pd.read_csv(metadata_csv, encoding="utf-8")
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    corpus_index_csv.parent.mkdir(parents=True, exist_ok=True)

    client = CGSpaceClient(user_agent=user_agent, timeout=timeout, delay_sec=1.0)

    corpus_rows = []
    for _, row in tqdm(df_meta.iterrows(), total=len(df_meta), desc="Descargando PDFs"):
        uuid_val = str(row.get("uuid", "")).strip()
        if not uuid_val:
            continue

        dest_path = raw_dir / f"{uuid_val}.pdf"
        doi = str(row.get("doi", "") or "").strip()

        if dest_path.exists():
            corpus_rows.append({
                "uuid": uuid_val,
                "path": str(dest_path.resolve()),
                "has_pdf": True,
                "doi": doi,
            })
            continue

        pdf_url = client.get_pdf_url_for_item(uuid_val)
        if not pdf_url:
            corpus_rows.append({
                "uuid": uuid_val,
                "path": "",
                "has_pdf": False,
                "doi": doi,
            })
            continue

        ok = client.download_pdf(pdf_url, dest_path)
        corpus_rows.append({
            "uuid": uuid_val,
            "path": str(dest_path.resolve()) if ok else "",
            "has_pdf": ok,
            "doi": doi or "",
        })

    df_corpus = pd.DataFrame(corpus_rows)
    df_corpus.to_csv(corpus_index_csv, index=False, encoding="utf-8")
    logger.info("corpus_index.csv guardado: %s (%d filas)", corpus_index_csv, len(df_corpus))
