"""Script OE1: Generación de embeddings y construcción del vector store."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from src.common.paths import load_paths
from src.oe1_base_conocimiento.embeddings import run_embed

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Genera embeddings y construye índice vectorial (ChromaDB)"
    )
    ap.add_argument("--config", required=True, help="Ruta a YAML de configuración")
    args = ap.parse_args()

    cfg, paths = load_paths(Path(args.config))
    run_embed(
        cfg=cfg,
        root=paths.root,
        processed_dir=paths.processed_dir,
        vectorstore_dir=paths.vectorstore_dir,
        outputs_dir=paths.outputs_dir,
    )


if __name__ == "__main__":
    main()
