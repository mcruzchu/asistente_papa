"""Script OE1: Obtención de metadata desde CGSpace y estructura de directorios."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.common.paths import load_paths
from src.oe1_base_conocimiento.metadata import run_metadata

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Obtiene metadata desde CGSpace (discover/search) y crea estructura de directorios"
    )
    ap.add_argument("--config", required=True, help="Ruta a YAML de configuración")
    args = ap.parse_args()

    cfg, paths = load_paths(Path(args.config))

    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    paths.processed_dir.mkdir(parents=True, exist_ok=True)
    paths.outputs_dir.mkdir(parents=True, exist_ok=True)

    run_metadata(cfg=cfg, root=paths.root, outputs_dir=paths.outputs_dir)


if __name__ == "__main__":
    main()
