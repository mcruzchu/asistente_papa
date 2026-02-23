"""Script OE1: Descarga de PDFs desde CGSpace (API REST)."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.common.paths import load_paths
from src.oe1_base_conocimiento.download import run_download

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Descarga PDFs desde CGSpace (API REST)"
    )
    ap.add_argument("--config", required=True, help="Ruta a YAML de configuración")
    args = ap.parse_args()

    cfg, paths = load_paths(Path(args.config))
    paths.raw_dir.mkdir(parents=True, exist_ok=True)

    run_download(
        cfg=cfg,
        root=paths.root,
        raw_dir=paths.raw_dir,
        outputs_dir=paths.outputs_dir,
    )


if __name__ == "__main__":
    main()
