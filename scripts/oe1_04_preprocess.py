"""Script OE1: Preprocesamiento de PDFs (extracción, OCR, limpieza)."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.common.paths import load_paths
from src.oe1_base_conocimiento.preprocess import run_preprocess


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Preprocesa PDFs del corpus (extracción + limpieza)"
    )
    ap.add_argument("--config", required=True, help="Ruta a YAML de configuración")
    args = ap.parse_args()

    cfg, paths = load_paths(Path(args.config))
    run_preprocess(
        cfg=cfg,
        root=paths.root,
        raw_dir=paths.raw_dir,
        processed_dir=paths.processed_dir,
        outputs_dir=paths.outputs_dir,
    )


if __name__ == "__main__":
    main()
