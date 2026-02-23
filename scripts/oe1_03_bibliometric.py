"""Script OE1: Análisis bibliométrico del corpus de papa (solo documentos con PDF)."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.common.paths import load_paths
from src.oe1_base_conocimiento.bibliometric import run_bibliometric


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Análisis bibliométrico del corpus (solo docs con PDF descargado)"
    )
    ap.add_argument("--config", required=True, help="Ruta a YAML de configuración")
    args = ap.parse_args()

    cfg, paths = load_paths(Path(args.config))
    run_bibliometric(
        cfg=cfg,
        root=paths.root,
        outputs_dir=paths.outputs_dir,
    )


if __name__ == "__main__":
    main()
