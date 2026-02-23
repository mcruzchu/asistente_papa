"""Script OE3: Ejecuta el asistente virtual para consultas interactivas."""
from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from src.common.paths import load_paths
from src.oe3_prototipo.assistant import run_assistant


def main() -> None:
    ap = argparse.ArgumentParser(description="Ejecuta el asistente virtual de papa")
    ap.add_argument("--config", required=True, help="Ruta a YAML de configuración")
    ap.add_argument("--query", "-q", help="Consulta única (modo no interactivo)")
    args = ap.parse_args()

    cfg, paths = load_paths(Path(args.config))
    run_assistant(cfg, paths, query=args.query)


if __name__ == "__main__":
    main()
