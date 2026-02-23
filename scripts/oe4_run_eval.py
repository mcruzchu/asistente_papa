"""Script OE4: Ejecuta la evaluación del prototipo con LLM como juez."""
from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from src.common.paths import load_paths
from src.oe4_evaluacion.llm_judge import run_evaluation


def main() -> None:
    ap = argparse.ArgumentParser(description="Evalúa el asistente con conjunto de consultas")
    ap.add_argument("--config", required=True, help="Ruta a YAML de configuración")
    ap.add_argument("--output", "-o", help="Ruta de salida para resultados CSV")
    args = ap.parse_args()

    cfg, paths = load_paths(Path(args.config))
    paths.outputs_dir.mkdir(parents=True, exist_ok=True)
    run_evaluation(cfg, paths, output=args.output)


if __name__ == "__main__":
    main()
