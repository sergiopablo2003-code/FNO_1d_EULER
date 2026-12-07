"""Script maestro del pipeline reproducible (Tarea 14b: FNO para Euler 1D).

Ejecuta, en orden, todas las etapas que regeneran las figuras y tablas de
``results/`` usadas en ``report/``. Cada fase del ROADMAP añade aquí su etapa
como una llamada a funciones de ``src/`` (nunca lógica numérica inline).

Por defecto cada etapa **lee** su ``metrics.json`` versionado si existe (y solo
lo calcula si falta) y **siempre** regenera sus figuras. ``--rerun`` fuerza el
recálculo de todas las métricas desde cero.

Uso::

    pytest && python run_all.py            # figuras a partir de resultados guardados
    python run_all.py --rerun              # recalcula todo
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventana: reproducible en terminal/servidor; antes de pyplot
from src.evaluation.figures import make_e1_figures  # noqa: E402
from src.evaluation.solver_verification import run_e1  # noqa: E402

ROOT: Path = Path(__file__).resolve().parent
RESULTS_DIR: Path = ROOT / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"


def _load_or_run(metrics_path: Path, rerun: bool, run: Callable[[], dict]) -> dict:
    """Devuelve las métricas: ejecuta ``run()`` si ``rerun`` o si el JSON no existe."""
    if rerun or not metrics_path.exists():
        print(f"  calculando {metrics_path.relative_to(ROOT)} ...")
        return run()
    print(f"  leyendo {metrics_path.relative_to(ROOT)}")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def stage_e1(rerun: bool) -> None:
    """E1: verificación de MUSCL-Hancock + HLLC frente a soluciones exactas."""
    print("[E1] verificación del solver")
    out_dir = RESULTS_DIR / "E1_solver_verification"
    metrics = _load_or_run(out_dir / "metrics.json", rerun, lambda: run_e1(out_dir))
    for path in make_e1_figures(metrics, FIGURES_DIR):
        print(f"  figura {path.relative_to(ROOT)}")


def main() -> None:
    """Ejecuta el pipeline completo en orden de fases."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun", action="store_true",
                        help="recalcula todas las métricas en lugar de leer metrics.json")
    args = parser.parse_args()
    stage_e1(args.rerun)
    # Fase 2: FNO de juguete (difusión)                -> pendiente
    # Fase 3: generación y auditoría del dataset       -> pendiente
    # Fase 4: experimentos E2–E7                       -> pendiente


if __name__ == "__main__":
    main()
