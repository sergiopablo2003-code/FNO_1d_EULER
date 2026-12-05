"""Script maestro del pipeline reproducible (Tarea 14b: FNO para Euler 1D).

Ejecuta, en orden, todas las etapas que regeneran las figuras y tablas de
``results/`` usadas en ``report/``. Cada fase del ROADMAP añadirá aquí su
etapa como una llamada a funciones de ``src/`` (nunca lógica numérica inline).

Uso::

    pytest && python run_all.py
"""

from __future__ import annotations

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parent
RESULTS_DIR: Path = ROOT / "results"


def main() -> None:
    """Ejecuta el pipeline completo. Por ahora (Fase 0) solo prepara ``results/``."""
    RESULTS_DIR.mkdir(exist_ok=True)
    # Fase 1: verificación de solvers (E1)            -> pendiente
    # Fase 2: FNO de juguete (difusión)                -> pendiente
    # Fase 3: generación y auditoría del dataset       -> pendiente
    # Fase 4: experimentos E2–E7                       -> pendiente
    print(f"run_all: nada que ejecutar todavía (resultados en {RESULTS_DIR}).")


if __name__ == "__main__":
    main()
