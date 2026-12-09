"""Script maestro del pipeline reproducible (Tarea 14b: FNO para Euler 1D).

Ejecuta, en orden, todas las etapas que regeneran las figuras y tablas de
``results/`` usadas en ``report/``. Cada fase del ROADMAP añade aquí su etapa
como una llamada a funciones de ``src/`` (nunca lógica numérica inline).

Por defecto cada etapa **lee** su ``metrics.json`` versionado si existe (y solo
lo calcula si falta) y **siempre** regenera sus figuras. ``--rerun`` fuerza el
recálculo de todas las métricas desde cero.

La etapa ``data`` genera el dataset de Euler en ``data/`` (fuera de Git) sólo
si falta algún archivo; ``--rerun`` lo regenera (unos 10 min en CPU).

Uso::

    pytest && python run_all.py            # figuras a partir de resultados guardados
    python run_all.py --rerun              # recalcula todo
    python run_all.py --stage data         # sólo una etapa (all, e1, data)
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")  # sin ventana: reproducible en terminal/servidor; antes de pyplot
from src.data.generate import (  # noqa: E402
    TEST_SEED_START,
    TRAIN_SEED_START,
    default_solver_config,
    generate_split,
    save_npz,
    select_seeds,
)
from src.data.ood import OOD_NAMES, generate_ood_case  # noqa: E402
from src.evaluation.figures import make_e1_figures  # noqa: E402
from src.evaluation.solver_verification import run_e1  # noqa: E402
from src.state import GasParams  # noqa: E402

ROOT: Path = Path(__file__).resolve().parent
RESULTS_DIR: Path = ROOT / "results"
DATA_DIR: Path = ROOT / "data"
N_TRAIN, N_TEST, NX_TRAIN, NX_TESTS, N_STEPS = 1000, 200, 256, (256, 512, 1024), 10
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


def _data_files() -> list[Path]:
    return ([DATA_DIR / f"train_{NX_TRAIN}.npz"]
            + [DATA_DIR / f"test_{nx}.npz" for nx in NX_TESTS]
            + [DATA_DIR / "ood" / f"{name}.npz" for name in OOD_NAMES])


def stage_data(rerun: bool) -> None:
    """Fase 3: dataset de Euler 1D (train 1000 en 256, test 200 en 256/512/1024, OOD)."""
    print("[data] dataset de Euler 1D")
    if not rerun and all(f.exists() for f in _data_files()):
        print("  ya existe; se omite (usar --rerun para regenerar)")
        return
    gas, cfg = GasParams(), default_solver_config()
    t0 = time.perf_counter()
    seeds, fams, stats = select_seeds(N_TRAIN, TRAIN_SEED_START, gas, cfg)
    print(f"  semillas train: {stats}  ({time.perf_counter() - t0:.0f} s)")
    path = save_npz(DATA_DIR / f"train_{NX_TRAIN}.npz",
                    generate_split(seeds, fams, NX_TRAIN, gas, cfg, N_STEPS, extra_meta=stats))
    print(f"  {path.relative_to(ROOT)}  ({time.perf_counter() - t0:.0f} s)")
    seeds, fams, stats = select_seeds(N_TEST, TEST_SEED_START, gas, cfg)
    print(f"  semillas test: {stats}")
    for nx in NX_TESTS:
        n_steps = N_STEPS if nx == NX_TRAIN else None   # U_traj sólo en 256 (E5)
        path = save_npz(DATA_DIR / f"test_{nx}.npz",
                        generate_split(seeds, fams, nx, gas, cfg, n_steps, extra_meta=stats))
        print(f"  {path.relative_to(ROOT)}  ({time.perf_counter() - t0:.0f} s)")
    for name in OOD_NAMES:
        path = save_npz(DATA_DIR / "ood" / f"{name}.npz", generate_ood_case(name, NX_TRAIN, gas, cfg))
        print(f"  {path.relative_to(ROOT)}")
    print(f"  total {time.perf_counter() - t0:.0f} s")


def main() -> None:
    """Ejecuta el pipeline completo en orden de fases."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun", action="store_true",
                        help="recalcula todas las métricas en lugar de leer metrics.json")
    parser.add_argument("--stage", choices=("all", "e1", "data"), default="all",
                        help="etapa a ejecutar (por defecto, todas)")
    args = parser.parse_args()
    if args.stage in ("all", "e1"):
        stage_e1(args.rerun)
    # Fase 2: la figura del apéndice (fno_toy_superres.pdf) se integrará en la Fase 5
    if args.stage in ("all", "data"):
        stage_data(args.rerun)
    # Fase 4: experimentos E2–E7                       -> pendiente


if __name__ == "__main__":
    main()
