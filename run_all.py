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
    python run_all.py --stage data         # sólo una etapa (all, toy, e1, data, e2, e3, e4, e5, e6, e7)

Las etapas ``toy`` y de la Fase 4 (``e2``, ``e3``, ...) entrenan FNO en CPU (toy: unos 7 min; E2: unos 50; E3: unos 40; E5: unos 60; E6: unos 20)
sólo si falta su ``metrics.json`` o con ``--rerun``. ``e4`` sólo evalúa los modelos de E3.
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
    has_shock,
    save_npz,
    select_seeds,
)
from src.data.ood import OOD_NAMES, generate_ood_case  # noqa: E402
from src.evaluation.figures import (  # noqa: E402
    make_dataset_overview_figure,
    make_e1_figures,
    make_fno_e2_e4_figure,
    make_toy_figure,
)
from src.evaluation.solver_verification import run_e1  # noqa: E402
from src.solvers.muscl_hllc import solve  # noqa: E402
from src.state import GasParams, Grid  # noqa: E402
from src.training.experiments import (  # noqa: E402
    load_split,
    run_e2,
    run_e3,
    run_e4,
    run_e5,
    run_e6,
    run_e7,
    run_toy_diffusion,
    toy_diffusion_datasets,
)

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


def stage_toy(rerun: bool) -> None:
    """Apéndice A: FNO de juguete en la ecuación del calor (unos 7 min de entrenamiento en CPU)."""
    print("[toy] FNO de juguete (difusión)")
    out_dir = RESULTS_DIR / "toy_diffusion"
    train, tests = toy_diffusion_datasets()
    metrics = _load_or_run(out_dir / "metrics.json", rerun, lambda: run_toy_diffusion(out_dir, train, tests))
    for nx, v in metrics["nx"].items():
        print(f"  {nx}: error L2 relativo {v['rel_l2_mean']:.3e} ± {v['rel_l2_std']:.1e}")
    print(f"  error fino / error de entrenamiento = {metrics['superres_ratio']:.4f} (criterio <= 1.05)")
    path = make_toy_figure(metrics, out_dir, tests, FIGURES_DIR)
    print(f"  figura {path.relative_to(ROOT)}")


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
    else:
        _generate_data()
    path = make_dataset_overview_figure(load_split(DATA_DIR / f"train_{NX_TRAIN}.npz"), FIGURES_DIR)
    print(f"  figura {path.relative_to(ROOT)}")


def _generate_data() -> None:
    """Genera los conjuntos de entrenamiento, prueba y OOD (unos 12 min en CPU)."""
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


def stage_e2(rerun: bool) -> None:
    """E2: error del FNO frente al tamaño del conjunto de entrenamiento (100, 300, 1000)."""
    print("[E2] tamaño del conjunto de entrenamiento")
    out_dir = RESULTS_DIR / "E2_dataset_size"

    def run() -> dict:
        train = load_split(DATA_DIR / f"train_{NX_TRAIN}.npz")
        test = load_split(DATA_DIR / f"test_{NX_TRAIN}.npz")
        return run_e2(out_dir, train, test, GasParams())

    metrics = _load_or_run(out_dir / "metrics.json", rerun, run)
    base = metrics["baseline_persistence"]["all"]["l2_total"]["mean"]
    print(f"  referencia U_pred = U0: L2 medio {base:.4f}")
    for name, r in metrics["runs"].items():
        l2 = r["metrics"]["all"]["l2_total"]["mean"]
        print(f"  {name}: L2 medio {l2:.4f}  ({r['train_time_s']:.0f} s de entrenamiento)")


def stage_e3(rerun: bool) -> None:
    """E3: modos de Fourier (k_c = 8, 16, 32); reutiliza el modelo n1000 de E2 para k_c = 16."""
    print("[E3] modos de Fourier")
    out_dir = RESULTS_DIR / "E3_fourier_modes"

    def run() -> dict:
        e2_dir = RESULTS_DIR / "E2_dataset_size"
        e2 = json.loads((e2_dir / "metrics.json").read_text(encoding="utf-8"))
        train = load_split(DATA_DIR / f"train_{NX_TRAIN}.npz")
        test = load_split(DATA_DIR / f"test_{NX_TRAIN}.npz")
        return run_e3(out_dir, train, test, GasParams(),
                      reuse={32: (e2["runs"]["n1000"], e2_dir / "n1000")})

    metrics = _load_or_run(out_dir / "metrics.json", rerun, run)
    for name, r in metrics["modes"].items():
        a, g = r["metrics"]["all"], r["gibbs"]["all"]
        print(f"  {name} (k_c = {r['k_c']}): L2 {a['l2_total']['mean']:.4f}, "
              f"TV(p) {g['tv_ratio_p']['median']:.3f}, sobreoscilación p {g['overshoot_p']['median']:.3f}")


def stage_e4(rerun: bool) -> None:
    """E4: superresolución (256 -> 512, 1024) de los tres modelos de E3, sin reentrenar."""
    print("[E4] superresolución")
    out_dir = RESULTS_DIR / "E4_superresolution"

    def run() -> dict:
        e3_dir = RESULTS_DIR / "E3_fourier_modes"
        e3 = json.loads((e3_dir / "metrics.json").read_text(encoding="utf-8"))
        runs = {name: (r, RESULTS_DIR / r["reused_from"] if "reused_from" in r else e3_dir / name)
                for name, r in e3["modes"].items()}
        tests = {nx: load_split(DATA_DIR / f"test_{nx}.npz") for nx in NX_TESTS}
        return run_e4(out_dir, runs, tests, GasParams(), nx_train=NX_TRAIN)

    metrics = _load_or_run(out_dir / "metrics.json", rerun, run)
    for nx, rep in metrics["solver_repeat"].items():
        print(f"  solver 256 repetido, {nx}: L2 {rep['metrics']['all']['l2_total']['mean']:.4f}")
    for name, r in metrics["runs"].items():
        direct = ", ".join(f"{nx} {v['metrics']['all']['l2_total']['mean']:.4f}" for nx, v in r["nx"].items())
        rep = ", ".join(f"{nx} {v['metrics']['all']['l2_total']['mean']:.4f}" for nx, v in r["fno_repeat"].items())
        print(f"  {name} (k_c = {r['k_c']}): directo {direct} | 256 repetido {rep}")
    _figure_e2_e4(metrics)


def _figure_e2_e4(e4: dict) -> None:
    """Figura conjunta de E2–E4. El detalle de E3 necesita ``data/test_256.npz`` y los
    ``predictions.npz`` (fuera de Git); si faltan, ese panel queda vacío con un aviso."""
    e2 = json.loads((RESULTS_DIR / "E2_dataset_size" / "metrics.json").read_text(encoding="utf-8"))
    test_path = DATA_DIR / f"test_{NX_TRAIN}.npz"
    pred_paths = {r["k_c"]: RESULTS_DIR / "E4_superresolution" / name / f"nx{NX_TRAIN}" / "predictions.npz"
                  for name, r in e4["runs"].items()}
    test = preds = None
    if test_path.exists() and all(p.exists() for p in pred_paths.values()):
        test = load_split(test_path)
        preds = {k_c: load_split(p)["U_pred"] for k_c, p in pred_paths.items()}
    else:
        print("  aviso: faltan datos o predicciones; el panel (b) de la figura queda vacío")
    path = make_fno_e2_e4_figure(e2, e4, test, preds, FIGURES_DIR)
    print(f"  figura {path.relative_to(ROOT)}")


def stage_e5(rerun: bool) -> None:
    """E5: directo (n1000 de E2) frente a 2, 5 y 10 pasos autorregresivos."""
    print("[E5] directo frente a autorregresivo")
    out_dir = RESULTS_DIR / "E5_direct_vs_autoregressive"

    def run() -> dict:
        e2_dir = RESULTS_DIR / "E2_dataset_size"
        e2 = json.loads((e2_dir / "metrics.json").read_text(encoding="utf-8"))
        train = load_split(DATA_DIR / f"train_{NX_TRAIN}.npz")
        test = load_split(DATA_DIR / f"test_{NX_TRAIN}.npz")
        return run_e5(out_dir, train, test, GasParams(), direct=(e2["runs"]["n1000"], e2_dir / "n1000"))

    metrics = _load_or_run(out_dir / "metrics.json", rerun, run)
    for name, r in metrics["runs"].items():
        a = r["metrics"]["all"]
        print(f"  {name}: L2 en T {a['l2_total']['mean']:.4f}, física {a['physical']:.3f}, "
              f"inferencia {1e3 * r['inference_time_mean_s']:.1f} ms")


def stage_e6(rerun: bool) -> None:
    """E6: entrada primitiva frente a conservativa y casos fuera de distribución."""
    print("[E6] fuera de distribución y variables de entrada")
    out_dir = RESULTS_DIR / "E6_ood_and_variables"

    def run() -> dict:
        e2_dir, e5_dir = RESULTS_DIR / "E2_dataset_size", RESULTS_DIR / "E5_direct_vs_autoregressive"
        e2 = json.loads((e2_dir / "metrics.json").read_text(encoding="utf-8"))
        e5 = json.loads((e5_dir / "metrics.json").read_text(encoding="utf-8"))
        train = load_split(DATA_DIR / f"train_{NX_TRAIN}.npz")
        test = load_split(DATA_DIR / f"test_{NX_TRAIN}.npz")
        ood = {name: load_split(DATA_DIR / "ood" / f"{name}.npz") for name in OOD_NAMES}
        return run_e6(out_dir, train, test, ood, GasParams(), base=(e2["runs"]["n1000"], e2_dir / "n1000"),
                      autoregressive=(e5["runs"]["n5"], e5_dir / "n5"))

    metrics = _load_or_run(out_dir / "metrics.json", rerun, run)
    for name, r in metrics["inputs"].items():
        a = r["metrics"]["all"]
        print(f"  entrada {name}: L2 {a['l2_total']['mean']:.4f}, física {a['physical']:.3f}")
    for case, models in metrics["ood"].items():
        print(f"  {case}: " + ", ".join(f"{m} {v['l2_total']:.3f}{'' if v['physical'] else ' (no física)'}"
                                        for m, v in models.items()))


def stage_e7(rerun: bool) -> None:
    """E7: tiempos en CPU (solver y FNO) y punto de equilibrio N*. Medir con la máquina en reposo."""
    print("[E7] coste y punto de equilibrio")
    out_dir = RESULTS_DIR / "E7_cost_breakeven"

    def run() -> dict:
        gas, cfg = GasParams(), default_solver_config()
        e2 = json.loads((RESULTS_DIR / "E2_dataset_size" / "metrics.json").read_text(encoding="utf-8"))
        e3 = json.loads((RESULTS_DIR / "E3_fourier_modes" / "metrics.json").read_text(encoding="utf-8"))
        e5 = json.loads((RESULTS_DIR / "E5_direct_vs_autoregressive" / "metrics.json").read_text(encoding="utf-8"))
        tests = {nx: load_split(DATA_DIR / f"test_{nx}.npz") for nx in NX_TESTS}
        train = load_split(DATA_DIR / f"train_{NX_TRAIN}.npz")
        meta = json.loads(str(train["meta"]))
        base_dir = RESULTS_DIR / "E2_dataset_size" / "n1000"
        models = [{"name": "direct_kc8", "summary": e3["modes"]["modes16"],
                   "run_dir": RESULTS_DIR / "E3_fourier_modes" / "modes16", "nx": [NX_TRAIN]},
                  {"name": "direct_kc16", "summary": e2["runs"]["n1000"], "run_dir": base_dir, "nx": list(NX_TESTS)},
                  {"name": "direct_kc32", "summary": e3["modes"]["modes64"],
                   "run_dir": RESULTS_DIR / "E3_fourier_modes" / "modes64", "nx": [NX_TRAIN]}]
        models += [{"name": f"autoregressive_n{n}", "summary": e5["runs"][f"n{n}"], "n": n,
                    "run_dir": RESULTS_DIR / "E5_direct_vs_autoregressive" / f"n{n}", "nx": [NX_TRAIN]}
                   for n in (2, 5, 10)]
        smooth_seeds = [int(s) for s, f in zip(train["seeds"], train["family"]) if f == "smooth"][:10]
        return run_e7(out_dir, tests, models,
                      solve_fn=lambda u, nx: solve(u, Grid(nx), gas, cfg),
                      detector_fn=lambda seed: has_shock(seed, "smooth", gas, cfg),
                      detector_seeds=smooth_seeds, n_train=N_TRAIN, n_detector_calls=meta["smooth_tried"])

    metrics = _load_or_run(out_dir / "metrics.json", rerun, run)
    for nx, v in metrics["solver"].items():
        print(f"  solver {nx}: {1e3 * v['mean_s']:.1f} ms")
    d = metrics["data_cost_s"]
    print(f"  datos: literal {d['literal']:.0f} s, real {d['real']:.0f} s")
    for name, m in metrics["models"].items():
        for nx, v in m["nx"].items():
            print(f"  {name} {nx}: {1e3 * v['single_s']:.2f} ms (x{v['speedup_single']:.1f}), "
                  f"N* real {v['n_star']['single_real']:.0f}")


def main() -> None:
    """Ejecuta el pipeline completo en orden de fases."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rerun", action="store_true",
                        help="recalcula todas las métricas en lugar de leer metrics.json")
    parser.add_argument("--stage", choices=("all", "toy", "e1", "data", "e2", "e3", "e4", "e5", "e6", "e7"), default="all",
                        help="etapa a ejecutar (por defecto, todas)")
    args = parser.parse_args()
    if args.stage in ("all", "toy"):
        stage_toy(args.rerun)
    if args.stage in ("all", "e1"):
        stage_e1(args.rerun)
    # Fase 2: la figura del apéndice (fno_toy_superres.pdf) se integrará en la Fase 5
    if args.stage in ("all", "data"):
        stage_data(args.rerun)
    if args.stage in ("all", "e2"):
        stage_e2(args.rerun)
    if args.stage in ("all", "e3"):
        stage_e3(args.rerun)
    if args.stage in ("all", "e4"):
        stage_e4(args.rerun)
    if args.stage in ("all", "e5"):
        stage_e5(args.rerun)
    if args.stage in ("all", "e6"):
        stage_e6(args.rerun)
    if args.stage in ("all", "e7"):
        stage_e7(args.rerun)


if __name__ == "__main__":
    main()
