"""Tests de la figura conjunta de E2–E4 (``src/evaluation/figures.py``).

Datos sintéticos en memoria. Se comprueba la regla de selección del detalle de
E3 (fijada antes de ver la figura: muestra mediana de la familia A según el
error del modelo base, y su choque de mayor salto de presión) y que la figura
se genera sin predicciones, como ocurre en un clon sin los ``.npz``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluation import figures
from src.state import GasParams, primitive_to_conservative

GAS = GasParams()
NX = 128


def _two_shock_state() -> np.ndarray:
    """Dos franjas rápidas: choques en ``x = 0.4`` (``p`` 2 -> 1) y ``x = 0.9`` (``p`` 4 -> 1)."""
    x = (np.arange(NX) + 0.5) / NX
    first, second = (x > 0.1) & (x < 0.4), (x > 0.6) & (x < 0.9)
    fast = first | second
    p = np.where(first, 2.0, np.where(second, 4.0, 1.0))
    return primitive_to_conservative(np.stack([np.where(fast, 1.0, 0.5), np.where(fast, 0.5, -0.5), p]), GAS)


def test_select_shock_zoom_picks_median_riemann_sample_and_strongest_shock() -> None:
    """Familia A con errores 0.1, 0.3, 0.2: su mediana es la muestra 3 (0.2).

    Los errores de la familia B (0.15, 0.17) están elegidos para que la mediana
    de TODAS las muestras sea otra (la 4, de la familia B): así se comprueba que
    la selección se restringe a la familia A.
    """
    U = _two_shock_state()
    UT = np.stack([U] * 5)
    family = np.array(["riemann", "smooth", "riemann", "riemann", "smooth"])
    pred = UT.copy()
    for i, err in ((0, 0.1), (1, 0.15), (2, 0.3), (3, 0.2), (4, 0.17)):
        pred[i] *= 1.0 + err                       # L2 relativo exactamente |err|
    i, j = figures.select_shock_zoom({"UT": UT, "family": family}, pred, GAS)
    assert i == 3
    assert abs((j + 0.5) / NX - 0.9) <= 1.0 / NX   # el salto 4 -> 1, no el 2 -> 1


def _fake_metrics() -> tuple[dict, dict]:
    def rep(v: float) -> dict:
        fam = {"l2_total": {"mean": v}}
        return {"metrics": {"all": fam, "riemann": fam, "smooth": {"l2_total": {"mean": v / 5}}}}

    e2 = {"baseline_persistence": {f: {"l2_total": {"mean": 0.5}} for f in ("all", "riemann", "smooth")},
          "runs": {f"n{n}": dict(rep(0.3 * n ** -0.35), n_train=n) for n in (100, 300, 1000)}}
    e4 = {"solver_repeat": {"nx512": rep(0.03), "nx1024": rep(0.04)},
          "runs": {"modes32": {"k_c": 16, "nx": {"nx256": rep(0.11), "nx512": rep(0.118), "nx1024": rep(0.123)},
                               "fno_repeat": {"nx512": rep(0.119), "nx1024": rep(0.124)}}}}
    return e2, e4


def test_figure_is_built_without_predictions(tmp_path: Path) -> None:
    """Sin datos ni predicciones (clon sin ``.npz``) la figura se genera igual, con el panel (b) vacío."""
    e2, e4 = _fake_metrics()
    path = figures.make_fno_e2_e4_figure(e2, e4, None, None, tmp_path)
    assert path.exists() and path.read_bytes()[:4] == b"%PDF"


def test_figure_with_zoom_is_deterministic(tmp_path: Path) -> None:
    """Con datos y predicciones, dos generaciones dan el mismo PDF byte a byte (sin diffs en Git)."""
    e2, e4 = _fake_metrics()
    U = _two_shock_state()
    test = {"UT": np.stack([U] * 2), "family": np.array(["riemann", "smooth"])}
    preds = {k_c: test["UT"] * (1 + 0.01 * k) for k, k_c in enumerate((8, 16, 32))}
    a = figures.make_fno_e2_e4_figure(e2, e4, test, preds, tmp_path / "a").read_bytes()
    b = figures.make_fno_e2_e4_figure(e2, e4, test, preds, tmp_path / "b").read_bytes()
    assert a == b


# --- Apéndice B (dataset_overview) y E1 -------------------------------------------------

SOD_SHOCK_MACH = 1.6556   # Toro, test 1: p*/p_R = 0.30313/0.1 => M = sqrt(1 + (g+1)/(2g) (p*/p_R - 1))


def _sod_at_t(nx: int = 400) -> np.ndarray:
    """Tubo de Sod resuelto con MUSCL-HLLC en t = 0.25 (contornos transmisivos): un choque, M exacto conocido."""
    from src.evaluation.solver_verification import TORO_PROBLEMS
    from src.solvers.muscl_hllc import solve
    from src.state import Grid, SolverConfig

    W_L, W_R, x0, t = TORO_PROBLEMS["test1"]
    grid = Grid(nx)
    W0 = np.where(grid.x_centers < x0, np.array(W_L)[:, None], np.array(W_R)[:, None])
    return solve(primitive_to_conservative(W0, GAS), grid, GAS, SolverConfig(cfl=0.9, t_final=t), bc="transmissive")


def _overview_train(smooth_seed: int = 1) -> dict[str, np.ndarray]:
    """Dos muestras: familia A con el Sod resuelto y familia B con un estado uniforme (sin choques)."""
    sod = _sod_at_t()
    nx = sod.shape[-1]
    uniform = primitive_to_conservative(np.stack([np.ones(nx), 0.3 * np.ones(nx), np.ones(nx)]), GAS)
    return {"U0": np.stack([sod, uniform]), "UT": np.stack([sod, uniform]),
            "family": np.array(["riemann", "smooth"]), "seeds": np.array([0, smooth_seed]),
            "x": (np.arange(nx) + 0.5) / nx}


def test_shock_mach_samples_recovers_exact_sod_mach_and_ignores_family_b() -> None:
    mach0, machT = figures.shock_mach_samples(_overview_train(), GAS)
    assert machT["riemann"].shape == (1,)                                  # un solo choque: ni contacto ni rarefacción
    assert abs(machT["riemann"][0] - SOD_SHOCK_MACH) / SOD_SHOCK_MACH < 0.02
    assert machT["smooth"].size == 0                                       # estado uniforme: sin choques
    assert mach0.size > 0 and np.all(mach0 > 1.0)                          # un choque tiene M > 1
    other, _ = figures.shock_mach_samples(_overview_train(smooth_seed=12345), GAS)
    np.testing.assert_array_equal(mach0, other)                            # la semilla de B no entra en mach0


def test_dataset_overview_is_deterministic(tmp_path: Path) -> None:
    train = _overview_train()
    mach0, machT = np.array([1.2, 1.5, 2.0]), {"riemann": np.array([1.4]), "smooth": np.array([1.1, 1.2])}
    paths = [tmp_path / "a.pdf", tmp_path / "b.pdf"]
    for p in paths:
        figures.plot_dataset_overview(train, mach0, machT, p, GAS)
    assert paths[0].stat().st_size > 0
    assert paths[0].read_bytes() == paths[1].read_bytes()


def test_make_e1_figures_writes_only_the_convergence_figure(tmp_path: Path) -> None:
    nx = [100, 200, 400]
    toro = {f"test{k}": {"nx": nx, "l1": {"rho": [1e-2, 6e-3, 3e-3]}} for k in range(1, 6)}
    metrics = {"toro": toro, "smooth": {"nx": [32, 64, 128], "l1_rho": [8e-3, 2e-3, 5e-4]}}
    paths = figures.make_e1_figures(metrics, tmp_path)
    assert paths == [tmp_path / "e1_convergence.pdf"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["e1_convergence.pdf"]


# --- Apéndice A (fno_toy_superres) -----------------------------------------------------

def _toy_inputs() -> tuple[dict, dict, dict]:
    """Tres mallas con 5 muestras distinguibles (la muestra j vale j en todas partes)."""
    tests, preds = {}, {}
    for nx in (16, 32, 64):
        U = np.broadcast_to(np.arange(5.0)[:, None, None], (5, 1, nx)).copy()
        tests[nx] = {"x": np.arange(nx) / nx, "U0": U, "UT": U + 0.5}
        preds[nx] = U + 0.49
    rel = {nx: np.array([0.5, 0.1, 0.3, 0.9, 0.2], dtype=np.float32) for nx in tests}   # mediana: 0.3, muestra 2
    return tests, preds, rel


def test_toy_figure_shows_the_median_error_sample(tmp_path: Path) -> None:
    import matplotlib.pyplot as plt

    tests, preds, rel = _toy_inputs()
    fig = figures.plot_toy_superres(tests, preds, rel, tmp_path / "toy.pdf", close=False)
    assert plt.fignum_exists(fig.number)                                  # close=False la deja abierta
    exact = fig.axes[0].lines[1]                                           # u(x,T) exacta en la malla fina
    np.testing.assert_array_equal(exact.get_ydata(), tests[64]["UT"][2, 0])
    plt.close(fig)
    fig2 = figures.plot_toy_superres(tests, preds, rel, tmp_path / "toy2.pdf")
    assert not plt.fignum_exists(fig2.number)


def test_toy_figure_is_deterministic(tmp_path: Path) -> None:
    tests, preds, rel = _toy_inputs()
    paths = [tmp_path / "a.pdf", tmp_path / "b.pdf"]
    for p in paths:
        figures.plot_toy_superres(tests, preds, rel, p)
    assert paths[0].read_bytes() == paths[1].read_bytes()
