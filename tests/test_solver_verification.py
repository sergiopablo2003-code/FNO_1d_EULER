"""Tests de la lógica de medición de E1 (``src/evaluation/solver_verification.py``).

No re-verifican el solver (cubierto en ``test_muscl_hllc.py``) sino las
herramientas de medida: orden observado, norma L1 discreta, medias de celda
exactas (frente a la ley integral de conservación) y el contrato de
``metrics.json``. Datos sintéticos en memoria; nunca se lee ``results/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.solver_verification import (
    TORO_PROBLEMS,
    exact_cell_averages,
    l1_errors,
    observed_orders,
    run_e1,
)
from src.solvers.exact_riemann import exact_riemann_solution
from src.state import GasParams, Grid, conservative_to_primitive, primitive_to_conservative

GAS = GasParams(gamma=1.4)
SOD_L, SOD_R = (1.0, 0.0, 1.0), (0.125, 0.0, 0.1)


def _cons(W: tuple[float, float, float]) -> np.ndarray:
    return primitive_to_conservative(np.array(W, dtype=float)[:, None], GAS)[:, 0]


def _flux(W: tuple[float, float, float]) -> np.ndarray:
    rho, u, p = W
    E = p / (GAS.gamma - 1) + 0.5 * rho * u * u
    return np.array([rho * u, rho * u * u + p, u * (E + p)])


# --- 1. Orden observado --------------------------------------------------------

@pytest.mark.parametrize("q", [1.0, 2.0, 2.0 / 3.0])
def test_observed_orders_recovers_power_law(q: float) -> None:
    nxs = [100, 300, 700, 1600]
    errors = 3.7 * np.array(nxs, dtype=float) ** (-q)
    np.testing.assert_allclose(observed_orders(nxs, errors), q, rtol=1e-12)
    per_var = np.stack([errors, 2 * errors, 5 * errors], axis=1)  # (K, 3)
    np.testing.assert_allclose(observed_orders(nxs, per_var), q, rtol=1e-12)


# --- 2. Norma L1 discreta ------------------------------------------------------

def test_l1_errors_norm_properties() -> None:
    rng = np.random.default_rng(0)
    a, b, c = (rng.normal(size=(3, 64)) for _ in range(3))
    dx = 1 / 64
    np.testing.assert_array_equal(l1_errors(a, a, dx), 0.0)
    np.testing.assert_allclose(l1_errors(a, b, dx), l1_errors(b, a, dx))
    assert np.all(l1_errors(a, c, dx) <= l1_errors(a, b, dx) + l1_errors(b, c, dx) + 1e-15)


@pytest.mark.parametrize("nx", [10, 100, 1000])
def test_l1_of_constant_offset_is_resolution_independent(nx: int) -> None:
    """En [0, 1], ``||delta||_1 = delta`` para cualquier malla."""
    a = np.zeros((3, nx))
    delta = np.array([[0.1], [-0.25], [2.0]])
    np.testing.assert_allclose(l1_errors(a + delta, a, Grid(nx).dx), np.abs(delta[:, 0]),
                               rtol=1e-12)


# --- 3. Medias de celda exactas -------------------------------------------------

def test_cell_averages_at_t0_mix_states_by_length_fraction() -> None:
    """La celda [0.4, 0.5) cortada en x0 = 0.425 contiene 1/4 de U_L y 3/4 de U_R
    (x0 alineado con los subpuntos para que el punto medio sea exacto)."""
    grid = Grid(10)
    W = exact_cell_averages(SOD_L, SOD_R, 0.425, 0.0, grid, GAS, n_sub=32)
    np.testing.assert_allclose(W[:, :4], np.array(SOD_L)[:, None] * np.ones(4), rtol=1e-14)
    np.testing.assert_allclose(W[:, 5:], np.array(SOD_R)[:, None] * np.ones(5), rtol=1e-14)
    U_mix = 0.25 * _cons(SOD_L) + 0.75 * _cons(SOD_R)
    W_mix = conservative_to_primitive(U_mix[:, None], GAS)[:, 0]
    np.testing.assert_allclose(W[:, 4], W_mix, rtol=1e-14)


@pytest.mark.parametrize("name", sorted(TORO_PROBLEMS))
def test_cell_averages_satisfy_integral_conservation_law(name: str) -> None:
    """Sin ondas en el contorno: ``∫U(t) = ∫U(0) - t [F(U_R) - F(U_L)]`` (forma
    integral exacta de Euler). Tolerancia: error de la regla del punto medio en
    las <= 3 discontinuidades, ``3 * max|ΔU| * h_sub``."""
    W_L, W_R, x0, t = TORO_PROBLEMS[name]
    grid, n_sub = Grid(50), 512
    W = exact_cell_averages(W_L, W_R, x0, t, grid, GAS, n_sub=n_sub)
    integral = grid.dx * primitive_to_conservative(W, GAS).sum(axis=-1)
    expected = x0 * _cons(W_L) + (1 - x0) * _cons(W_R) - t * (_flux(W_R) - _flux(W_L))
    U_ex = primitive_to_conservative(exact_riemann_solution(W_L, W_R, np.linspace(0, 1, 20001),
                                                            t, x0, GAS), GAS)
    tol = 3 * np.abs(np.diff(U_ex, axis=1)).max(axis=1) * grid.dx / n_sub
    assert np.all(np.abs(integral - expected) <= tol)


def test_cell_average_quadrature_converges_with_subpoints() -> None:
    """Con discontinuidades dentro de una celda el punto medio converge solo como
    O(1/n_sub) en esa celda: se exige decrecimiento monótono en norma L1."""
    grid = Grid(40)
    ns = (8, 32, 128, 512)
    W = {n: exact_cell_averages(SOD_L, SOD_R, 0.5, 0.2, grid, GAS, n_sub=n) for n in ns}
    diffs = [l1_errors(W[b], W[a], grid.dx).max() for a, b in zip(ns[:-1], ns[1:])]
    assert diffs[0] > diffs[1] > diffs[2]


# --- 4. Configuración de los problemas de Toro -----------------------------------

@pytest.mark.parametrize("name", sorted(TORO_PROBLEMS))
def test_no_wave_reaches_the_boundary(name: str) -> None:
    W_L, W_R, x0, t = TORO_PROBLEMS[name]
    W = exact_riemann_solution(W_L, W_R, np.array([0.0, 1.0]), t, x0, GAS)
    np.testing.assert_array_equal(W[:, 0], W_L)
    np.testing.assert_array_equal(W[:, 1], W_R)


# --- 5. run_e1 en miniatura -----------------------------------------------------

def test_run_e1_writes_consistent_deterministic_metrics(tmp_path: Path) -> None:
    kwargs = dict(nxs_toro=(50, 100), nxs_smooth=(32, 64))
    metrics = run_e1(tmp_path / "a", **kwargs)
    run_e1(tmp_path / "b", **kwargs)
    raw_a = (tmp_path / "a" / "metrics.json").read_bytes()
    assert raw_a == (tmp_path / "b" / "metrics.json").read_bytes()
    assert json.loads(raw_a) == metrics

    assert set(metrics) == {"config", "toro", "smooth"}
    assert set(metrics["toro"]) == set(TORO_PROBLEMS)
    for data in metrics["toro"].values():
        assert set(data) == {"W_L", "W_R", "x0", "t", "nx", "l1", "order"}
        for var in ("rho", "u", "p"):
            err = np.array(data["l1"][var])
            assert err.shape == (2,) and np.all(np.isfinite(err)) and np.all(err > 0)
            assert len(data["order"][var]) == 1
        # Monotonía solo en rho y p: en el test 5 el choque izquierdo es casi
        # estacionario y sus oscilaciones post-choque (fenómeno conocido de los
        # choques lentos) hacen que el error en u no decrezca de N=50 a N=100.
        for var in ("rho", "p"):
            assert data["l1"][var][1] < data["l1"][var][0]
    assert metrics["smooth"]["order"][0] >= 1.5
