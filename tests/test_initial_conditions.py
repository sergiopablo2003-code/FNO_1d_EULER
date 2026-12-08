"""Tests de las condiciones iniciales aleatorias de Euler 1D (``src/data/initial_conditions.py``).

Se derivan de la especificación:
* medias de celda exactas de funciones constantes a trozos, calculadas a mano;
* medias de la familia suave frente a una integración adaptativa independiente (``scipy``);
* alineación por semilla entre resoluciones (requisito de E4);
* rangos y distribución estadística de los parámetros;
* positividad y reproducibilidad.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from src.data.initial_conditions import (
    BG_RHO_P_RANGE,
    MIN_GAP,
    P_RANGE,
    RHO_RANGE,
    U_RANGE,
    RiemannParams,
    SmoothParams,
    riemann_cell_averages,
    sample_initial_condition,
    sample_riemann_params,
    sample_smooth_params,
    smooth_cell_averages,
    smooth_primitives,
)
from src.state import GasParams, conservative_to_primitive, primitive_to_conservative

GAS = GasParams()
FAMILIES = ("riemann", "smooth")


def _U(rho: float, u: float, p: float) -> np.ndarray:
    return primitive_to_conservative(np.array([[rho], [u], [p]]), GAS)[:, 0]


# --- Familia A: medias de celda exactas --------------------------------------

def test_cut_cell_is_volume_weighted_average() -> None:
    """Un salto a una fracción theta de la celda da theta*U_izq + (1-theta)*U_der."""
    WL, WR = (1.0, 0.5, 1.0), (0.125, -0.3, 0.1)
    nx, theta = 10, 0.3
    x_jump = (4 + theta) / nx               # dentro de la celda 4
    params = RiemannParams(np.array([x_jump, 0.75]), np.array([WL, WR]))
    U = riemann_cell_averages(params, nx, GAS)
    # El tramo [x_jump, 0.75) tiene el estado WL; [0.75, 1) y [0, x_jump) tienen WR.
    expected_cut = theta * _U(*WR) + (1 - theta) * _U(*WL)
    np.testing.assert_allclose(U[:, 4], expected_cut, rtol=1e-14)
    np.testing.assert_allclose(U[:, 2], _U(*WR), rtol=1e-14)   # continuación periódica
    np.testing.assert_allclose(U[:, 6], _U(*WL), rtol=1e-14)
    np.testing.assert_allclose(U[:, 9], _U(*WR), rtol=1e-14)


def test_jump_on_cell_edge_creates_no_mixed_cells() -> None:
    params = RiemannParams(np.array([0.25, 0.5]), np.array([(2.0, 0.0, 2.0), (0.5, 0.0, 0.5)]))
    U = riemann_cell_averages(params, 8, GAS)
    states = {tuple(np.round(U[:, j], 12)) for j in range(8)}
    assert len(states) == 2


def test_total_integral_equals_sum_of_state_times_length() -> None:
    rng = np.random.default_rng(5)
    for _ in range(20):
        params = sample_riemann_params(rng)
        pos = params.positions
        lengths = np.diff(np.append(pos, pos[0] + 1.0))
        U_states = primitive_to_conservative(params.W_states.T, GAS)
        expected = (U_states * lengths).sum(axis=1)
        for nx in (37, 256):  # una malla "rara" y la de entrenamiento
            np.testing.assert_allclose(riemann_cell_averages(params, nx, GAS).mean(axis=1),
                                       expected, rtol=1e-13)


# --- Familia B: medias frente a una integración independiente ---------------

def test_smooth_cell_averages_match_adaptive_quadrature() -> None:
    params = sample_smooth_params(np.random.default_rng(11), GAS)
    nx = 64
    U = smooth_cell_averages(params, nx, GAS)

    def conservative(x: float, v: int) -> float:
        W = smooth_primitives(params, np.array([x]))
        return primitive_to_conservative(W, GAS)[v, 0]

    for j in (0, 17, 63):
        for v in range(3):
            ref = quad(conservative, j / nx, (j + 1) / nx, args=(v,), epsabs=1e-15, epsrel=1e-13)[0]
            assert U[v, j] == pytest.approx(ref * nx, rel=1e-12, abs=1e-13)


def test_single_mode_density_integrates_to_background() -> None:
    """Las senoidales periódicas integran 0: la masa total es exactamente rho0."""
    params = SmoothParams(W0=np.array([1.3, 0.0, 0.9]), amplitudes=np.array([0.4, 0.0, 0.0]),
                          weights=np.array([[0, 1.0, 0, 0], [1.0, 0, 0, 0], [1.0, 0, 0, 0]]),
                          phases=np.zeros((3, 4)))
    U = smooth_cell_averages(params, 128, GAS)
    assert U[0].mean() == pytest.approx(1.3, rel=1e-14)
    np.testing.assert_allclose(U[1], 0.0, atol=1e-15)


# --- Alineación entre resoluciones (E4) ------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_same_seed_is_the_same_function_at_every_resolution(family: str) -> None:
    for seed in range(10):
        fine = sample_initial_condition(seed, family, 1024)
        mid = sample_initial_condition(seed, family, 512)
        coarse = sample_initial_condition(seed, family, 256)
        np.testing.assert_allclose(fine.reshape(3, 512, 2).mean(-1), mid, atol=1e-13)
        np.testing.assert_allclose(fine.reshape(3, 256, 4).mean(-1), coarse, atol=1e-13)
        np.testing.assert_allclose(fine.mean(-1), coarse.mean(-1), atol=1e-14)


# --- Rangos y distribución --------------------------------------------------

def test_riemann_parameter_ranges_and_distribution() -> None:
    rng = np.random.default_rng(0)
    samples = [sample_riemann_params(rng) for _ in range(500)]
    n_jumps = np.array([len(s.positions) for s in samples])
    assert set(n_jumps) == {2, 3, 4}
    for s in samples:
        gaps = np.diff(np.append(s.positions, s.positions[0] + 1.0))
        assert gaps.min() >= MIN_GAP and np.all((s.positions >= 0) & (s.positions < 1))
    W = np.concatenate([s.W_states for s in samples])
    assert RHO_RANGE[0] <= W[:, 0].min() and W[:, 0].max() <= RHO_RANGE[1]
    assert U_RANGE[0] <= W[:, 1].min() and W[:, 1].max() <= U_RANGE[1]
    assert P_RANGE[0] <= W[:, 2].min() and W[:, 2].max() <= P_RANGE[1]
    # log(rho) uniforme en [log 0.1, log 2]: media y desviación teóricas (4 errores estándar)
    lo, hi = np.log(RHO_RANGE)
    mean_th, std_th = (lo + hi) / 2, (hi - lo) / np.sqrt(12)
    assert abs(np.log(W[:, 0]).mean() - mean_th) < 4 * std_th / np.sqrt(len(W))


def test_smooth_parameters_bound_the_perturbation() -> None:
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = sample_smooth_params(rng, GAS)
        np.testing.assert_allclose(p.weights.sum(axis=1), 1.0, rtol=1e-14)
        assert np.all(p.weights >= 0)
        assert BG_RHO_P_RANGE[0] <= p.W0[0] <= BG_RHO_P_RANGE[1]
        W = smooth_primitives(p, np.linspace(0, 1, 2001))
        assert W[0].min() >= 0.5 * p.W0[0] and W[2].min() >= 0.5 * p.W0[2]
        assert np.abs(W[1] - p.W0[1]).max() <= p.amplitudes[1] + 1e-14


# --- Positividad, reproducibilidad y errores -------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_initial_conditions_are_physical(family: str) -> None:
    for seed in range(300):
        U = sample_initial_condition(seed, family, 256)
        W = conservative_to_primitive(U, GAS)
        assert U.shape == (3, 256) and np.all(np.isfinite(U))
        assert W[0].min() > 0 and W[2].min() > 0


@pytest.mark.parametrize("family", FAMILIES)
def test_reproducible_and_seed_dependent(family: str) -> None:
    a = sample_initial_condition(42, family, 256)
    np.testing.assert_array_equal(a, sample_initial_condition(42, family, 256))
    assert not np.allclose(a, sample_initial_condition(43, family, 256))


def test_unknown_family_raises() -> None:
    with pytest.raises(ValueError):
        sample_initial_condition(0, "gaussian", 256)  # type: ignore[arg-type]
