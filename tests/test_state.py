"""Tests de los contratos de datos y conversiones conservativas <-> primitivas.

Los valores de referencia salen de la definición física del gas ideal
(E = p/(gamma-1) + rho u^2/2), no de la implementación.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.state import (
    ExperimentConfig,
    GasParams,
    Grid,
    SolverConfig,
    conservative_to_primitive,
    is_physical,
    primitive_to_conservative,
    sound_speed,
)

GAS = GasParams(gamma=1.4)
RTOL = 1e-14


def _random_primitive(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Estados primitivos aleatorios físicos, forma ``(*shape, 3, Nx)``."""
    *batch, nx = shape
    W = np.empty((*batch, 3, nx))
    W[..., 0, :] = rng.uniform(0.1, 10.0, (*batch, nx))
    W[..., 1, :] = rng.uniform(-5.0, 5.0, (*batch, nx))
    W[..., 2, :] = rng.uniform(0.1, 10.0, (*batch, nx))
    return W


def test_sod_left_state_analytic() -> None:
    W = np.array([[1.0], [0.0], [1.0]])
    U = primitive_to_conservative(W, GAS)
    np.testing.assert_allclose(U[:, 0], [1.0, 0.0, 2.5], rtol=RTOL)
    np.testing.assert_allclose(sound_speed(W, GAS), [np.sqrt(1.4)], rtol=RTOL)


def test_moving_state_analytic() -> None:
    # rho=2, u=3, p=0.4: E = 0.4/0.4 + 0.5*2*9 = 1 + 9 = 10
    U = primitive_to_conservative(np.array([[2.0], [3.0], [0.4]]), GAS)
    np.testing.assert_allclose(U[:, 0], [2.0, 6.0, 10.0], rtol=RTOL)


def test_fluid_at_rest_energy_is_internal() -> None:
    rng = np.random.default_rng(0)
    W = _random_primitive(rng, (64,))
    W[1] = 0.0
    U = primitive_to_conservative(W, GAS)
    np.testing.assert_allclose(U[2], W[2] / (GAS.gamma - 1.0), rtol=RTOL)
    np.testing.assert_array_equal(U[1], 0.0)


@pytest.mark.parametrize("shape", [(128,), (8, 64), (2, 3, 16)])
def test_round_trip_primitive_conservative(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(1)
    W = _random_primitive(rng, shape)
    U = primitive_to_conservative(W, GAS)
    assert U.shape == W.shape
    np.testing.assert_allclose(conservative_to_primitive(U, GAS), W, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(primitive_to_conservative(conservative_to_primitive(U, GAS), GAS), U, rtol=1e-13)


def test_galilean_invariance_of_internal_energy() -> None:
    rng = np.random.default_rng(2)
    W = _random_primitive(rng, (100,))
    W_boost = W.copy()
    W_boost[1] += 7.3
    U, U_boost = primitive_to_conservative(W, GAS), primitive_to_conservative(W_boost, GAS)
    e_int = U[2] - 0.5 * U[1] ** 2 / U[0]
    e_int_boost = U_boost[2] - 0.5 * U_boost[1] ** 2 / U_boost[0]
    np.testing.assert_allclose(e_int_boost, e_int, rtol=1e-12)
    np.testing.assert_allclose(conservative_to_primitive(U_boost, GAS)[2], W[2], rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-8, 1e8])
def test_extreme_density_scales(scale: float) -> None:
    W = np.array([[scale, scale], [0.5, -2.0], [scale, 3.0 * scale]])
    np.testing.assert_allclose(conservative_to_primitive(primitive_to_conservative(W, GAS), GAS), W, rtol=1e-12)


def test_is_physical_accepts_valid_states() -> None:
    U = primitive_to_conservative(_random_primitive(np.random.default_rng(3), (4, 32)), GAS)
    assert is_physical(U, GAS)


@pytest.mark.parametrize(
    "U",
    [
        np.array([[0.0], [0.0], [1.0]]),      # rho = 0
        np.array([[-1.0], [0.0], [1.0]]),     # rho < 0
        np.array([[1.0], [2.0], [1.0]]),      # E < rho u^2/2  ->  p < 0
        np.array([[1.0], [0.0], [0.0]]),      # p = 0
        np.array([[1.0], [np.nan], [1.0]]),   # NaN
        np.array([[1.0], [0.0], [np.inf]]),   # inf
    ],
)
def test_is_physical_rejects_unphysical_states(U: np.ndarray) -> None:
    assert not is_physical(U, GAS)


def test_wrong_shape_raises() -> None:
    with pytest.raises(ValueError):
        primitive_to_conservative(np.ones((4, 10)), GAS)
    with pytest.raises(ValueError):
        conservative_to_primitive(np.ones(10), GAS)


def test_grid_geometry() -> None:
    g = Grid(nx=4, length=2.0)
    assert g.dx == 0.5
    np.testing.assert_allclose(g.x_centers, [0.25, 0.75, 1.25, 1.75])
    # Cobertura exacta del dominio periódico: celdas [x_i - dx/2, x_i + dx/2] cubren [0, L).
    assert g.x_centers[0] - g.dx / 2 == 0.0
    assert np.isclose(g.x_centers[-1] + g.dx / 2, g.length)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: GasParams(gamma=1.0),
        lambda: GasParams(gamma=np.nan),
        lambda: Grid(nx=0),
        lambda: Grid(nx=10, length=-1.0),
        lambda: SolverConfig(cfl=0.0),
        lambda: SolverConfig(cfl=1.5),
        lambda: SolverConfig(t_final=0.0),
    ],
)
def test_contracts_reject_unphysical_parameters(factory) -> None:
    with pytest.raises(ValueError):
        factory()


def test_experiment_config_defaults_are_frozen() -> None:
    cfg = ExperimentConfig(name="sod", grid=Grid(nx=256))
    assert cfg.gas.gamma == 1.4
    with pytest.raises(AttributeError):
        cfg.seed = 1  # type: ignore[misc]
