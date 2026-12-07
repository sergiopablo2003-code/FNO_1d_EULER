"""Tests físicos del esquema MUSCL-Hancock + HLLC (``src/solvers/muscl_hllc.py``).

Referencias independientes de la implementación: conservación periódica exacta de
``rho``, ``rho u`` y ``E``; positividad; propiedades del flujo HLLC (consistencia,
contacto estacionario exacto); TVD de minmod; simetrías (traslación, reflexión);
y validación cruzada frente al solver exacto de Riemann y a una onda de entropía
suave con solución analítica.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import src.solvers.muscl_hllc as fv
from src.solvers.exact_riemann import exact_riemann_solution
from src.state import (
    GasParams,
    Grid,
    SolverConfig,
    conservative_to_primitive,
    primitive_to_conservative,
)

GAS = GasParams(gamma=1.4)
FLIP_U = np.array([[1.0], [-1.0], [1.0]])


def _periodic_ic(kind: str, nx: int = 128) -> tuple[np.ndarray, Grid]:
    """Condiciones iniciales periódicas sintéticas, en conservativas ``(3, nx)``."""
    grid = Grid(nx)
    x = grid.x_centers
    s, c = np.sin(2 * np.pi * x), np.cos(2 * np.pi * x)
    if kind == "smooth_to_shock":
        W = np.stack([1 + 0.2 * s, 0.5 * s, np.ones(nx)])
    elif kind == "two_discontinuities":
        inside = np.abs(x - 0.5) < 0.25
        W = np.stack([np.where(inside, 1.0, 0.125), np.zeros(nx), np.where(inside, 1.0, 0.1)])
    elif kind == "low_pressure":  # flujo hipersónico (Mach ~ 30) con colisiones
        W = np.stack([1 + 0.5 * s, np.sign(c), np.full(nx, 1e-3)])
    else:
        raise ValueError(kind)
    return primitive_to_conservative(W, GAS), grid


def _sod(nx: int) -> tuple[np.ndarray, Grid]:
    grid = Grid(nx)
    W = np.where(grid.x_centers < 0.5, np.array([[1.0], [0.0], [1.0]]),
                 np.array([[0.125], [0.0], [0.1]]))
    return primitive_to_conservative(W, GAS), grid


def _relative_conservation_error(U: np.ndarray, U0: np.ndarray) -> np.ndarray:
    """``|sum(U - U0)| / escala`` por variable, con escalas siempre positivas:
    ``∫rho`` y ``∫E`` para masa y energía, y ``∫rho c`` (momento acústico) para
    ``rho u``, porque ``∫rho u`` e incluso ``∫|rho u|`` pueden ser nulos (fluido en
    reposo; ver Errores 4–5 de la bitácora)."""
    W0 = conservative_to_primitive(U0, GAS)
    c0 = np.sqrt(GAS.gamma * W0[..., 2, :] / W0[..., 0, :])
    scale = np.stack([U0[..., 0, :].sum(-1), (W0[..., 0, :] * c0).sum(-1),
                      U0[..., 2, :].sum(-1)], axis=-1)
    return np.abs((U - U0).sum(axis=-1)) / scale


# --- 1. Positividad y conservación periódica (exigencia de CLAUDE.md) ----------

@pytest.mark.parametrize("kind", ["smooth_to_shock", "two_discontinuities", "low_pressure"])
def test_periodic_conservation_and_positivity(kind: str) -> None:
    U0, grid = _periodic_ic(kind)
    U = fv.solve(U0, grid, GAS, SolverConfig(cfl=0.9, t_final=0.3))
    W = conservative_to_primitive(U, GAS)
    assert np.all(np.isfinite(U))
    assert np.all(W[0] > 0.0) and np.all(W[2] > 0.0)
    assert np.all(_relative_conservation_error(U, U0) < 1e-14)


# --- 2. Piezas: HLLC y minmod ---------------------------------------------------

def test_hllc_is_consistent_with_physical_flux() -> None:
    rng = np.random.default_rng(0)
    W = np.stack([rng.uniform(0.01, 10, 500), rng.uniform(-5, 5, 500), rng.uniform(0.01, 10, 500)])
    F = fv.physical_flux(W, GAS)
    np.testing.assert_allclose(fv.hllc_flux(W, W, GAS), F, rtol=1e-13, atol=1e-13)


def test_isolated_stationary_contact_is_preserved_exactly() -> None:
    """HLLC (a diferencia de HLL) resuelve exactamente un contacto con u = 0."""
    grid = Grid(64)
    rho = np.where(np.abs(grid.x_centers - 0.5) < 0.2, 3.0, 0.5)
    U0 = primitive_to_conservative(np.stack([rho, np.zeros(64), np.ones(64)]), GAS)
    U = fv.solve(U0, grid, GAS, SolverConfig(cfl=0.9, t_final=1.0))
    np.testing.assert_allclose(U, U0, rtol=1e-14, atol=1e-14)


def test_minmod_tvd_properties() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=1000), rng.normal(size=1000)
    m = fv.minmod(a, b)
    assert np.all(m[a * b <= 0] == 0.0)                        # extremo local -> pendiente 0
    np.testing.assert_array_equal(m, fv.minmod(b, a))          # simetría
    np.testing.assert_allclose(fv.minmod(-3 * a, -3 * b), -3 * m)  # homogénea e impar
    same = a * b > 0
    assert np.all(np.abs(m[same]) <= np.minimum(np.abs(a), np.abs(b))[same])
    assert np.all(np.sign(m[same]) == np.sign(a[same]))


def test_limited_slopes_exact_on_linear_data() -> None:
    i = np.arange(10.0)
    W = np.stack([2.0 + 0.3 * i, -1.0 - 0.7 * i, 5.0 + 0.0 * i])
    np.testing.assert_allclose(fv.limited_slopes(W), np.array([[0.3], [-0.7], [0.0]]) * np.ones(8))


# --- 3. Invariancias del esquema -------------------------------------------------

@pytest.mark.parametrize("bc", ["periodic", "transmissive"])
def test_constant_state_is_steady(bc: str) -> None:
    grid = Grid(50)
    U0 = primitive_to_conservative(np.array([[1.3], [0.7], [2.1]]) * np.ones(50), GAS)
    U = fv.solve(U0, grid, GAS, SolverConfig(cfl=0.9, t_final=0.5), bc=bc)
    np.testing.assert_allclose(U, U0, rtol=1e-14)


def test_periodic_translation_invariance_is_exact() -> None:
    U0, grid = _periodic_ic("smooth_to_shock")
    cfg = SolverConfig(cfl=0.9, t_final=0.3)
    shifted = fv.solve(np.roll(U0, 17, axis=1), grid, GAS, cfg)
    np.testing.assert_array_equal(shifted, np.roll(fv.solve(U0, grid, GAS, cfg), 17, axis=1))


@pytest.mark.parametrize("kind", ["smooth_to_shock", "two_discontinuities"])
def test_mirror_symmetry(kind: str) -> None:
    """(x, u) -> (-x, -u): reflejar el dato equivale a reflejar la solución."""
    U0, grid = _periodic_ic(kind)
    cfg = SolverConfig(cfl=0.9, t_final=0.3)
    mirrored = fv.solve(U0[:, ::-1] * FLIP_U, grid, GAS, cfg)[:, ::-1] * FLIP_U
    np.testing.assert_allclose(mirrored, fv.solve(U0, grid, GAS, cfg), rtol=0, atol=1e-13)


# --- 4. Validación cruzada -------------------------------------------------------

def test_sod_converges_to_exact_solution() -> None:
    errors = []
    for nx in (100, 200):
        U0, grid = _sod(nx)
        U = fv.solve(U0, grid, GAS, SolverConfig(cfl=0.9, t_final=0.2), bc="transmissive")
        W_ex = exact_riemann_solution((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), grid.x_centers,
                                      0.2, 0.5, GAS)
        errors.append(np.abs(conservative_to_primitive(U, GAS)[0] - W_ex[0]).mean())
    assert errors[1] < errors[0]
    assert errors[1] < 5e-3


def _entropy_wave_l1(nx: int, u0: float = 1.0, t: float = 1.0) -> float:
    """Error L1 en rho para ``rho = 1 + 0.2 sin(2 pi (x - u0 t))``, ``u, p`` constantes,
    comparando medias de celda exactas (integral analítica sobre cada celda)."""
    grid = Grid(nx)
    x, dx = grid.x_centers, grid.dx

    def cell_avg(shift: float) -> np.ndarray:
        k = 2 * np.pi
        return 1 + 0.2 * (np.cos(k * (x - dx / 2 - shift)) - np.cos(k * (x + dx / 2 - shift))) / (k * dx)

    W0 = np.stack([cell_avg(0.0), np.full(nx, u0), np.ones(nx)])
    U = fv.solve(primitive_to_conservative(W0, GAS), grid, GAS, SolverConfig(cfl=0.9, t_final=t))
    return float(np.abs(conservative_to_primitive(U, GAS)[0] - cell_avg(u0 * t)).mean())


def test_smooth_entropy_wave_is_second_order() -> None:
    order = math.log2(_entropy_wave_l1(64) / _entropy_wave_l1(128))
    assert order >= 1.7


def test_near_vacuum_double_rarefaction_stays_positive() -> None:
    """Toro test 2 (p* ~ 2e-3): HLLC + minmod debe mantener rho, p > 0."""
    grid = Grid(100)
    W = np.where(grid.x_centers < 0.5, np.array([[1.0], [-2.0], [0.4]]),
                 np.array([[1.0], [2.0], [0.4]]))
    U = fv.solve(primitive_to_conservative(W, GAS), grid, GAS,
                 SolverConfig(cfl=0.9, t_final=0.15), bc="transmissive")
    W_end = conservative_to_primitive(U, GAS)
    assert np.all(np.isfinite(U)) and np.all(W_end[0] > 0) and np.all(W_end[2] > 0)


# --- 5. Contrato de la API -------------------------------------------------------

def test_final_time_is_reached_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    dts: list[float] = []
    original = fv.muscl_hancock_step

    def spy(U, dt, dx, gas, bc):  # noqa: ANN001, ANN202
        dts.append(dt)
        return original(U, dt, dx, gas, bc)

    monkeypatch.setattr(fv, "muscl_hancock_step", spy)
    U0, grid = _periodic_ic("smooth_to_shock", nx=64)
    fv.solve(U0, grid, GAS, SolverConfig(cfl=0.9, t_final=0.123))
    assert math.fsum(dts) == pytest.approx(0.123, rel=1e-14)
    assert all(dt > 0 for dt in dts)
    assert dts[-1] <= max(dts[:-1])  # el último paso se recorta, nunca se alarga


def test_trajectory_shape_initial_frame_and_conservation() -> None:
    U0, grid = _periodic_ic("two_discontinuities", nx=64)
    traj = fv.solve_trajectory(U0, grid, GAS, SolverConfig(cfl=0.9, t_final=0.2), n_steps=4)
    assert traj.shape == (5, 3, 64)
    np.testing.assert_array_equal(traj[0], U0)
    assert np.all(_relative_conservation_error(traj, U0[None]) < 1e-14)


@pytest.mark.parametrize("case", ["bad_bc", "unphysical", "bad_shape", "bad_n_steps"])
def test_invalid_inputs_raise(case: str) -> None:
    U0, grid = _periodic_ic("smooth_to_shock", nx=32)
    cfg = SolverConfig(cfl=0.9, t_final=0.1)
    with pytest.raises(ValueError):
        if case == "bad_bc":
            fv.solve(U0, grid, GAS, cfg, bc="reflective")  # type: ignore[arg-type]
        elif case == "unphysical":
            U_bad = U0.copy()
            U_bad[2, 5] = 0.0  # E = 0 -> p < 0
            fv.solve(U_bad, grid, GAS, cfg)
        elif case == "bad_shape":
            fv.solve(U0[:, :-1], grid, GAS, cfg)
        else:
            fv.solve_trajectory(U0, grid, GAS, cfg, n_steps=0)


def test_loss_of_positivity_raises_runtime_error() -> None:
    """CFL = 5 viola la estabilidad: el esquema debe detectarlo y no devolver basura."""
    U0, grid = _periodic_ic("two_discontinuities")
    with pytest.raises(RuntimeError):
        fv._advance(U0, 0.0, 0.3, grid, GAS, 5.0, "periodic")
