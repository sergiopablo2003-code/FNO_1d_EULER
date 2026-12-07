"""Tests físicos del solver exacto de Riemann (``src/solvers/exact_riemann.py``).

Las referencias son independientes de la implementación: tabla 4.3 de Toro,
condiciones de Rankine-Hugoniot, invariantes de Riemann/entropía en rarefacciones
y simetrías de las ecuaciones de Euler (autosemejanza, reflexión, Galileo).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.solvers.exact_riemann import exact_riemann_solution, star_state
from src.state import GasParams

GAS = GasParams(gamma=1.4)
G = GAS.gamma

# Toro (2009), tabla 4.3: (W_L, W_R, p*, u*, tol_p, tol_u). Tolerancia = media
# unidad de la última cifra tabulada. El test 5 usa como datos salidas redondeadas
# de los tests 3–4, por eso se le aplica una tolerancia relativa 1e-5.
TORO = {
    1: ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.30313, 0.92745, 5e-6, 5e-6),
    2: ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.00189, 0.0, 5e-6, 1e-12),
    3: ((1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 460.894, 19.5975, 5e-4, 5e-5),
    4: ((1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 46.0950, -6.19633, 5e-5, 5e-6),
    5: ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.0950), 1691.64, 8.68975,
        1691.64e-5, 8.68975e-5),
}
SOD = TORO[1][:2]


def _cons(W: np.ndarray) -> np.ndarray:
    """Primitivas -> conservativas para un estado puntual (3,)."""
    rho, u, p = W
    return np.array([rho, rho * u, p / (G - 1.0) + 0.5 * rho * u * u])


def _flux(W: np.ndarray) -> np.ndarray:
    """Flujo físico de Euler para un estado puntual (3,)."""
    rho, u, p = W
    E = p / (G - 1.0) + 0.5 * rho * u * u
    return np.array([rho * u, rho * u * u + p, u * (E + p)])


def _at(W_L, W_R, xi: float) -> np.ndarray:
    """Solución en un único valor de ``xi = (x - x0)/t`` (x0 = 0, t = 1)."""
    return exact_riemann_solution(W_L, W_R, np.array([xi]), 1.0, 0.0, GAS)[:, 0]


# --- 1. Valores tabulados -----------------------------------------------------

@pytest.mark.parametrize("case", sorted(TORO))
def test_star_state_matches_toro_table(case: int) -> None:
    W_L, W_R, p_ref, u_ref, tol_p, tol_u = TORO[case]
    p, u = star_state(W_L, W_R, GAS)
    assert abs(p - p_ref) <= tol_p
    assert abs(u - u_ref) <= tol_u


# --- 2. Relaciones de onda: Rankine-Hugoniot y rarefacción isentrópica ----------

@pytest.mark.parametrize("case", sorted(TORO))
def test_each_wave_satisfies_its_jump_or_isentropic_relations(case: int) -> None:
    """Cada onda no lineal conecta W_K con el estado estrella según su física.

    Choque: la velocidad S que impone la masa debe satisfacer también los saltos
    de momento y energía. Rarefacción: entropía ``p/rho^gamma`` e invariante de
    Riemann ``u -/+ 2c/(gamma-1)`` iguales a ambos lados.
    """
    W_L, W_R = TORO[case][:2]
    p_star, u_star = star_state(W_L, W_R, GAS)
    eps = 1e-9 * max(1.0, abs(u_star))
    for W_K, sign, xi_star in ((W_L, -1.0, u_star - eps), (W_R, +1.0, u_star + eps)):
        W_K = np.array(W_K)
        W_s = _at(TORO[case][0], TORO[case][1], xi_star)
        assert W_s[2] == pytest.approx(p_star, rel=1e-12)
        assert W_s[1] == pytest.approx(u_star, rel=1e-12, abs=1e-12)
        if p_star > W_K[2]:  # choque
            dU = _cons(W_s) - _cons(W_K)
            S = (_flux(W_s) - _flux(W_K))[0] / dU[0]  # velocidad impuesta por la masa
            np.testing.assert_allclose(S * dU, _flux(W_s) - _flux(W_K),
                                       rtol=1e-9, atol=1e-9 * np.abs(_flux(W_K)).max())
            # el choque está localizado exactamente en S: W_K delante, W_s detrás
            d = 1e-7 * (1.0 + abs(S))
            np.testing.assert_allclose(_at(*TORO[case][:2], S + sign * d), W_K, rtol=1e-12)
            np.testing.assert_allclose(_at(*TORO[case][:2], S - sign * d), W_s, rtol=1e-12)
        else:  # rarefacción
            c = lambda W: np.sqrt(G * W[2] / W[0])  # noqa: E731
            assert W_s[2] / W_s[0] ** G == pytest.approx(W_K[2] / W_K[0] ** G, rel=1e-10)
            J = lambda W: W[1] - sign * 2.0 * c(W) / (G - 1.0)  # noqa: E731
            assert J(W_s) == pytest.approx(J(W_K), rel=1e-10, abs=1e-10)


def test_sod_rarefaction_fan_is_isentropic_and_self_similar() -> None:
    """Dentro del abanico izquierdo de Sod: entropía e invariante J+ constantes y
    la característica C- pasa por el origen (``u - c = xi``)."""
    xi = np.linspace(-1.1, -0.1, 201)  # cabeza ~ -1.183, cola ~ -0.070
    W = exact_riemann_solution(*SOD, xi, 1.0, 0.0, GAS)
    c = np.sqrt(G * W[2] / W[0])
    np.testing.assert_allclose(W[2] / W[0] ** G, 1.0, rtol=1e-12)
    np.testing.assert_allclose(W[1] + 2.0 * c / (G - 1.0), 2.0 * np.sqrt(G) / (G - 1.0),
                               rtol=1e-12)
    np.testing.assert_allclose(W[1] - c, xi, atol=1e-12)


def test_contact_carries_pressure_and_velocity_but_jumps_density() -> None:
    p_star, u_star = star_state(*SOD, GAS)
    left, right = _at(*SOD, u_star - 1e-9), _at(*SOD, u_star + 1e-9)
    assert left[1] == pytest.approx(right[1], rel=1e-14)
    assert left[2] == pytest.approx(right[2], rel=1e-14)
    assert abs(left[0] - right[0]) > 0.1


# --- 3. Casos límite -----------------------------------------------------------

def test_equal_states_give_constant_solution() -> None:
    W = (1.3, 0.4, 2.0)
    assert star_state(W, W, GAS) == pytest.approx((2.0, 0.4), rel=1e-14)
    sol = exact_riemann_solution(W, W, np.linspace(-3, 3, 101), 0.7, 0.2, GAS)
    np.testing.assert_allclose(sol, np.array(W)[:, None] * np.ones((1, 101)), rtol=1e-14)


def test_symmetric_rarefactions_have_zero_star_velocity_and_low_positive_pressure() -> None:
    p, u = star_state(*TORO[2][:2], GAS)
    assert u == 0.0
    assert 0.0 < p < 0.4


@pytest.mark.parametrize("W_L, W_R", [
    ((1.0, -4.0, 0.4), (1.0, 4.0, 0.4)),            # u_R - u_L > 2(c_L+c_R)/(g-1)
    ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0)),             # rho = 0
    ((1.0, 0.0, -1.0), (1.0, 0.0, 1.0)),            # p < 0
    ((1.0, np.nan, 1.0), (1.0, 0.0, 1.0)),          # NaN
])
def test_invalid_or_vacuum_states_raise(W_L, W_R) -> None:
    with pytest.raises(ValueError):
        star_state(W_L, W_R, GAS)


def test_negative_time_raises_and_zero_time_returns_initial_data() -> None:
    x = np.array([-0.3, -1e-12, 0.0, 0.4])
    with pytest.raises(ValueError):
        exact_riemann_solution(*SOD, x, -0.1, 0.0, GAS)
    W0 = exact_riemann_solution(*SOD, x, 0.0, 0.0, GAS)
    np.testing.assert_array_equal(W0[:, :2], np.array(SOD[0])[:, None] * np.ones((1, 2)))
    np.testing.assert_array_equal(W0[:, 2:], np.array(SOD[1])[:, None] * np.ones((1, 2)))


# --- 4. Invariancias -----------------------------------------------------------

RNG_X = np.random.default_rng(0).uniform(-1.0, 1.0, 400)  # evita posiciones de onda exactas


@pytest.mark.parametrize("case", sorted(TORO))
def test_self_similarity(case: int) -> None:
    W_L, W_R = TORO[case][:2]
    x0, t, lam = 0.3, 0.01, 3.7
    a = exact_riemann_solution(W_L, W_R, x0 + RNG_X, t, x0, GAS)
    b = exact_riemann_solution(W_L, W_R, x0 + lam * RNG_X, lam * t, x0, GAS)
    np.testing.assert_allclose(a, b, rtol=1e-12)


@pytest.mark.parametrize("case", sorted(TORO))
def test_reflection_symmetry(case: int) -> None:
    """(x, u) -> (-x, -u) con L <-> R da la solución espejada."""
    (rL, uL, pL), (rR, uR, pR) = TORO[case][:2]
    x0, t = 0.2, 0.01
    a = exact_riemann_solution((rL, uL, pL), (rR, uR, pR), x0 + RNG_X, t, x0, GAS)
    b = exact_riemann_solution((rR, -uR, pR), (rL, -uL, pL), -x0 - RNG_X, t, -x0, GAS)
    np.testing.assert_allclose(b * np.array([[1.0], [-1.0], [1.0]]), a, rtol=1e-10,
                               atol=1e-10 * np.abs(a).max())


@pytest.mark.parametrize("case", sorted(TORO))
def test_galilean_invariance(case: int) -> None:
    (rL, uL, pL), (rR, uR, pR) = TORO[case][:2]
    u0, x0, t = 2.5, 0.0, 0.01
    p, u = star_state((rL, uL, pL), (rR, uR, pR), GAS)
    p2, u2 = star_state((rL, uL + u0, pL), (rR, uR + u0, pR), GAS)
    assert p2 == pytest.approx(p, rel=1e-10)
    assert u2 == pytest.approx(u + u0, rel=1e-10, abs=1e-10)
    a = exact_riemann_solution((rL, uL, pL), (rR, uR, pR), RNG_X, t, x0, GAS)
    b = exact_riemann_solution((rL, uL + u0, pL), (rR, uR + u0, pR), RNG_X + u0 * t, t, x0, GAS)
    np.testing.assert_allclose(b - np.array([[0.0], [u0], [0.0]]), a, rtol=1e-9,
                               atol=1e-9 * np.abs(a).max())


# --- 5. Positividad ------------------------------------------------------------

@pytest.mark.parametrize("case", sorted(TORO))
def test_positivity_and_finiteness(case: int) -> None:
    W = exact_riemann_solution(*TORO[case][:2], np.linspace(-60, 60, 20001), 1.0, 0.0, GAS)
    assert np.all(np.isfinite(W))
    assert np.all(W[0] > 0.0) and np.all(W[2] > 0.0)
