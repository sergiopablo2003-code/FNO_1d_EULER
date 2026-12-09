"""Tests de las funciones de auditoría (``src/data/audit.py``) con datos sintéticos en memoria.

Las referencias son independientes de la implementación: la relación de
Rankine-Hugoniot invertida a mano, el choque de Sod de Toro (``p* = 0.30313``),
configuraciones de Riemann cuyo número de choques se deduce de la física, y
defectos introducidos a mano en conjuntos pequeños.
"""

from __future__ import annotations

import numpy as np
import pytest

import src.data.audit as audit
from src.data.initial_conditions import RiemannParams
from src.state import GasParams, primitive_to_conservative

GAS = GasParams()
G = GAS.gamma


def _U(rho: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
    return primitive_to_conservative(np.stack([rho, u, p]), GAS)


def _uniform_split(n: int = 4, nx: int = 32) -> dict:
    U = np.broadcast_to(_U(np.ones(nx), 0.2 * np.ones(nx), np.ones(nx)), (n, 3, nx)).copy()
    return {"U0": U.copy(), "UT": U.copy(), "family": np.array(["riemann", "smooth"] * (n // 2))}


# --- Rankine-Hugoniot -------------------------------------------------------

def test_mach_from_pressure_ratio_inverts_rankine_hugoniot() -> None:
    M = np.linspace(1.0, 5.0, 41)
    ratio = 1.0 + 2.0 * G / (G + 1.0) * (M**2 - 1.0)      # Toro, ec. 3.48 despejada
    np.testing.assert_allclose(audit.mach_from_pressure_ratio(ratio, GAS), M, rtol=1e-14)
    assert audit.mach_from_pressure_ratio(1.0, GAS) == pytest.approx(1.0)


def test_sod_shock_mach_from_toro_star_pressure() -> None:
    """Sod: p* = 0.30313 (Toro, tabla 4.3) frente a p_R = 0.1 da M = 1.6556."""
    assert audit.mach_from_pressure_ratio(0.30313 / 0.1, GAS) == pytest.approx(1.6556, rel=1e-4)


# --- Integridad -------------------------------------------------------------

def test_integrity_report_on_clean_data() -> None:
    rep = audit.integrity_report(_uniform_split(), GAS)
    assert rep["n_nonfinite"] == 0
    assert rep["frac_nonpositive_rho"] == 0.0 and rep["frac_nonpositive_p"] == 0.0
    assert rep["max_conservation_drift"] == 0.0


def test_integrity_report_counts_injected_defects() -> None:
    d = _uniform_split(n=4, nx=32)
    d["UT"][1, 2, 7] = np.nan                       # un NaN en la energía -> p = NaN
    d["U0"][2, 0, 3] = -0.5                         # una densidad negativa
    d["U0"][3, 2, 9] = 0.0                          # energía nula con u != 0 -> p < 0
    d["U_traj"] = np.stack([d["U0"], d["UT"]], axis=1)   # cada defecto aparece otra vez aquí
    rep = audit.integrity_report(d, GAS)
    n_cells = 4 * 32 * (2 + 2)
    assert rep["n_nonfinite"] == 2
    assert rep["frac_nonpositive_rho"] == pytest.approx(2 / n_cells)   # sólo la rho negativa, x2
    # p no positiva: el NaN (NaN > 0 es False) y la energía nula, cada uno x2
    assert rep["frac_nonpositive_p"] >= 4 / n_cells


def test_conservation_drift_is_measured_and_safe_with_zero_momentum() -> None:
    nx = 32
    U = _U(np.ones(nx), np.zeros(nx), np.ones(nx))[None]     # rho u = 0 en todo el dominio
    UT = U.copy()
    UT[0, 0, 5] += 0.32                                       # ∫rho cambia en 0.32/32 = 0.01
    rep = audit.integrity_report({"U0": U, "UT": UT, "family": np.array(["riemann"])}, GAS)
    assert np.isfinite(rep["max_conservation_drift"])
    assert rep["max_conservation_drift"] == pytest.approx(0.01, rel=1e-12)


def test_momentum_drift_with_zero_initial_momentum_uses_physical_scale() -> None:
    """Con rho u = 0 en t = 0 (como Sod), una deriva de momento no nula debe dar un valor finito.

    Estado rho = p = 1 y u = 0, con c = sqrt(gamma). Si ∫rho u cambia en
    delta = 1e-6 / 32, la escala de momento es ∫rho (|u| + c) = sqrt(gamma), así que
    la deriva es delta / sqrt(gamma). Con la normalización anterior (∫|rho u| = 0)
    salía ~1e+291 (Error 16).
    """
    nx = 32
    U = _U(np.ones(nx), np.zeros(nx), np.ones(nx))[None]
    UT = U.copy()
    UT[0, 1, 4] += 1e-6
    rep = audit.integrity_report({"U0": U, "UT": UT, "family": np.array(["riemann"])}, GAS)
    assert rep["max_conservation_drift"] == pytest.approx(1e-6 / nx / np.sqrt(G), rel=1e-10)


def test_conservation_scale_is_positive_and_bounds_momentum() -> None:
    rng = np.random.default_rng(3)
    nx = 64
    U0 = _U(rng.uniform(0.1, 2, nx), rng.uniform(-1, 1, nx), rng.uniform(0.05, 2, nx))
    S = audit.conservation_scale(U0, GAS)
    assert S.shape == (3,) and np.all(S > 0)
    assert S[1] >= np.abs(U0[1]).mean()                       # >= ∫|rho u|
    np.testing.assert_allclose(S[[0, 2]], np.abs(U0[[0, 2]]).mean(-1), rtol=1e-15)


# --- Mach de los choques iniciales (familia A) -------------------------------

def _patch_params(monkeypatch: pytest.MonkeyPatch, positions: list, states: list) -> None:
    params = RiemannParams(np.array(positions), np.array(states, dtype=float))
    monkeypatch.setattr(audit, "sample_riemann_params", lambda rng: params)


def test_initial_mach_of_periodic_sod(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dos saltos de Sod especulares: cada uno da un choque (M = 1.6556) y una rarefacción."""
    _patch_params(monkeypatch, [0.25, 0.75], [(1.0, 0.0, 1.0), (0.125, 0.0, 0.1)])
    machs = audit.initial_jump_mach(0, GAS)
    np.testing.assert_allclose(machs, [1.6556, 1.6556], rtol=1e-4)


def test_initial_mach_counts_two_shocks_for_colliding_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    """Flujos que chocan (u = +1 | -1) dan dos choques; el salto periódico que diverge, ninguno."""
    _patch_params(monkeypatch, [0.25, 0.75], [(1.0, 1.0, 1.0), (1.0, -1.0, 1.0)])
    machs = audit.initial_jump_mach(0, GAS)
    assert machs.shape == (2,)
    assert np.all(machs > 1.0)
    assert machs[0] == pytest.approx(machs[1], rel=1e-12)     # simetría


def test_initial_mach_respects_jump_orientation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tres tramos con rho = p = 1 y u = (0, 1, 0.5), en el orden en que se recorren de izquierda a derecha.

    Saltos (izquierda -> derecha): u 0.5 -> 0 (colisión), 0 -> 1 (divergencia),
    1 -> 0.5 (colisión). Las dos colisiones, con el mismo Delta u = 0.5 entre
    estados iguales, dan cuatro choques de igual intensidad. Leer los saltos al
    revés daría una sola colisión (Delta u = 1), es decir, dos choques.
    """
    _patch_params(monkeypatch, [0.1, 0.4, 0.7],
                  [(1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (1.0, 0.5, 1.0)])
    machs = audit.initial_jump_mach(0, GAS)
    assert machs.shape == (4,)
    np.testing.assert_allclose(machs, machs[0], rtol=1e-10)
    assert machs[0] > 1.0


# --- Mach de los choques en T (estimación numérica) --------------------------

def _two_steps(nx: int, sign: float) -> np.ndarray:
    """p = 3 en [0, 0.5) y 1 en [0.5, 1), con u = sign * 0.3 sin(4 pi x) (sign = -1: compresión)."""
    x = (np.arange(nx) + 0.5) / nx
    return _U(np.ones(nx), sign * 0.3 * np.sin(4 * np.pi * x), np.where(x < 0.5, 3.0, 1.0))


def test_final_mach_of_sharp_compressive_steps() -> None:
    """Dos escalones compresivos de razón 3: exactamente dos choques con M(3)."""
    machs = audit.final_shock_mach(_two_steps(128, -1.0), GAS)
    expected = float(audit.mach_from_pressure_ratio(3.0, GAS))
    np.testing.assert_allclose(machs, [expected, expected], rtol=1e-12)


def test_final_mach_ignores_uniform_state_and_expansions() -> None:
    nx = 64
    assert audit.final_shock_mach(_U(np.ones(nx), np.zeros(nx), np.ones(nx)), GAS).size == 0
    assert audit.final_shock_mach(_two_steps(128, +1.0), GAS).size == 0


# --- Consistencia entre conjuntos ------------------------------------------

def _consistent_sets() -> tuple[dict, dict[int, dict]]:
    rng = np.random.default_rng(0)
    fine = rng.uniform(1.0, 2.0, (4, 3, 64))
    coarse = fine.reshape(4, 3, 32, 2).mean(-1)
    fam = np.array(["riemann", "smooth"] * 2)
    train = {"seeds": np.array([0, 1, 2, 3]), "family": fam}
    tests = {32: {"seeds": np.array([10, 11, 12, 13]), "family": fam, "U0": coarse},
             64: {"seeds": np.array([10, 11, 12, 13]), "family": fam, "U0": fine}}
    return train, tests


def test_split_consistency_on_consistent_sets() -> None:
    rep = audit.split_consistency(*_consistent_sets())
    assert rep["seeds_disjoint"] and rep["test_seeds_equal"]
    assert rep["max_alignment_error"] < 1e-14
    assert rep["frac_riemann_train"] == 0.5 and rep["frac_riemann_test_64"] == 0.5


def test_split_consistency_detects_injected_inconsistencies() -> None:
    train, tests = _consistent_sets()
    train["seeds"] = np.array([0, 1, 2, 12])                   # semilla compartida con el test
    tests[64]["seeds"] = np.array([10, 11, 12, 99])            # resoluciones desalineadas
    tests[64]["U0"] = tests[64]["U0"].copy()
    tests[64]["U0"][0, 0, 0] += 0.2                            # media del bloque 0 cambia en 0.1
    train["family"] = np.array(["riemann"] * 3 + ["smooth"])   # desbalance
    rep = audit.split_consistency(train, tests)
    assert not rep["seeds_disjoint"] and not rep["test_seeds_equal"]
    assert rep["max_alignment_error"] == pytest.approx(0.1, rel=1e-12)
    assert rep["frac_riemann_train"] == 0.75
