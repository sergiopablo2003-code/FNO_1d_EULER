"""Tests de las métricas físicas de predicción (``src/evaluation/metrics.py``).

Datos sintéticos en memoria. Las referencias salen de la definición física y no
del código: errores conocidos introducidos a mano, la conservación exacta del
solver MUSCL-Hancock + HLLC en periódico, la invariancia de los totales ante
traslaciones periódicas y ante el refinado de una función constante a trozos,
y escalas calculadas a mano en un estado de Sod en reposo (``rho u ≡ 0``).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation import metrics
from src.solvers.muscl_hllc import solve
from src.state import GasParams, Grid, SolverConfig, primitive_to_conservative

GAS = GasParams()
G = GAS.gamma


def _U(rho: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
    return primitive_to_conservative(np.stack([rho, u, p]), GAS)


def _smooth_batch(n: int = 3, nx: int = 64) -> np.ndarray:
    """Estados físicos suaves y distintos ``(n, 3, nx)``."""
    x = (np.arange(nx) + 0.5) / nx
    return np.stack([_U(1.0 + 0.3 * np.sin(2 * np.pi * (k + 1) * x),
                        0.4 * np.cos(2 * np.pi * x + k),
                        1.0 + 0.2 * np.cos(2 * np.pi * (k + 1) * x)) for k in range(n)])


def _sod_at_rest(nx: int = 64) -> np.ndarray:
    """Sod periódico (dos saltos) con ``u ≡ 0``: el momento total inicial es 0."""
    x = (np.arange(nx) + 0.5) / nx
    left = (x >= 0.25) & (x < 0.75)
    return _U(np.where(left, 1.0, 0.125), np.zeros(nx), np.where(left, 1.0, 0.1))


# --- Error L2 relativo -------------------------------------------------------

def test_l2_zero_for_exact_prediction() -> None:
    U = _smooth_batch()
    np.testing.assert_array_equal(metrics.relative_l2_by_variable(U, U), 0.0)


@pytest.mark.parametrize("eps", [1e-3, 0.1, -0.25])
def test_l2_uniform_scaling_gives_eps_in_every_column(eps: float) -> None:
    """``pred = (1 + eps) true`` => ``||pred - true|| / ||true|| = |eps|`` en todas las columnas."""
    U = _smooth_batch()
    err = metrics.relative_l2_by_variable((1.0 + eps) * U, U)
    assert err.shape == (3, 4)
    np.testing.assert_allclose(err, abs(eps), rtol=1e-12)


def test_l2_error_in_one_channel_does_not_leak() -> None:
    """Un error sólo en ``E`` deja a cero ``rho`` y ``rho u``; el global lo diluye en los 3 canales."""
    U = _smooth_batch()
    pred = U.copy()
    pred[:, 2] *= 1.1
    err = metrics.relative_l2_by_variable(pred, U)
    np.testing.assert_array_equal(err[:, 1:3], 0.0)
    np.testing.assert_allclose(err[:, 3], 0.1, rtol=1e-12)
    expected_total = 0.1 * np.linalg.norm(U[:, 2], axis=1) / np.linalg.norm(U, axis=(1, 2))
    np.testing.assert_allclose(err[:, 0], expected_total, rtol=1e-12)
    assert np.all(err[:, 0] < err[:, 3])


def test_l2_is_invariant_to_units_and_periodic_shift() -> None:
    """Cambio de unidades común (``λ``) y traslación periódica conjunta no cambian el error relativo."""
    U = _smooth_batch()
    pred = U + 0.01 * np.sin(np.arange(U.shape[-1]))
    ref = metrics.relative_l2_by_variable(pred, U)
    np.testing.assert_allclose(metrics.relative_l2_by_variable(7.0 * pred, 7.0 * U), ref, rtol=1e-12)
    np.testing.assert_allclose(metrics.relative_l2_by_variable(np.roll(pred, 5, -1), np.roll(U, 5, -1)),
                               ref, rtol=1e-12)


def test_l2_finite_when_momentum_channel_is_zero() -> None:
    """Con ``rho u ≡ 0`` en la verdad, el error por canal no da ``NaN`` (es infinito o grande, no indefinido)."""
    U = _sod_at_rest()[None]
    pred = U.copy()
    pred[:, 1] += 1e-3
    err = metrics.relative_l2_by_variable(pred, U)
    assert not np.any(np.isnan(err))
    assert np.isfinite(err[0, 0])


def test_l2_rejects_mismatched_shapes() -> None:
    U = _smooth_batch(nx=64)
    with pytest.raises(ValueError):
        metrics.relative_l2_by_variable(U, _smooth_batch(nx=32))
    with pytest.raises(ValueError):
        metrics.relative_l2_by_variable(U[0], U[0])


# --- Error de conservación ----------------------------------------------------

def test_conservation_zero_for_periodic_solver() -> None:
    """MUSCL-Hancock + HLLC conserva en periódico a precisión de máquina, también con choques (Sod)."""
    U0 = np.stack([_sod_at_rest(64), _smooth_batch(1, 64)[0]])
    cfg = SolverConfig(cfl=0.9, t_final=0.1)
    UT = np.stack([solve(u, Grid(nx=64), GAS, cfg) for u in U0])
    err = metrics.conservation_error(UT, U0, GAS)
    assert err.shape == (2, 3)
    assert np.all(err < 1e-14)


def test_conservation_invariant_to_periodic_shift() -> None:
    """Trasladar periódicamente la predicción no cambia sus totales: ``ε_cons = 0``."""
    U0 = _smooth_batch()
    assert np.all(metrics.conservation_error(np.roll(U0, 17, axis=-1), U0, GAS) < 1e-15)


def test_conservation_constant_offset_matches_hand_scale() -> None:
    """Sumar ``δ`` a un canal da ``δ / S_q``, con ``S`` calculada a mano en Sod en reposo.

    ``S_rho = mean(rho0)``, ``S_E = mean(E0)`` y ``S_rho_u = mean(rho0 c0)``
    (porque ``u0 = 0``). La definición literal ``|∫rho u(0)|`` sería 0 aquí.
    """
    U0 = _sod_at_rest()[None]
    rho0, E0 = U0[0, 0], U0[0, 2]
    p0 = (G - 1.0) * E0
    s_hand = np.array([rho0.mean(), (rho0 * np.sqrt(G * p0 / rho0)).mean(), E0.mean()])
    assert U0[0, 1].mean() == 0.0
    delta = np.array([1e-3, 2e-3, 3e-3])
    pred = U0 + delta[None, :, None]
    err = metrics.conservation_error(pred, U0, GAS)
    assert np.all(np.isfinite(err))
    np.testing.assert_allclose(err[0], delta / s_hand, rtol=1e-12)


def test_conservation_independent_of_resolution() -> None:
    """Refinar una función constante a trozos (cada celda en 4) no cambia los totales ni la escala."""
    U0 = _sod_at_rest(32)[None]
    pred = U0 * np.array([1.01, 1.0, 0.98])[None, :, None] + np.array([0.0, 5e-3, 0.0])[None, :, None]
    coarse = metrics.conservation_error(pred, U0, GAS)
    fine = metrics.conservation_error(np.repeat(pred, 4, axis=-1), np.repeat(U0, 4, axis=-1), GAS)
    np.testing.assert_allclose(fine, coarse, rtol=1e-12)


# --- Positividad ------------------------------------------------------------

def test_positivity_accepts_physical_states() -> None:
    U = _smooth_batch()
    rep = metrics.positivity_report(U, GAS)
    assert rep["physical"].all()
    np.testing.assert_allclose(rep["rho_min"], U[:, 0].min(-1))
    assert np.all(rep["p_min"] > 0.0)


def test_positivity_detects_each_failure_mode() -> None:
    """Muestra 0: ``rho < 0``; 1: ``p < 0`` con ``rho > 0``; 2: ``NaN``; 3: ``E = inf``; 4: correcta.

    El caso 3 da ``p = +inf > 0`` con ``rho > 0``: sólo lo rechaza la comprobación de finitud.
    """
    U = _smooth_batch(5)
    U[0, 0, 10] = -1e-3
    U[1, 2, 20] = 0.5 * U[1, 1, 20] ** 2 / U[1, 0, 20] - 1e-3   # E < energía cinética => p < 0
    U[2, 1, 30] = np.nan
    U[3, 2, 40] = np.inf
    rep = metrics.positivity_report(U, GAS)
    np.testing.assert_array_equal(rep["physical"], [False, False, False, False, True])
    assert rep["rho_min"][0] < 0.0
    assert rep["rho_min"][1] > 0.0 and rep["p_min"][1] < 0.0


# --- Resumen ------------------------------------------------------------------

def test_summarize_groups_and_statistics() -> None:
    family = np.array(["riemann", "smooth", "riemann", "smooth", "smooth"])
    err = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    phys = np.array([True, False, True, True, True])
    out = metrics.summarize({"l2": err, "physical": phys}, family)
    assert set(out) == {"all", "riemann", "smooth"}
    assert out["riemann"]["n"] + out["smooth"]["n"] == out["all"]["n"] == 5
    assert out["riemann"]["l2"] == {"mean": 2.0, "median": 2.0, "p95": pytest.approx(2.9), "max": 3.0}
    assert out["smooth"]["l2"]["mean"] == pytest.approx(4.0)
    assert out["all"]["physical"] == pytest.approx(0.8)
    assert out["smooth"]["physical"] == pytest.approx(2 / 3)
    assert out["riemann"]["physical"] == 1.0


def test_summarize_rejects_misaligned_metric() -> None:
    with pytest.raises(ValueError):
        metrics.summarize({"l2": np.zeros(3)}, np.array(["riemann", "smooth"]))


# --- Oscilaciones de Gibbs y nitidez (E3) ---------------------------------------------

def _compressive_step(nx: int) -> np.ndarray:
    """Franja ``(0.25, 0.75)`` con ``u = 0.5`` frente a ``u = -0.5`` fuera.

    En ``x = 0.75`` el flujo se comprime (choque); en ``x = 0.25`` se expande.
    Saltos: ``rho`` 1 -> 0.5 y ``p`` 2 -> 1 (``Δrho = 0.5``, ``Δp = 1``).
    """
    x = (np.arange(nx) + 0.5) / nx
    inside = (x > 0.25) & (x < 0.75)
    return _U(np.where(inside, 1.0, 0.5), np.where(inside, 0.5, -0.5), np.where(inside, 2.0, 1.0))


def _fourier_truncated(U: np.ndarray, k_c: int) -> np.ndarray:
    """Trunca ``rho`` y ``p`` en ``|k| <= k_c`` (serie de Fourier parcial) y vuelve a conservativas."""
    from src.state import conservative_to_primitive
    W = conservative_to_primitive(U, GAS)
    f = np.fft.rfft(W[..., [0, 2], :], axis=-1)
    f[..., k_c + 1:] = 0.0
    W[..., [0, 2], :] = np.fft.irfft(f, n=U.shape[-1], axis=-1)
    return primitive_to_conservative(W, GAS)


def test_shock_centers_find_only_compressive_jumps() -> None:
    """Un choque (en ``x = 0.75``); la expansión de ``x = 0.25`` no cuenta; sin saltos no hay choques."""
    centers = metrics.shock_centers(_compressive_step(256), GAS)
    assert centers.size == 1
    assert abs((centers[0] + 0.5) / 256 - 0.75) <= 1.0 / 256
    assert metrics.shock_centers(_U(np.ones(64), np.zeros(64), np.ones(64)), GAS).size == 0


def test_tv_ratio_identity_and_invariances() -> None:
    """``TV(true)/TV(true) = 1``; invariante ante escalado común y traslación periódica conjunta."""
    true = _smooth_batch()
    pred = true * (1.0 + 0.02 * np.cos(np.arange(true.shape[-1])))
    np.testing.assert_allclose(metrics.total_variation_ratio(true, true, GAS), 1.0, rtol=1e-14)
    ref = metrics.total_variation_ratio(pred, true, GAS)
    np.testing.assert_allclose(metrics.total_variation_ratio(3.0 * pred, 3.0 * true, GAS), ref, rtol=1e-12)
    np.testing.assert_allclose(metrics.total_variation_ratio(np.roll(pred, 9, -1), np.roll(true, 9, -1), GAS),
                               ref, rtol=1e-12)


def test_tv_ratio_spike_matches_hand_value() -> None:
    """Un pico de altura ``ε`` en una meseta añade ``2ε`` a ``TV = 2Δ``: cociente ``1 + ε/Δ``."""
    true = _compressive_step(128)[None]
    pred = true.copy()
    pred[0, 0, 64] += 0.05                       # rho en la meseta interior (u = 0.5, p sin cambio)
    pred[0, 1, 64] += 0.05 * 0.5                 # rho u: mantiene u
    pred[0, 2, 64] += 0.5 * 0.05 * 0.5 ** 2      # E: mantiene p
    tv = metrics.total_variation_ratio(pred, true, GAS)
    np.testing.assert_allclose(tv[0], [1.0 + 0.05 / 0.5, 1.0], rtol=1e-12)


def test_tv_ratio_below_one_for_smoothing() -> None:
    """Una media móvil periódica es TVD: la predicción suavizada tiene ``TV <= TV(true)``."""
    true = _compressive_step(128)[None]
    smooth = (np.roll(true, 1, -1) + true + np.roll(true, -1, -1)) / 3.0
    assert np.all(metrics.total_variation_ratio(smooth, true, GAS) <= 1.0 + 1e-12)


@pytest.mark.parametrize("k_c", [8, 16, 32])
def test_overshoot_recovers_gibbs_constant(k_c: int) -> None:
    """Serie de Fourier truncada de un escalón: sobreoscilación ``~0.0895`` del salto para todo ``k_c``.

    Es la constante de Wilbraham-Gibbs, ``Si(π)/π - 1/2 ≈ 0.0895``. Con
    ``k_c = 8`` el primer lóbulo está a ``1/16`` del salto: la ventana de
    ``±8`` celdas lo perdía (daba 0); la ventana física de ``0.078`` lo ve.
    """
    true = _compressive_step(1024)[None]
    over = metrics.shock_overshoot(_fourier_truncated(true, k_c), true, GAS)
    np.testing.assert_allclose(over[0], 0.0895, atol=6e-3)


def test_overshoot_independent_of_resolution() -> None:
    """La misma función truncada (``k_c = 8``) da la misma sobreoscilación en 256 y 1024 celdas."""
    vals = [metrics.shock_overshoot(_fourier_truncated(_compressive_step(nx)[None], 8),
                                    _compressive_step(nx)[None], GAS)[0] for nx in (256, 1024)]
    np.testing.assert_allclose(vals[0], vals[1], atol=5e-3)
    assert np.all(vals[0] > 0.08)


def test_overshoot_hand_bump_inside_and_outside_window() -> None:
    """Un sobrepico ``h`` en ``p`` a ``0.05`` del choque da ``h/Δp``; a ``0.15`` no cuenta."""
    nx = 200
    true = _compressive_step(nx)[None]
    for dist, expected in ((0.05, 0.3), (0.15, 0.0)):
        pred = true.copy()
        j = int(0.75 * nx - dist * nx)           # meseta interior, a la izquierda del choque
        pred[0, 2, j] += 0.3 / (GAS.gamma - 1.0)  # p + 0.3 con rho y u iguales
        over = metrics.shock_overshoot(pred, true, GAS)
        assert over[0, 0] == 0.0
        assert over[0, 1] == pytest.approx(expected, abs=1e-12)


def test_overshoot_zero_for_monotone_smoothing_and_nan_without_shocks() -> None:
    """Suavizar sin salirse del rango da 0; una verdad sin choques da ``NaN``."""
    true = _compressive_step(128)[None]
    smooth = (np.roll(true, 1, -1) + true + np.roll(true, -1, -1)) / 3.0
    np.testing.assert_array_equal(metrics.shock_overshoot(smooth, true, GAS), 0.0)
    calm = _smooth_batch(1)
    calm[0] = _U(np.ones(64), np.zeros(64), np.ones(64))
    assert np.all(np.isnan(metrics.shock_overshoot(calm, calm, GAS)))


@pytest.mark.parametrize("half_width", [0.001, 0.6])
def test_overshoot_rejects_degenerate_window(half_width: float) -> None:
    true = _compressive_step(64)[None]
    with pytest.raises(ValueError):
        metrics.shock_overshoot(true, true, GAS, half_width=half_width)


def test_summarize_ignores_nan_and_reports_valid_count() -> None:
    """Las muestras sin choques (``NaN``) no contaminan la media y se cuentan en ``n_valid``."""
    out = metrics.summarize({"o": np.array([0.1, np.nan, 0.3])}, np.array(["riemann"] * 3))
    assert out["all"]["o"]["mean"] == pytest.approx(0.2)
    assert out["all"]["o"]["n_valid"] == 2
    full = metrics.summarize({"o": np.array([0.1, 0.3])}, np.array(["riemann"] * 2))
    assert "n_valid" not in full["all"]["o"]


def test_overshoot_per_sample_is_the_worst_shock() -> None:
    """Dos choques (``x = 0.4`` y ``0.9``) con sobrepicos de ``p`` de 0.3 y 0.1: la muestra vale 0.3, no la media."""
    nx = 200
    x = (np.arange(nx) + 0.5) / nx
    fast = ((x > 0.1) & (x < 0.4)) | ((x > 0.6) & (x < 0.9))
    true = _U(np.where(fast, 1.0, 0.5), np.where(fast, 0.5, -0.5), np.where(fast, 2.0, 1.0))[None]
    assert metrics.shock_centers(true[0], GAS).size == 2
    pred = true.copy()
    for x_shock, h in ((0.4, 0.3), (0.9, 0.1)):
        pred[0, 2, int((x_shock - 0.05) * nx)] += h / (GAS.gamma - 1.0)
    assert metrics.shock_overshoot(pred, true, GAS)[0, 1] == pytest.approx(0.3, abs=1e-12)
