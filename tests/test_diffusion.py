"""Tests físicos del generador analítico de difusión 1D periódica.

Se verifican contra la especificación matemática de la ecuación del calor
``u_t = nu u_xx`` en ``[0, 1)`` periódico, no contra la implementación:
soluciones analíticas de un modo, una integración numérica independiente,
conservación de la media, disipación, propiedad de semigrupo, alineación
entre resoluciones y casos límite.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.data.diffusion import (
    evaluate_on_grid,
    heat_propagator,
    make_diffusion_dataset,
    sample_fourier_coefficients,
)

NU, T, K_MAX, DECAY = 0.01, 0.1, 16, 1.5


@pytest.fixture
def coeffs() -> np.ndarray:
    return sample_fourier_coefficients(np.random.default_rng(123), 8, K_MAX, DECAY)


@pytest.mark.parametrize("m", [0, 1, 5, 16])
def test_single_mode_matches_analytic_solution(m: int) -> None:
    """u0 = cos(2 pi m x)  =>  u(T) = exp(-nu (2 pi m)^2 T) cos(2 pi m x)."""
    nx = 128
    x = np.arange(nx) / nx
    c = np.zeros((1, K_MAX + 1), dtype=complex)
    c[0, m] = 1.0 if m == 0 else 0.5  # 2*Re(0.5 e^{i k x}) = cos(k x)
    u0 = evaluate_on_grid(c, nx)[0, 0]
    uT = evaluate_on_grid(heat_propagator(c, NU, T), nx)[0, 0]
    np.testing.assert_allclose(u0, np.cos(2 * np.pi * m * x), atol=1e-14)
    expected = np.exp(-NU * (2 * np.pi * m) ** 2 * T) * np.cos(2 * np.pi * m * x)
    np.testing.assert_allclose(uT, expected, atol=1e-14)


def test_matches_independent_spectral_rk4_integration(coeffs: np.ndarray) -> None:
    """Validación cruzada: RK4 sobre u_t = nu u_xx con derivada vía FFT de la malla."""
    nx, n_steps = 128, 1000
    dt = T / n_steps
    u = evaluate_on_grid(coeffs, nx)[:, 0, :]
    wavenumber = 2 * np.pi * np.fft.rfftfreq(nx, d=1.0 / nx)

    def rhs(v: np.ndarray) -> np.ndarray:
        return np.fft.irfft(-NU * wavenumber**2 * np.fft.rfft(v, axis=-1), n=nx, axis=-1)

    for _ in range(n_steps):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    exact = evaluate_on_grid(heat_propagator(coeffs, NU, T), nx)[:, 0, :]
    np.testing.assert_allclose(u, exact, atol=1e-9)


def test_mean_is_conserved_to_machine_precision(coeffs: np.ndarray) -> None:
    """La integral periódica de u (masa) es invariante de la ecuación del calor."""
    u0 = evaluate_on_grid(coeffs, 256)
    for t in (0.01, T, 1.0, 10.0):
        ut = evaluate_on_grid(heat_propagator(coeffs, NU, t), 256)
        np.testing.assert_allclose(ut.mean(-1), u0.mean(-1), atol=1e-14)


def test_l2_norm_and_modal_energy_are_non_increasing(coeffs: np.ndarray) -> None:
    """d/dt ||u||^2 = -2 nu ||u_x||^2 <= 0, y cada |c_k(t)| es monótono."""
    times = np.linspace(0.0, 1.0, 21)
    norms = [np.linalg.norm(evaluate_on_grid(heat_propagator(coeffs, NU, t), 128), axis=-1)
             for t in times]
    modal = [np.abs(heat_propagator(coeffs, NU, t)) for t in times]
    assert np.all(np.diff(np.stack(norms), axis=0) <= 1e-14)
    assert np.all(np.diff(np.stack(modal), axis=0) <= 0.0)


def test_semigroup_property(coeffs: np.ndarray) -> None:
    """S(t2) S(t1) = S(t1 + t2)."""
    two_steps = heat_propagator(heat_propagator(coeffs, NU, 0.03), NU, 0.07)
    np.testing.assert_allclose(two_steps, heat_propagator(coeffs, NU, 0.1), atol=1e-15)


@pytest.mark.parametrize(("nu", "t"), [(0.0, T), (NU, 0.0)])
def test_identity_limits(coeffs: np.ndarray, nu: float, t: float) -> None:
    """Sin difusión o sin tiempo transcurrido la solución no cambia."""
    np.testing.assert_array_equal(heat_propagator(coeffs, nu, t), coeffs)


def test_long_time_limit_is_the_mean(coeffs: np.ndarray) -> None:
    """Para t -> infinito, u(x, t) -> c_0 (estado homogéneo)."""
    u_inf = evaluate_on_grid(heat_propagator(coeffs, NU, 100.0), 128)
    np.testing.assert_allclose(u_inf, np.broadcast_to(coeffs[:, :1, None].real, u_inf.shape),
                               atol=1e-14)


def test_same_seed_is_aligned_across_resolutions() -> None:
    """Misma semilla => mismas funciones: la malla fina submuestreada reproduce la gruesa."""
    coarse = make_diffusion_dataset(7, 20, 128)
    for nx in (256, 512):
        fine = make_diffusion_dataset(7, 20, nx)
        stride = nx // 128
        for key in ("U0", "UT"):
            np.testing.assert_allclose(fine[key][..., ::stride], coarse[key], atol=1e-13)
        np.testing.assert_allclose(fine["x"][::stride], coarse["x"], atol=0)


def test_initial_condition_is_real_and_band_limited() -> None:
    """El espectro discreto de u0 sólo tiene modos |k| <= k_max y coincide con c_k."""
    c = sample_fourier_coefficients(np.random.default_rng(0), 5, K_MAX, DECAY)
    assert np.all(c[:, 0].imag == 0.0)
    u = evaluate_on_grid(c, 128)[:, 0, :]
    spectrum = np.fft.rfft(u, axis=-1) / 128
    np.testing.assert_allclose(spectrum[:, : K_MAX + 1], c, atol=1e-14)
    np.testing.assert_allclose(spectrum[:, K_MAX + 1:], 0.0, atol=1e-14)


def test_aliasing_and_invalid_parameters_raise(coeffs: np.ndarray) -> None:
    with pytest.raises(ValueError):
        evaluate_on_grid(coeffs, 2 * K_MAX)
    with pytest.raises(ValueError):
        heat_propagator(coeffs, -1e-3, T)
    with pytest.raises(ValueError):
        heat_propagator(coeffs, NU, -1e-3)
    with pytest.raises(ValueError):
        sample_fourier_coefficients(np.random.default_rng(0), 0, K_MAX, DECAY)


def test_dataset_contract() -> None:
    """Claves, formas, dtype, finitud y metadatos del dataset."""
    d = make_diffusion_dataset(3, 10, 128, nu=NU, t=T, k_max=K_MAX, decay=DECAY)
    assert d["U0"].shape == d["UT"].shape == (10, 1, 128)
    assert d["U0"].dtype == np.float64 and d["x"].shape == (128,)
    assert np.all(np.isfinite(d["U0"])) and np.all(np.isfinite(d["UT"]))
    meta = json.loads(d["meta"])
    assert meta["nu"] == NU and meta["T"] == T and meta["k_max"] == K_MAX and meta["nx"] == 128
