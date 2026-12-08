"""Generador analítico de datos para la difusión 1D periódica (problema de juguete).

Problema físico
---------------
Ecuación del calor adimensional en el dominio periódico ``[0, 1)``::

    du/dt = nu * d2u/dx2,    u(x + 1, t) = u(x, t).

Representación espectral
------------------------
Las condiciones iniciales son series de Fourier reales de banda limitada::

    u(x, 0) = c_0 + 2 * Re( sum_{k=1}^{k_max} c_k * exp(2*pi*i*k*x) ),

con ``c_0`` real. Cada modo evoluciona de forma independiente y exacta::

    c_k(t) = c_k(0) * exp(-nu * (2*pi*k)**2 * t).

Como la solución se guarda como coeficientes, puede evaluarse sin error de
interpolación ni de discretización en cualquier malla con ``nx > 2*k_max``
(sin aliasing). Por eso las mismas funciones sirven de verdad terreno exacta
en ``Nx = 128, 256, 512`` para medir la superresolución del FNO.

Convención de arrays
--------------------
Los campos tienen forma ``(N, 1, nx)``: lote, canal (único: ``u``) y nodo.
Es la misma convención ``(..., C, Nx)`` que en :mod:`src.state`, con
``C = 1``. Los nodos son ``x_j = j / nx`` para ``j = 0, ..., nx-1``. Es la
misma malla que usa el embedding posicional ``grid`` de ``neuraloperator``.
"""

from __future__ import annotations

import json

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]
ComplexArray = NDArray[np.complexfloating]


def sample_fourier_coefficients(
    rng: np.random.Generator, n_samples: int, k_max: int, decay: float
) -> ComplexArray:
    """Muestrea coeficientes de Fourier aleatorios de condiciones iniciales reales.

    Para ``k >= 1``: ``c_k = (a_k + i b_k) / sqrt(2) * (1 + k)**(-decay)``, con
    ``a_k, b_k ~ N(0, 1)`` independientes. ``c_0 ~ N(0, 1)`` es real (es la
    media espacial de ``u``, conservada por la difusión).

    Args:
        rng: generador de NumPy (fija la reproducibilidad).
        n_samples: número de condiciones iniciales ``N >= 1``.
        k_max: número de onda máximo ``>= 1`` (banda limitada).
        decay: exponente ``>= 0`` del decaimiento espectral de las amplitudes.

    Returns:
        Array complejo ``(N, k_max + 1)``; la columna ``k`` es ``c_k``.
    """
    if n_samples < 1 or k_max < 1 or decay < 0.0:
        raise ValueError("se requiere n_samples >= 1, k_max >= 1 y decay >= 0")
    k = np.arange(k_max + 1)
    amplitude = (1.0 + k) ** (-decay)
    re = rng.standard_normal((n_samples, k_max + 1))
    im = rng.standard_normal((n_samples, k_max + 1))
    coeffs = (re + 1j * im) / np.sqrt(2.0) * amplitude
    coeffs[:, 0] = re[:, 0]  # modo medio real, varianza 1
    return coeffs


def evaluate_on_grid(coeffs: ComplexArray, nx: int) -> FloatArray:
    """Evalúa exactamente la serie de Fourier real en los nodos ``x_j = j / nx``.

    Args:
        coeffs: coeficientes ``(N, k_max + 1)`` con ``c_0`` real.
        nx: número de nodos; debe cumplir ``nx > 2 * k_max`` para evitar aliasing.

    Returns:
        Campo real ``(N, 1, nx)`` en ``float64``.
    """
    k_max = coeffs.shape[-1] - 1
    if nx <= 2 * k_max:
        raise ValueError(f"nx={nx} produce aliasing: se requiere nx > 2*k_max={2 * k_max}")
    x = np.arange(nx) / nx
    phases = np.exp(2j * np.pi * np.outer(np.arange(1, k_max + 1), x))  # (k_max, nx)
    u = coeffs[:, :1].real + 2.0 * (coeffs[:, 1:] @ phases).real
    return u[:, None, :]


def heat_propagator(coeffs: ComplexArray, nu: float, t: float) -> ComplexArray:
    """Aplica la solución exacta de la ecuación del calor a los coeficientes.

    Args:
        coeffs: coeficientes iniciales ``(N, k_max + 1)``.
        nu: difusividad adimensional ``nu >= 0``.
        t: tiempo final adimensional ``t >= 0``.

    Returns:
        Coeficientes ``c_k(t) = c_k(0) * exp(-nu (2 pi k)^2 t)``, misma forma.
    """
    if nu < 0.0 or t < 0.0:
        raise ValueError("se requiere nu >= 0 y t >= 0")
    k = np.arange(coeffs.shape[-1])
    return coeffs * np.exp(-nu * (2.0 * np.pi * k) ** 2 * t)


def make_diffusion_dataset(
    seed: int,
    n_samples: int,
    nx: int,
    nu: float = 0.01,
    t: float = 0.1,
    k_max: int = 16,
    decay: float = 1.5,
) -> dict[str, FloatArray | str]:
    """Construye un dataset ``u(x, 0) -> u(x, T)`` con verdad terreno exacta.

    Misma ``seed`` y distinto ``nx`` dan exactamente las mismas funciones
    muestreadas en mallas distintas (alineación por semilla para superresolución).

    Args:
        seed: semilla del generador.
        n_samples: número de pares.
        nx: número de nodos de la malla.
        nu: difusividad adimensional.
        t: tiempo final ``T``.
        k_max: número de onda máximo de las condiciones iniciales.
        decay: exponente del decaimiento espectral.

    Returns:
        Diccionario con ``U0`` y ``UT`` ``(N, 1, nx)``, ``x`` ``(nx,)`` y ``meta``
        (cadena JSON con los parámetros), como en los ``.npz`` del proyecto.
    """
    rng = np.random.default_rng(seed)
    coeffs0 = sample_fourier_coefficients(rng, n_samples, k_max, decay)
    meta = {"equation": "heat_1d_periodic", "seed": seed, "nu": nu, "T": t,
            "k_max": k_max, "decay": decay, "nx": nx, "grid": "x_j = j/nx"}
    return {
        "U0": evaluate_on_grid(coeffs0, nx),
        "UT": evaluate_on_grid(heat_propagator(coeffs0, nu, t), nx),
        "x": np.arange(nx) / nx,
        "meta": json.dumps(meta),
    }
