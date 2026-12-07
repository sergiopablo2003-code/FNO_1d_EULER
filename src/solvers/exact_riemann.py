"""Solver exacto del problema de Riemann para Euler 1D con gas ideal (Toro, cap. 4).

Problema: dato inicial ``W(x, 0) = W_L`` si ``x < x0`` y ``W_R`` si ``x >= x0`` en
un dominio infinito (sin contornos). La solución es autosemejante en
``xi = (x - x0) / t`` y consta de onda izquierda (choque o rarefacción),
discontinuidad de contacto y onda derecha.

Supuestos:
* Gas ideal politrópico (``GasParams.gamma``); magnitudes adimensionales.
* Sin generación de vacío: si ``u_R - u_L >= 2 (c_L + c_R) / (gamma - 1)`` se lanza
  ``ValueError``.
* La solución devuelta es **puntual** (evaluada en ``x``), no promediada en celda.

Los estados ``W_L``, ``W_R`` son tuplas escalares primitivas ``(rho, u, p)``.
"""

from __future__ import annotations

import numpy as np

from src.state import FloatArray, GasParams

State = tuple[float, float, float]


def _check_state(W: State, name: str) -> None:
    """Lanza ``ValueError`` si ``W`` no es finito con ``rho > 0`` y ``p > 0``."""
    rho, u, p = W
    if not (np.isfinite([rho, u, p]).all() and rho > 0.0 and p > 0.0):
        raise ValueError(f"{name} no físico (rho>0, p>0, finito): {W}")


def _pressure_function(
    p: float, rho_K: float, p_K: float, c_K: float, gas: GasParams
) -> tuple[float, float]:
    """Función ``f_K(p)`` y su derivada ``f_K'(p)`` (Toro, ecs. 4.6–4.7, 4.37).

    Rama de choque si ``p > p_K`` (Rankine-Hugoniot); rama de rarefacción
    isentrópica si ``p <= p_K``.
    """
    g = gas.gamma
    if p > p_K:
        A = 2.0 / ((g + 1.0) * rho_K)
        B = (g - 1.0) / (g + 1.0) * p_K
        q = np.sqrt(A / (p + B))
        return (p - p_K) * q, q * (1.0 - 0.5 * (p - p_K) / (p + B))
    ratio = p / p_K
    f = 2.0 * c_K / (g - 1.0) * (ratio ** ((g - 1.0) / (2.0 * g)) - 1.0)
    df = ratio ** (-(g + 1.0) / (2.0 * g)) / (rho_K * c_K)
    return f, df


def _guess_pressure(W_L: State, W_R: State, gas: GasParams, p_min: float = 1e-6) -> float:
    """Estimación inicial PVRS (Toro, ec. 4.47), acotada inferiormente por ``p_min``."""
    rho_L, u_L, p_L = W_L
    rho_R, u_R, p_R = W_R
    c_L = np.sqrt(gas.gamma * p_L / rho_L)
    c_R = np.sqrt(gas.gamma * p_R / rho_R)
    p_pv = 0.5 * (p_L + p_R) - 0.125 * (u_R - u_L) * (rho_L + rho_R) * (c_L + c_R)
    return max(p_min, float(p_pv))


def star_state(
    W_L: State, W_R: State, gas: GasParams, tol: float = 1e-12, max_iter: int = 100
) -> tuple[float, float]:
    """Presión y velocidad en la región estrella ``(p*, u*)``.

    Resuelve ``f(p) = f_L(p) + f_R(p) + (u_R - u_L) = 0`` por Newton-Raphson
    con criterio ``2 |p_{k+1} - p_k| / (p_{k+1} + p_k) < tol`` (Toro, ec. 4.44)
    y ``u* = (u_L + u_R)/2 + (f_R(p*) - f_L(p*))/2``.

    Raises:
        ValueError: estados no físicos o generación de vacío.
        RuntimeError: Newton no converge en ``max_iter`` iteraciones.
    """
    _check_state(W_L, "W_L")
    _check_state(W_R, "W_R")
    g = gas.gamma
    rho_L, u_L, p_L = W_L
    rho_R, u_R, p_R = W_R
    c_L = float(np.sqrt(g * p_L / rho_L))
    c_R = float(np.sqrt(g * p_R / rho_R))
    if u_R - u_L >= 2.0 * (c_L + c_R) / (g - 1.0):
        raise ValueError("los estados generan vacío; caso no soportado")

    p = _guess_pressure(W_L, W_R, gas)
    for _ in range(max_iter):
        f_L, df_L = _pressure_function(p, rho_L, p_L, c_L, gas)
        f_R, df_R = _pressure_function(p, rho_R, p_R, c_R, gas)
        p_new = p - (f_L + f_R + u_R - u_L) / (df_L + df_R)
        if p_new <= 0.0:
            p_new = tol
        converged = 2.0 * abs(p_new - p) / (p_new + p) < tol
        p = p_new
        if converged:
            f_L, _ = _pressure_function(p, rho_L, p_L, c_L, gas)
            f_R, _ = _pressure_function(p, rho_R, p_R, c_R, gas)
            return p, 0.5 * (u_L + u_R) + 0.5 * (f_R - f_L)
    raise RuntimeError(f"Newton-Raphson no convergió en {max_iter} iteraciones")


def _side_solution(
    W_K: State, p_star: float, u_star: float, xi: FloatArray, gas: GasParams, sign: float
) -> FloatArray:
    """Solución en el lado K del contacto; ``sign=-1`` izquierda, ``+1`` derecha.

    Devuelve ``(3, Nx)`` válido solo donde ``xi`` está en ese lado del contacto.
    """
    g = gas.gamma
    rho_K, u_K, p_K = W_K
    c_K = np.sqrt(g * p_K / rho_K)
    ratio = p_star / p_K
    s = sign  # s*(xi - S) > 0  <=>  xi está más allá de la onda (estado inicial K)
    out = np.empty((3, xi.size))
    if p_star > p_K:  # choque
        S = u_K + s * c_K * np.sqrt((g + 1.0) / (2.0 * g) * ratio + (g - 1.0) / (2.0 * g))
        G = (g - 1.0) / (g + 1.0)
        rho_star = rho_K * (ratio + G) / (G * ratio + 1.0)
        outer = s * (xi - S) >= 0.0
        out[0] = np.where(outer, rho_K, rho_star)
        out[1] = np.where(outer, u_K, u_star)
        out[2] = np.where(outer, p_K, p_star)
        return out
    # rarefacción: cabeza S_H, cola S_T y abanico intermedio (Toro, ecs. 4.56, 4.63)
    S_H = u_K + s * c_K
    S_T = u_star + s * c_K * ratio ** ((g - 1.0) / (2.0 * g))
    rho_star = rho_K * ratio ** (1.0 / g)
    base = np.maximum(2.0 / (g + 1.0) - s * (g - 1.0) / ((g + 1.0) * c_K) * (u_K - xi), 0.0)
    rho_fan = rho_K * base ** (2.0 / (g - 1.0))
    u_fan = 2.0 / (g + 1.0) * (-s * c_K + 0.5 * (g - 1.0) * u_K + xi)
    p_fan = p_K * base ** (2.0 * g / (g - 1.0))
    outer = s * (xi - S_H) >= 0.0
    inner = s * (xi - S_T) <= 0.0
    for i, (vK, vstar, vfan) in enumerate(
        ((rho_K, rho_star, rho_fan), (u_K, u_star, u_fan), (p_K, p_star, p_fan))
    ):
        out[i] = np.select([outer, inner], [vK, vstar], default=vfan)
    return out


def sample(
    W_L: State, W_R: State, p_star: float, u_star: float, xi: FloatArray, gas: GasParams
) -> FloatArray:
    """Muestrea la solución autosemejante en ``xi = (x - x0)/t``, forma ``(Nx,)``.

    Returns:
        Primitivas ``W`` de forma ``(3, Nx)``. En ``xi == u*`` se toma el lado izquierdo.
    """
    xi = np.asarray(xi, dtype=float)
    left = _side_solution(W_L, p_star, u_star, xi, gas, sign=-1.0)
    right = _side_solution(W_R, p_star, u_star, xi, gas, sign=+1.0)
    return np.where(xi <= u_star, left, right)


def exact_riemann_solution(
    W_L: State, W_R: State, x: FloatArray, t: float, x0: float, gas: GasParams
) -> FloatArray:
    """Solución exacta del problema de Riemann en los puntos ``x`` y tiempo ``t``.

    Args:
        W_L, W_R: estados primitivos ``(rho, u, p)`` a izquierda/derecha de ``x0``.
        x: posiciones ``(Nx,)`` donde evaluar (p. ej. ``Grid.x_centers``).
        t: tiempo ``t >= 0``. Con ``t = 0`` devuelve el dato inicial
            (``W_L`` si ``x < x0``, ``W_R`` en otro caso).
        x0: posición inicial de la discontinuidad.
        gas: parámetros del gas ideal.

    Returns:
        Primitivas ``W`` de forma ``(3, Nx)``.
    """
    if not (np.isfinite(t) and t >= 0.0):
        raise ValueError(f"t debe ser finito y >= 0, recibido {t}")
    x = np.asarray(x, dtype=float)
    p_star, u_star = star_state(W_L, W_R, gas)
    if t == 0.0:
        return np.where(x < x0, np.array(W_L)[:, None], np.array(W_R)[:, None])
    return sample(W_L, W_R, p_star, u_star, (x - x0) / t, gas)
