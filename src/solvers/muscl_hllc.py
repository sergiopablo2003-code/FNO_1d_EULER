"""Esquema de volúmenes finitos MUSCL-Hancock + HLLC para Euler 1D (Toro, caps. 10 y 14).

Parte 1 (sub-tarea 1.2a): piezas puntuales del esquema.

* ``physical_flux``: flujo exacto de Euler ``F(U)`` evaluado desde primitivas.
* ``minmod`` / ``limited_slopes``: reconstrucción lineal a trozos TVD en variables
  primitivas ``W = (rho, u, p)``.
* ``hllc_flux``: flujo numérico HLLC con velocidades de onda PVRS (Toro §10.5.2).
* ``cfl_time_step``: paso temporal por condición CFL.

Todas las funciones son puras y vectorizadas sobre arrays ``(3, M)`` (variable,
posición). Gas ideal politrópico; magnitudes adimensionales.
"""

from __future__ import annotations

import numpy as np

from src.state import FloatArray, GasParams, primitive_to_conservative, sound_speed


def physical_flux(W: FloatArray, gas: GasParams) -> FloatArray:
    """Flujo físico de Euler ``F = (rho u, rho u^2 + p, u (E + p))``.

    Args:
        W: primitivas ``(3, M)``.
        gas: parámetros del gas ideal.

    Returns:
        Flujo ``(3, M)``.
    """
    rho, u, p = W[0], W[1], W[2]
    E = p / (gas.gamma - 1.0) + 0.5 * rho * u * u
    return np.stack([rho * u, rho * u * u + p, u * (E + p)])


def minmod(a: FloatArray, b: FloatArray) -> FloatArray:
    """Limitador minmod: ``0`` si ``a b <= 0``; si no, el argumento de menor módulo."""
    return np.where(a * b > 0.0, np.where(np.abs(a) < np.abs(b), a, b), 0.0)


def limited_slopes(W: FloatArray) -> FloatArray:
    """Pendientes limitadas por celda ``Delta_i = minmod(W_i - W_{i-1}, W_{i+1} - W_i)``.

    Args:
        W: primitivas ``(3, M)`` que incluyen una celda fantasma a cada lado.

    Returns:
        Pendientes ``(3, M - 2)`` de las celdas interiores (incrementos por celda,
        no divididos por ``dx``). Con minmod los valores reconstruidos en las caras,
        ``W_i -/+ Delta_i / 2``, quedan entre los vecinos: se preserva positividad.
    """
    return minmod(W[:, 1:-1] - W[:, :-2], W[:, 2:] - W[:, 1:-1])


def _pvrs_wave_speeds(
    W_L: FloatArray, W_R: FloatArray, gas: GasParams
) -> tuple[FloatArray, FloatArray]:
    """Velocidades de onda extremas ``(S_L, S_R)`` basadas en presión (Toro §10.5.2).

    ``p* = max(0, p_pvrs)`` y ``S_K = u_K -/+ c_K q_K`` con ``q_K = 1`` si
    ``p* <= p_K`` (rarefacción) y ``q_K = sqrt(1 + (g+1)/(2g) (p*/p_K - 1))`` (choque).
    """
    g = gas.gamma
    rho_L, u_L, p_L = W_L
    rho_R, u_R, p_R = W_R
    c_L, c_R = sound_speed(W_L, gas), sound_speed(W_R, gas)
    p_pvrs = 0.5 * (p_L + p_R) - 0.125 * (u_R - u_L) * (rho_L + rho_R) * (c_L + c_R)
    p_star = np.maximum(0.0, p_pvrs)

    def q(p_K: FloatArray) -> FloatArray:
        shock = p_star > p_K
        ratio = np.where(shock, p_star / p_K, 1.0)
        return np.where(shock, np.sqrt(1.0 + (g + 1.0) / (2.0 * g) * (ratio - 1.0)), 1.0)

    return u_L - c_L * q(p_L), u_R + c_R * q(p_R)


def hllc_flux(W_L: FloatArray, W_R: FloatArray, gas: GasParams) -> FloatArray:
    """Flujo numérico HLLC en cada cara (Toro, ecs. 10.37–10.39).

    Args:
        W_L, W_R: primitivas ``(3, Nf)`` a izquierda y derecha de cada cara.
        gas: parámetros del gas ideal.

    Returns:
        Flujo numérico ``(3, Nf)``. Es consistente: ``hllc_flux(W, W) = F(W)``.
    """
    S_L, S_R = _pvrs_wave_speeds(W_L, W_R, gas)
    rho_L, u_L, p_L = W_L
    rho_R, u_R, p_R = W_R
    a_L = rho_L * (S_L - u_L)
    a_R = rho_R * (S_R - u_R)
    S_star = (p_R - p_L + u_L * a_L - u_R * a_R) / (a_L - a_R)

    U_L = primitive_to_conservative(W_L, gas)
    U_R = primitive_to_conservative(W_R, gas)
    F_L = physical_flux(W_L, gas)
    F_R = physical_flux(W_R, gas)

    def star_flux(
        U_K: FloatArray, F_K: FloatArray, rho_K: FloatArray, u_K: FloatArray,
        p_K: FloatArray, S_K: FloatArray, a_K: FloatArray,
    ) -> FloatArray:
        """``F*_K = F_K + S_K (U*_K - U_K)`` con ``U*_K`` de Toro, ec. 10.39."""
        with np.errstate(divide="ignore", invalid="ignore"):  # ramas no elegidas
            factor = a_K / (S_K - S_star)
            U_star = factor * np.stack([
                np.ones_like(S_star),
                S_star,
                U_K[2] / rho_K + (S_star - u_K) * (S_star + p_K / a_K),
            ])
        return F_K + S_K * (U_star - U_K)

    F_star_L = star_flux(U_L, F_L, rho_L, u_L, p_L, S_L, a_L)
    F_star_R = star_flux(U_R, F_R, rho_R, u_R, p_R, S_R, a_R)
    conds = [S_L >= 0.0, S_star >= 0.0, S_R > 0.0]
    return np.select(conds, [F_L, F_star_L, F_star_R], default=F_R)


def cfl_time_step(W: FloatArray, dx: float, cfl: float, gas: GasParams) -> float:
    """Paso temporal ``dt = cfl * dx / max_i(|u_i| + c_i)``.

    Raises:
        ValueError: si ``dt`` no es finito y positivo (estado no físico o con NaN).
    """
    with np.errstate(invalid="ignore"):
        s_max = float(np.max(np.abs(W[1]) + sound_speed(W, gas)))
    dt = cfl * dx / s_max if s_max > 0.0 else np.inf
    if not (np.isfinite(dt) and dt > 0.0):
        raise ValueError(f"paso temporal no válido (s_max={s_max}); estado no físico")
    return dt
