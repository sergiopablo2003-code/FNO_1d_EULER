"""Esquema de volúmenes finitos MUSCL-Hancock + HLLC para Euler 1D (Toro, caps. 10 y 14).

Parte 1 (sub-tarea 1.2a): piezas puntuales del esquema.

* ``physical_flux``: flujo exacto de Euler ``F(U)`` evaluado desde primitivas.
* ``minmod`` / ``limited_slopes``: reconstrucción lineal a trozos TVD en variables
  primitivas ``W = (rho, u, p)``.
* ``hllc_flux``: flujo numérico HLLC con velocidades de onda PVRS (Toro §10.5.2).
* ``cfl_time_step``: paso temporal por condición CFL.

Parte 2 (sub-tarea 1.2b): integrador temporal.

* ``muscl_hancock_step``: un paso MUSCL-Hancock (Toro §14.4) con evolución de medio
  paso en forma híbrida (caras reconstruidas en primitivas, evolucionadas en
  conservativas con diferencias de flujo físico).
* ``solve`` / ``solve_trajectory``: integración hasta ``T`` exacto, con contornos
  ``"periodic"`` o ``"transmissive"``.

Todas las funciones son puras y vectorizadas sobre arrays ``(3, M)`` (variable,
posición). Gas ideal politrópico; magnitudes adimensionales.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from src.state import (
    FloatArray,
    GasParams,
    Grid,
    SolverConfig,
    conservative_to_primitive,
    is_physical,
    primitive_to_conservative,
    sound_speed,
    validate_state_shape,
)

BoundaryCondition = Literal["periodic", "transmissive"]
MAX_STEPS: int = 1_000_000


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


# --- Parte 2: integrador MUSCL-Hancock -------------------------------------------

def _add_ghost_cells(W: FloatArray, bc: BoundaryCondition, n: int = 2) -> FloatArray:
    """Añade ``n`` celdas fantasma a cada lado: ``(3, N) -> (3, N + 2n)``.

    ``"periodic"``: copia cíclica de los bordes opuestos. ``"transmissive"``: repite
    la celda del borde (extrapolación de orden cero, gradiente nulo).
    """
    if bc == "periodic":
        if W.shape[1] < n:
            raise ValueError(f"periódico requiere al menos {n} celdas")
        return np.concatenate([W[:, -n:], W, W[:, :n]], axis=1)
    if bc == "transmissive":
        return np.concatenate([np.repeat(W[:, :1], n, 1), W, np.repeat(W[:, -1:], n, 1)], 1)
    raise ValueError(f"bc debe ser 'periodic' o 'transmissive', recibido {bc!r}")


def muscl_hancock_step(
    U: FloatArray, dt: float, dx: float, gas: GasParams, bc: BoundaryCondition
) -> FloatArray:
    """Un paso MUSCL-Hancock + HLLC: ``U^n (3, N) -> U^{n+1} (3, N)``.

    1. Reconstrucción lineal minmod en primitivas sobre las celdas ``-1 ... N``.
    2. Valores en caras ``W^{L,R}_i = W_i -/+ Delta_i / 2`` -> conservativas.
    3. Medio paso: ``Ū^{L,R}_i = U^{L,R}_i + (dt / 2dx) [F(U^L_i) - F(U^R_i)]``.
    4. HLLC en las ``N + 1`` caras con ``(Ū^R_i, Ū^L_{i+1})``.
    5. Actualización conservativa ``U - (dt/dx) (F_{i+1/2} - F_{i-1/2})``.

    La forma en diferencias de flujo hace que, en periódico, la suma de ``U`` sobre
    las celdas se conserve exactamente (salvo redondeo).
    """
    W = _add_ghost_cells(conservative_to_primitive(U, gas), bc)  # (3, N+4)
    delta = limited_slopes(W)                                    # celdas -1..N
    W_c = W[:, 1:-1]
    W_lo, W_hi = W_c - 0.5 * delta, W_c + 0.5 * delta            # caras izq./der.
    half = 0.5 * dt / dx * (physical_flux(W_lo, gas) - physical_flux(W_hi, gas))
    W_lo = conservative_to_primitive(primitive_to_conservative(W_lo, gas) + half, gas)
    W_hi = conservative_to_primitive(primitive_to_conservative(W_hi, gas) + half, gas)
    F = hllc_flux(W_hi[:, :-1], W_lo[:, 1:], gas)                # caras -1/2 .. N-1/2
    return U - dt / dx * (F[:, 1:] - F[:, :-1])


def _advance(
    U: FloatArray, t0: float, t1: float, grid: Grid, gas: GasParams, cfl: float,
    bc: BoundaryCondition,
) -> FloatArray:
    """Integra de ``t0`` a ``t1`` exactamente (el último paso se recorta).

    Raises:
        RuntimeError: estado no físico (``rho<=0``, ``p<=0`` o NaN) o más de
            ``MAX_STEPS`` pasos.
    """
    t = t0
    for _ in range(MAX_STEPS):
        if t >= t1:
            return U
        dt = cfl_time_step(conservative_to_primitive(U, gas), grid.dx, cfl, gas)
        last = dt >= t1 - t
        if last:
            dt = t1 - t
        U = muscl_hancock_step(U, dt, grid.dx, gas, bc)
        t = t1 if last else t + dt
        if not is_physical(U, gas):
            raise RuntimeError(f"estado no físico en t = {t:.6g}")
    raise RuntimeError(f"superado MAX_STEPS = {MAX_STEPS} antes de t = {t1}")


def _check_initial(U0: FloatArray, grid: Grid, gas: GasParams) -> None:
    """Valida forma ``(3, grid.nx)`` y estado físico de la condición inicial."""
    validate_state_shape(U0)
    if U0.shape != (3, grid.nx):
        raise ValueError(f"U0 debe tener forma (3, {grid.nx}), recibido {U0.shape}")
    if not is_physical(U0, gas):
        raise ValueError("U0 no es físico (rho>0, p>0, finito)")


def solve(
    U0: FloatArray, grid: Grid, gas: GasParams, cfg: SolverConfig,
    bc: BoundaryCondition = "periodic",
) -> FloatArray:
    """Integra Euler 1D desde ``U0`` hasta ``cfg.t_final`` con MUSCL-Hancock + HLLC.

    Args:
        U0: conservativas iniciales ``(3, Nx)`` (medias de celda).
        grid: malla uniforme (``dx``).
        gas: parámetros del gas ideal.
        cfg: ``cfl`` y ``t_final``.
        bc: ``"periodic"`` (por defecto) o ``"transmissive"``.

    Returns:
        ``U(T)`` conservativas ``(3, Nx)``.
    """
    _check_initial(U0, grid, gas)
    return _advance(np.asarray(U0, dtype=float), 0.0, cfg.t_final, grid, gas, cfg.cfl, bc)


def solve_trajectory(
    U0: FloatArray, grid: Grid, gas: GasParams, cfg: SolverConfig, n_steps: int,
    bc: BoundaryCondition = "periodic",
) -> FloatArray:
    """Instantáneas en ``t_k = k T / n_steps``, ``k = 0 ... n_steps``.

    Returns:
        Trayectoria ``(n_steps + 1, 3, Nx)``; el índice 0 es ``U0``. El último
        aproxima :func:`solve` dentro del error de truncamiento (no bit a bit: el
        paso se recorta en cada ``t_k``). Es el formato de ``U_traj`` para E5.
    """
    if not (isinstance(n_steps, (int, np.integer)) and n_steps >= 1):
        raise ValueError(f"n_steps debe ser un entero >= 1, recibido {n_steps}")
    _check_initial(U0, grid, gas)
    times = np.linspace(0.0, cfg.t_final, n_steps + 1)
    traj = np.empty((n_steps + 1, *U0.shape))
    traj[0] = U0
    for k in range(n_steps):
        traj[k + 1] = _advance(traj[k], times[k], times[k + 1], grid, gas, cfg.cfl, bc)
    return traj
