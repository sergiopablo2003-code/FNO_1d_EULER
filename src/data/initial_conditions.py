"""Condiciones iniciales aleatorias periódicas para Euler 1D (dos familias).

Cada condición inicial se describe con **parámetros continuos** (posiciones
de los saltos, estados, amplitudes y fases), no con valores en la malla. A
partir de ellos se calculan las medias de celda de las conservativas en
cualquier ``Nx``. Así, la misma semilla define la misma función en 256, 512 y
1024 celdas (alineación para E4).

* **Familia A (``"riemann"``)**: problemas de Riemann múltiples. Hay de 2 a 4
  saltos en posiciones aleatorias de ``[0, 1)`` periódico (con al menos 2,
  porque el dominio es periódico), separados al menos ``MIN_GAP``. Cada tramo
  tiene un estado constante: ``rho`` log-uniforme en ``[0.1, 2]``, ``p``
  log-uniforme en ``[0.05, 2]`` y ``u`` uniforme en ``[-1, 1]``. El rango de
  ``p`` se amplió desde ``[0.1, 2]`` para que al menos un 5 % de los choques
  iniciales tenga ``M > 2.5`` (Fase 3.5); su máximo sigue en 2, así que Lax y
  Shu-Osher quedan fuera de distribución en presión. Las medias de celda son **exactas**: cada
  celda cortada por un salto se pondera por la fracción a cada lado.
* **Familia B (``"smooth"``)**: un estado de fondo más perturbaciones
  periódicas con modos ``k = 1..4``. Las amplitudes son grandes (``u`` hasta
  ``0.8 c0``) para que se formen choques antes de ``T``. La garantía se hace
  después, rechazando con un detector de choques en el pipeline (decisión B1).
  Las medias de celda se calculan por cuadratura de Gauss-Legendre de
  ``N_QUAD`` puntos sobre las conservativas.

Dominio adimensional ``[0, 1)``, gas ideal con ``gamma`` de :class:`GasParams`.
Salida: conservativas ``(3, Nx)`` con la convención de :mod:`src.state`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.state import FloatArray, GasParams, is_physical, primitive_to_conservative

Family = Literal["riemann", "smooth"]

# --- Rangos de la familia A (Riemann) -----------------------------------------
N_JUMPS_RANGE: tuple[int, int] = (2, 4)
MIN_GAP: float = 0.1              # separación mínima entre saltos (en distancia periódica)
RHO_RANGE: tuple[float, float] = (0.1, 2.0)   # log-uniforme
P_RANGE: tuple[float, float] = (0.05, 2.0)    # log-uniforme (ampliado en la Fase 3.5)
U_RANGE: tuple[float, float] = (-1.0, 1.0)    # uniforme

# --- Rangos de la familia B (suave) -------------------------------------------
K_MODES: int = 4
BG_RHO_P_RANGE: tuple[float, float] = (0.5, 2.0)  # fondo rho0, p0 log-uniforme
BG_U_RANGE: tuple[float, float] = (-0.5, 0.5)
REL_AMP_RANGE: tuple[float, float] = (0.1, 0.5)   # amplitud relativa máxima de rho, p
U_AMP_RANGE: tuple[float, float] = (0.2, 0.8)     # amplitud máxima de u en unidades de c0
N_QUAD: int = 4


@dataclass(frozen=True)
class RiemannParams:
    """Estado constante a trozos periódico.

    Attributes:
        positions: posiciones crecientes de los saltos ``(n,)`` en ``[0, 1)``.
        W_states: primitivas ``(n, 3)``. El tramo ``i`` ocupa
            ``[positions[i], positions[i+1])``; el último da la vuelta hasta
            ``positions[0] + 1``.
    """

    positions: FloatArray
    W_states: FloatArray


@dataclass(frozen=True)
class SmoothParams:
    """Fondo más perturbación ``W_v(x) = W0_v (1 + s_v(x))`` (``rho``, ``p``), ``u0 + s_u(x)``.

    ``s_v(x) = A_v * sum_k w_vk sin(2 pi k x + phi_vk)`` con ``sum_k |w_vk| = 1``,
    de modo que ``max|s_v| <= A_v``: así ``rho, p >= (1 - 0.5) W0 > 0`` por construcción.

    Attributes:
        W0: fondo ``(rho0, u0, p0)``.
        amplitudes: ``A_v`` ``(3,)``. Es relativa para ``rho`` y ``p``; para ``u``
            es absoluta (ya multiplicada por ``c0``).
        weights: pesos ``w_vk`` ``(3, K_MODES)``, con norma 1 en cada fila.
        phases: fases ``phi_vk`` ``(3, K_MODES)``.
    """

    W0: FloatArray
    amplitudes: FloatArray
    weights: FloatArray
    phases: FloatArray


def _log_uniform(rng: np.random.Generator, lo: float, hi: float, size: int | tuple) -> FloatArray:
    return np.exp(rng.uniform(np.log(lo), np.log(hi), size))


def sample_riemann_params(rng: np.random.Generator) -> RiemannParams:
    """Muestrea un problema de Riemann múltiple periódico (familia A)."""
    n = int(rng.integers(N_JUMPS_RANGE[0], N_JUMPS_RANGE[1] + 1))
    while True:  # rechazo hasta que todos los tramos midan >= MIN_GAP
        pos = np.sort(rng.uniform(0.0, 1.0, n))
        gaps = np.diff(np.append(pos, pos[0] + 1.0))
        if gaps.min() >= MIN_GAP:
            break
    W = np.column_stack([_log_uniform(rng, *RHO_RANGE, n), rng.uniform(*U_RANGE, n),
                         _log_uniform(rng, *P_RANGE, n)])
    return RiemannParams(positions=pos, W_states=W)


def sample_smooth_params(rng: np.random.Generator, gas: GasParams) -> SmoothParams:
    """Muestrea un fondo con perturbaciones suaves de modos ``k = 1..K_MODES`` (familia B)."""
    rho0, p0 = _log_uniform(rng, *BG_RHO_P_RANGE, 2)
    u0 = rng.uniform(*BG_U_RANGE)
    c0 = np.sqrt(gas.gamma * p0 / rho0)
    amps = np.array([rng.uniform(*REL_AMP_RANGE), rng.uniform(*U_AMP_RANGE) * c0,
                     rng.uniform(*REL_AMP_RANGE)])
    raw = rng.uniform(0.0, 1.0, (3, K_MODES))
    return SmoothParams(W0=np.array([rho0, u0, p0]), amplitudes=amps,
                        weights=raw / raw.sum(axis=1, keepdims=True),
                        phases=rng.uniform(0.0, 2 * np.pi, (3, K_MODES)))


def riemann_cell_averages(params: RiemannParams, nx: int, gas: GasParams) -> FloatArray:
    """Medias de celda exactas ``(3, nx)`` de las conservativas constantes a trozos.

    Se usa la primitiva ``F(x) = int_0^x U``, que es lineal a trozos con nodos en los
    saltos. La media de la celda ``j`` es ``nx (F(x_{j+1}) - F(x_j))``, con
    ``x_j = j / nx``.
    """
    U_states = primitive_to_conservative(params.W_states.T, gas)  # (3, n)
    pos = params.positions
    # Tramos en [0, 1): [0, pos0) es la continuación periódica del último estado.
    breaks = np.concatenate([[0.0], pos, [1.0]])
    seg_U = np.concatenate([U_states[:, -1:], U_states], axis=1)  # (3, n + 1)
    F_breaks = np.concatenate([np.zeros((3, 1)),
                               np.cumsum(seg_U * np.diff(breaks), axis=1)], axis=1)
    edges = np.arange(nx + 1) / nx
    F_edges = np.stack([np.interp(edges, breaks, F_breaks[v]) for v in range(3)])
    return nx * np.diff(F_edges, axis=1)


def smooth_primitives(params: SmoothParams, x: FloatArray) -> FloatArray:
    """Evalúa puntualmente las primitivas ``(3, len(x))`` de la familia B."""
    k = np.arange(1, K_MODES + 1)
    arg = 2 * np.pi * k[None, :, None] * x[None, None, :] + params.phases[:, :, None]
    s = params.amplitudes[:, None] * np.einsum("vk,vkx->vx", params.weights, np.sin(arg))
    rho0, u0, p0 = params.W0
    return np.stack([rho0 * (1 + s[0]), u0 + s[1], p0 * (1 + s[2])])


def smooth_cell_averages(params: SmoothParams, nx: int, gas: GasParams) -> FloatArray:
    """Medias de celda ``(3, nx)`` de las conservativas por Gauss-Legendre de ``N_QUAD`` puntos."""
    nodes, weights = np.polynomial.legendre.leggauss(N_QUAD)  # en [-1, 1], suma de pesos 2
    centers = (np.arange(nx) + 0.5) / nx
    x = (centers[:, None] + 0.5 * nodes[None, :] / nx).ravel()  # (nx * N_QUAD,)
    U = primitive_to_conservative(smooth_primitives(params, x % 1.0), gas)
    return 0.5 * (U.reshape(3, nx, N_QUAD) * weights).sum(axis=-1)


def sample_initial_condition(seed: int, family: Family, nx: int,
                             gas: GasParams | None = None) -> FloatArray:
    """Condición inicial conservativa ``(3, nx)`` definida sólo por ``(seed, family)``.

    Args:
        seed: semilla. Con la misma semilla se obtiene la misma función continua en cualquier ``nx``.
        family: ``"riemann"`` (A) o ``"smooth"`` (B).
        nx: número de celdas.
        gas: gas ideal (por defecto ``gamma = 1.4``).

    Returns:
        Medias de celda de ``U = (rho, rho u, E)``, con estado físico garantizado.
    """
    gas = gas or GasParams()
    rng = np.random.default_rng(seed)
    if family == "riemann":
        U0 = riemann_cell_averages(sample_riemann_params(rng), nx, gas)
    elif family == "smooth":
        U0 = smooth_cell_averages(sample_smooth_params(rng, gas), nx, gas)
    else:
        raise ValueError(f"familia desconocida: {family!r}")
    if not is_physical(U0, gas):  # no debería ocurrir por construcción
        raise RuntimeError(f"condición inicial no física (seed={seed}, family={family})")
    return U0
