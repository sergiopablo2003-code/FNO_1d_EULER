"""Casos fuera de distribución (OOD) para E6: configuraciones periódicas de Sod, Lax y Shu-Osher.

Los problemas clásicos están definidos con contornos abiertos y con su propio
tiempo final. El FNO aprende ``U(0) -> U(T)`` en ``[0, 1)`` periódico con
``T = 0.2`` fijo, así que se incrustan en ese dominio (decisión de la Fase 3):

* **Sod y Lax**: el estado "izquierdo" clásico ocupa ``[0.25, 0.75)`` y el
  "derecho" el resto. Hay dos problemas de Riemann especulares, en 0.25 y en
  0.75. En un dominio periódico de longitud 1 es inevitable que las ondas de
  ambos interaccionen antes de ``T = 0.2`` (en Sod, los choques se encuentran
  en ``x = 0`` hacia ``t ~ 0.14``). La verdad terreno es la del solver
  periódico, no la solución de Riemann aislada.
* **Shu-Osher**: el dominio ``[-5, 5]`` se reescala a ``[0, 1)`` con
  ``x_orig = 10 x - 5``. Como ``u`` no cambia y ``x`` se divide por 10, ``t`` se
  divide por 10: ``T = 0.2`` equivale a ``t = 2`` en sus unidades, frente al
  1.8 canónico. La periodicidad añade un segundo salto en ``x = 0 = 1``.

Las medias de celda son **exactas** en los tres casos. Sod y Lax reutilizan
:func:`riemann_cell_averages`. Shu-Osher usa la primitiva analítica de cada
conservativa, que tiene forma cerrada a ambos lados del salto en ``x = 0.1``.
"""

from __future__ import annotations

import json
import time

import numpy as np

from src.data.initial_conditions import RiemannParams, riemann_cell_averages
from src.solvers.muscl_hllc import solve
from src.state import FloatArray, GasParams, Grid, SolverConfig, is_physical

OOD_NAMES: tuple[str, ...] = ("sod", "lax", "shu_osher")

# Sod y Lax: (W_dentro de [0.25, 0.75), W_fuera), con primitivas (rho, u, p).
RIEMANN_OOD: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "sod": ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1)),
    "lax": ((0.445, 0.698, 3.528), (0.5, 0.0, 0.571)),
}
SLAB: tuple[float, float] = (0.25, 0.75)

# Shu-Osher reescalado: estado postchoque en [0, X_SHOCK) y onda de entropía en el resto.
SHU_OSHER_POST: tuple[float, float, float] = (3.857143, 2.629369, 10.33333)
X_SHOCK: float = 0.1                 # x_orig = -4
SHU_AMP, SHU_K_ORIG = 0.2, 5.0       # rho = 1 + 0.2 sin(5 x_orig)

DESCRIPTIONS: dict[str, str] = {
    "sod": "Sod periódico: estado (1,0,1) en [0.25,0.75), (0.125,0,0.1) fuera; "
           "dos problemas de Riemann especulares con interacción antes de T",
    "lax": "Lax periódico: estado (0.445,0.698,3.528) en [0.25,0.75), (0.5,0,0.571) fuera; "
           "interacción de ondas antes de T",
    "shu_osher": "Shu-Osher reescalado de [-5,5] a [0,1): T=0.2 equivale a t=2 "
                 "(canónico 1.8); segundo salto en x=0 por la periodicidad",
}


def _shu_osher_cell_averages(nx: int, gas: GasParams) -> FloatArray:
    """Medias de celda exactas ``(3, nx)`` de Shu-Osher mediante la primitiva analítica.

    En ``x >= X_SHOCK``: ``rho = 1 + A sin(w x + phase)`` con ``w = 10 k_orig = 50`` y
    ``phase = -5 k_orig = -25`` (es ``sin(5 x_orig)``), ``u = 0`` y ``p = 1``, así que
    ``rho u = 0`` y ``E = 1/(gamma-1)``.
    """
    rho_L, u_L, p_L = SHU_OSHER_POST
    U_L = np.array([rho_L, rho_L * u_L, p_L / (gas.gamma - 1.0) + 0.5 * rho_L * u_L**2])
    w = 10.0 * SHU_K_ORIG           # sin(5 x_orig) = sin(50 x - 25)
    phase = -5.0 * SHU_K_ORIG

    def rho_antiderivative(x: FloatArray) -> FloatArray:
        return x - SHU_AMP / w * np.cos(w * x + phase)

    edges = np.arange(nx + 1) / nx
    left = np.minimum(edges, X_SHOCK)              # longitud dentro del tramo postchoque
    right = np.maximum(edges, X_SHOCK)             # extremo dentro de la onda de entropía
    F = np.empty((3, nx + 1))
    F[0] = U_L[0] * left + rho_antiderivative(right) - rho_antiderivative(np.full_like(right, X_SHOCK))
    F[1] = U_L[1] * left
    F[2] = U_L[2] * left + (right - X_SHOCK) / (gas.gamma - 1.0)
    return nx * np.diff(F, axis=1)


def ood_initial_condition(name: str, nx: int, gas: GasParams | None = None) -> FloatArray:
    """Condición inicial conservativa ``(3, nx)`` del caso OOD ``name`` (medias de celda exactas)."""
    gas = gas or GasParams()
    if name in RIEMANN_OOD:
        W_in, W_out = RIEMANN_OOD[name]
        U0 = riemann_cell_averages(
            RiemannParams(positions=np.array(SLAB), W_states=np.array([W_in, W_out])), nx, gas)
    elif name == "shu_osher":
        U0 = _shu_osher_cell_averages(nx, gas)
    else:
        raise ValueError(f"caso OOD desconocido: {name!r}; opciones: {OOD_NAMES}")
    if not is_physical(U0, gas):
        raise RuntimeError(f"condición inicial OOD no física: {name}")
    return U0


def generate_ood_case(name: str, nx: int, gas: GasParams,
                      cfg: SolverConfig) -> dict[str, np.ndarray | str]:
    """Resuelve un caso OOD hasta ``cfg.t_final`` con el solver periódico.

    Returns:
        Las mismas claves que los conjuntos de entrenamiento y test, con ``N = 1``:
        ``U0`` y ``UT`` ``(1, 3, nx)``, ``x`` (centros de celda), ``family``
        ``[name]``, ``solver_times`` ``(1,)`` y ``meta`` (JSON con la descripción).
    """
    U0 = ood_initial_condition(name, nx, gas)
    t0 = time.perf_counter()
    UT = solve(U0, Grid(nx), gas, cfg)
    elapsed = time.perf_counter() - t0
    meta = {"equation": "euler_1d_periodic", "case": name, "description": DESCRIPTIONS[name],
            "gamma": gas.gamma, "cfl": cfg.cfl, "T": cfg.t_final, "nx": nx,
            "x": "centros de celda (j + 1/2)/nx", "wave_interaction_before_T": True}
    return {"U0": U0[None], "UT": UT[None], "x": (np.arange(nx) + 0.5) / nx,
            "family": np.array([name]), "solver_times": np.array([elapsed]),
            "meta": json.dumps(meta)}
