"""Experimento E1: verificación de MUSCL-Hancock + HLLC frente a soluciones exactas.

Dos estudios en el dominio ``[0, 1]`` con gas ideal:

* **Problemas de Riemann de Toro (tests 1–5, tabla 4.1)** con contornos
  transmisivos: error L1 en primitivas frente a las **medias de celda** de la
  solución exacta (decisión 8). Con discontinuidades se espera orden ≤ 1.
* **Onda de entropía suave periódica** ``rho = 1 + 0.2 sin(2 pi (x - u0 t))``,
  ``u = u0``, ``p = 1``: medias de celda analíticas; se espera orden → 2.

Los ``x0`` se han elegido (con el solver exacto) para que ninguna onda alcance
el contorno en ``t``. ``run_e1`` escribe ``metrics.json`` determinista (sin
fechas ni tiempos de ejecución).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.solvers.exact_riemann import State, exact_riemann_solution
from src.solvers.muscl_hllc import solve
from src.state import (
    FloatArray,
    GasParams,
    Grid,
    SolverConfig,
    conservative_to_primitive,
    primitive_to_conservative,
)

VARIABLES: tuple[str, str, str] = ("rho", "u", "p")

# (W_L, W_R, x0, t). Tiempos de Toro (2009), tabla 4.1.
TORO_PROBLEMS: dict[str, tuple[State, State, float, float]] = {
    "test1": ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.5, 0.25),
    "test2": ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.5, 0.15),
    "test3": ((1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 0.5, 0.012),
    "test4": ((1.0, 0.0, 0.01), (1.0, 0.0, 100.0), 0.4, 0.035),
    "test5": ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.0950), 0.4, 0.035),
}


def l1_errors(W_num: FloatArray, W_ref: FloatArray, dx: float) -> FloatArray:
    """Error L1 discreto ``dx * sum_i |W_num - W_ref|`` por variable, forma ``(3,)``."""
    return dx * np.abs(W_num - W_ref).sum(axis=-1)


def observed_orders(nxs: list[int], errors: FloatArray) -> FloatArray:
    """Orden observado entre mallas consecutivas.

    Args:
        nxs: resoluciones crecientes ``(K,)``.
        errors: errores ``(K, ...)``.

    Returns:
        ``log(e_k / e_{k+1}) / log(N_{k+1} / N_k)``, forma ``(K-1, ...)``.
    """
    e = np.asarray(errors, dtype=float)
    n = np.asarray(nxs, dtype=float).reshape(-1, *([1] * (e.ndim - 1)))
    return np.log(e[:-1] / e[1:]) / np.log(n[1:] / n[:-1])


def exact_cell_averages(
    W_L: State, W_R: State, x0: float, t: float, grid: Grid, gas: GasParams,
    n_sub: int = 32,
) -> FloatArray:
    """Medias de celda de la solución exacta de Riemann, en primitivas ``(3, Nx)``.

    Se promedian las **conservativas** con la regla del punto medio sobre ``n_sub``
    subpuntos por celda y después se convierten a primitivas (coherente con el
    significado de las incógnitas de volúmenes finitos).
    """
    offsets = ((np.arange(n_sub) + 0.5) / n_sub - 0.5) * grid.dx
    x_sub = (grid.x_centers[:, None] + offsets[None, :]).ravel()
    W_sub = exact_riemann_solution(W_L, W_R, x_sub, t, x0, gas)
    U_avg = primitive_to_conservative(W_sub, gas).reshape(3, grid.nx, n_sub).mean(axis=-1)
    return conservative_to_primitive(U_avg, gas)


def toro_errors(
    problem: str, nxs: list[int], gas: GasParams, cfl: float
) -> FloatArray:
    """Errores L1 ``(len(nxs), 3)`` de MUSCL-HLLC (transmisivo) en un test de Toro."""
    W_L, W_R, x0, t = TORO_PROBLEMS[problem]
    errors = []
    for nx in nxs:
        grid = Grid(nx)
        W0 = np.where(grid.x_centers < x0, np.array(W_L)[:, None], np.array(W_R)[:, None])
        U = solve(primitive_to_conservative(W0, gas), grid, gas,
                  SolverConfig(cfl=cfl, t_final=t), bc="transmissive")
        W_ref = exact_cell_averages(W_L, W_R, x0, t, grid, gas)
        errors.append(l1_errors(conservative_to_primitive(U, gas), W_ref, grid.dx))
    return np.array(errors)


def _entropy_wave_cell_avg(grid: Grid, shift: float, amp: float = 0.2) -> FloatArray:
    """Medias de celda analíticas de ``1 + amp sin(2 pi (x - shift))``."""
    k, x, dx = 2.0 * np.pi, grid.x_centers, grid.dx
    return 1.0 + amp * (np.cos(k * (x - dx / 2 - shift)) - np.cos(k * (x + dx / 2 - shift))) / (k * dx)


def smooth_convergence(
    nxs: list[int], gas: GasParams, cfl: float, u0: float = 1.0, t: float = 1.0
) -> FloatArray:
    """Errores L1 en ``rho`` ``(len(nxs),)`` para la onda de entropía periódica."""
    errors = []
    for nx in nxs:
        grid = Grid(nx)
        W0 = np.stack([_entropy_wave_cell_avg(grid, 0.0), np.full(nx, u0), np.ones(nx)])
        U = solve(primitive_to_conservative(W0, gas), grid, gas, SolverConfig(cfl=cfl, t_final=t))
        rho = conservative_to_primitive(U, gas)[0]
        errors.append(grid.dx * np.abs(rho - _entropy_wave_cell_avg(grid, u0 * t)).sum())
    return np.array(errors)


def run_e1(
    out_dir: Path,
    nxs_toro: tuple[int, ...] = (100, 200, 400, 800, 1600),
    nxs_smooth: tuple[int, ...] = (32, 64, 128, 256, 512, 1024),
    gas: GasParams = GasParams(),
    cfl: float = 0.9,
) -> dict:
    """Ejecuta E1 completo y escribe ``out_dir / "metrics.json"``.

    Returns:
        El diccionario de métricas escrito (ver estructura en el ROADMAP/bitácora).
    """
    metrics: dict = {
        "config": {"gamma": gas.gamma, "cfl": cfl, "limiter": "minmod",
                   "flux": "HLLC-PVRS", "reconstruction": "primitive",
                   "reference": "exact cell averages (32 midpoint subpoints)"},
        "toro": {},
    }
    for name, (W_L, W_R, x0, t) in TORO_PROBLEMS.items():
        err = toro_errors(name, list(nxs_toro), gas, cfl)
        order = observed_orders(list(nxs_toro), err)
        metrics["toro"][name] = {
            "W_L": list(W_L), "W_R": list(W_R), "x0": x0, "t": t, "nx": list(nxs_toro),
            "l1": {v: err[:, i].tolist() for i, v in enumerate(VARIABLES)},
            "order": {v: order[:, i].tolist() for i, v in enumerate(VARIABLES)},
        }
    err_s = smooth_convergence(list(nxs_smooth), gas, cfl)
    metrics["smooth"] = {"nx": list(nxs_smooth), "l1_rho": err_s.tolist(),
                         "order": observed_orders(list(nxs_smooth), err_s).tolist()}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
