"""Pipeline de generación del dataset de Euler 1D periódico (funciones puras).

Flujo:
1. :func:`select_seeds` elige las semillas, alternando las familias (50/50). La
   familia A (Riemann) siempre se acepta. En la familia B (suave) se descartan
   las semillas que no han formado un choque en ``T`` (decisión B1), según
   :func:`has_shock`.
2. :func:`generate_split` resuelve cada semilla con MUSCL-Hancock + HLLC en la
   resolución pedida y mide el tiempo de cada ejecución (``C_solver`` en E7). Si
   se pide, guarda también la trayectoria intermedia (E5).
3. :func:`save_npz` escribe el resultado en ``data/*.npz``.

Los conjuntos de test en 256, 512 y 1024 se generan con **las mismas semillas
aceptadas**, de modo que E4 compara las mismas condiciones iniciales.

Detector de choques
-------------------
En un gradiente suave, el salto de presión entre dos celdas se reduce a la mitad
al refinar la malla al doble. En un choque capturado se mantiene, porque el
choque ocupa siempre unas 2 celdas. Hay choque si
``sensor(512) / sensor(256) >= SHOCK_RATIO_MIN`` y
``sensor(256) >= SHOCK_JUMP_MIN``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from src.data.initial_conditions import Family, sample_initial_condition
from src.solvers.muscl_hllc import solve, solve_trajectory
from src.state import FloatArray, GasParams, Grid, SolverConfig, conservative_to_primitive

T_FINAL: float = 0.2
SHOCK_RATIO_MIN: float = 0.8
SHOCK_JUMP_MIN: float = 0.1
DETECTOR_NX: tuple[int, int] = (256, 512)
TRAIN_SEED_START: int = 0
TEST_SEED_START: int = 1_000_000
FAMILIES: tuple[Family, Family] = ("riemann", "smooth")


def default_solver_config() -> SolverConfig:
    """Configuración del solver para todo el dataset (``CFL = 0.9``, ``T = 0.2``)."""
    return SolverConfig(cfl=0.9, t_final=T_FINAL)


def shock_sensor(U: FloatArray, gas: GasParams) -> float:
    """Mayor salto relativo de presión entre dos celdas, sólo donde hay compresión.

    ``s_j = |p_{j+1} - p_{j-1}| / min(p_{j+1}, p_{j-1})`` si ``u_{j-1} > u_{j+1}``
    (el flujo se comprime), y 0 en otro caso. Los índices son periódicos.

    Args:
        U: conservativas ``(3, Nx)``.
        gas: gas ideal.

    Returns:
        ``max_j s_j`` (adimensional, ``>= 0``).
    """
    W = conservative_to_primitive(U, gas)
    u, p = W[1], W[2]
    p_r, p_l = np.roll(p, -1), np.roll(p, 1)
    jump = np.abs(p_r - p_l) / np.minimum(p_r, p_l)
    compressive = np.roll(u, 1) > np.roll(u, -1)
    return float(np.max(jump * compressive))


def has_shock(seed: int, family: Family, gas: GasParams, cfg: SolverConfig) -> bool:
    """``True`` si la solución en ``T`` contiene un choque formado (criterio de refinamiento)."""
    s_coarse, s_fine = (
        shock_sensor(solve(sample_initial_condition(seed, family, nx, gas), Grid(nx), gas, cfg), gas)
        for nx in DETECTOR_NX
    )
    return s_coarse >= SHOCK_JUMP_MIN and s_fine / s_coarse >= SHOCK_RATIO_MIN


def select_seeds(n_samples: int, seed_start: int, gas: GasParams,
                 cfg: SolverConfig, max_tries_per_sample: int = 100,
                 ) -> tuple[list[int], list[Family], dict[str, int]]:
    """Elige ``n_samples`` semillas, con las familias alternadas A, B, A, B, ...

    Las semillas se prueban en orden desde ``seed_start``. La familia B salta a
    la siguiente semilla hasta encontrar una con choque, como mucho
    ``max_tries_per_sample`` veces seguidas. Con un rechazo de ~44 %, agotar el
    límite tiene una probabilidad de ~1e-36. Si ocurre, indica que los rangos o
    el detector están mal calibrados, y se lanza un error en vez de colgarse.

    Raises:
        RuntimeError: si una muestra de la familia B agota ``max_tries_per_sample``.

    Returns:
        ``(seeds, families, stats)``, donde ``stats`` cuenta las semillas
        probadas y rechazadas de la familia B.
    """
    seeds: list[int] = []
    families: list[Family] = []
    tried, rejected = 0, 0
    candidate = seed_start
    for i in range(n_samples):
        family = FAMILIES[i % 2]
        if family == "smooth":
            for _ in range(max_tries_per_sample):
                tried += 1
                if has_shock(candidate, family, gas, cfg):
                    break
                rejected += 1
                candidate += 1
            else:
                raise RuntimeError(
                    f"familia B: {max_tries_per_sample} rechazos seguidos hasta la semilla "
                    f"{candidate - 1} (muestra {i}); revisar los rangos de la familia o el detector")
        seeds.append(candidate)
        families.append(family)
        candidate += 1
    return seeds, families, {"smooth_tried": tried, "smooth_rejected": rejected}


def generate_split(seeds: list[int], families: list[Family], nx: int, gas: GasParams,
                   cfg: SolverConfig, n_steps: int | None = None,
                   extra_meta: dict | None = None) -> dict[str, np.ndarray | str]:
    """Resuelve cada condición inicial y empaqueta el conjunto con las claves estándar.

    Args:
        seeds, families: semillas aceptadas y su familia (de :func:`select_seeds`).
        nx: número de celdas.
        gas, cfg: gas ideal y configuración del solver.
        n_steps: si se da, guarda ``U_traj`` con ``n_steps + 1`` instantáneas (E5).
        extra_meta: entradas adicionales para ``meta``, como las estadísticas de rechazo.

    Returns:
        Diccionario con ``U0`` y ``UT`` ``(N, 3, nx)``, ``U_traj``
        ``(N, n_steps+1, 3, nx)`` (opcional), ``family`` ``(N,)``, ``x`` (centros
        de celda), ``seeds`` ``(N,)``, ``solver_times`` ``(N,)`` (segundos de
        :func:`solve`, sin la trayectoria) y ``meta`` (JSON).
    """
    if len(seeds) != len(families):
        raise ValueError("seeds y families deben tener la misma longitud")
    grid = Grid(nx)
    U0 = np.stack([sample_initial_condition(s, f, nx, gas) for s, f in zip(seeds, families)])
    UT = np.empty_like(U0)
    times = np.empty(len(seeds))
    for i in range(len(seeds)):
        t0 = time.perf_counter()
        UT[i] = solve(U0[i], grid, gas, cfg)
        times[i] = time.perf_counter() - t0
    out: dict[str, np.ndarray | str] = {
        "U0": U0, "UT": UT, "family": np.array(families), "x": (np.arange(nx) + 0.5) / nx,
        "seeds": np.array(seeds, dtype=np.int64), "solver_times": times,
    }
    if n_steps is not None:
        out["U_traj"] = np.stack([solve_trajectory(u, grid, gas, cfg, n_steps) for u in U0])
    meta = {"equation": "euler_1d_periodic", "gamma": gas.gamma, "cfl": cfg.cfl,
            "T": cfg.t_final, "nx": nx, "n_samples": len(seeds), "n_steps": n_steps,
            "x": "centros de celda (j + 1/2)/nx", "shock_ratio_min": SHOCK_RATIO_MIN,
            "shock_jump_min": SHOCK_JUMP_MIN, "detector_nx": list(DETECTOR_NX)}
    out["meta"] = json.dumps({**meta, **(extra_meta or {})})
    return out


def save_npz(path: Path, data: dict[str, np.ndarray | str]) -> Path:
    """Guarda ``data`` comprimido en ``path`` (crea la carpeta si no existe)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return path
