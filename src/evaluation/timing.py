"""Medición de tiempos y punto de equilibrio de coste (E7).

* :func:`time_callable` mide una función con calentamiento previo y varias
  repeticiones, y resume con la mediana y el rango intercuartílico. La
  mediana es robusta frente a interrupciones puntuales del sistema operativo.
  Los tiempos son de reloj (``perf_counter``), en segundos, en CPU.
* :func:`breakeven` calcula el número de simulaciones ``N*`` a partir del cual
  compensa el FNO::

      N* = (C_datos + C_entrenamiento) / (C_solver - C_FNO)

  Con la fórmula del enunciado, ``C_datos = N_train · C_solver``. Con el coste
  real se añaden las ejecuciones del detector de choques que hizo falta para
  seleccionar la familia B (decisión de la Fase 4.7). Si el FNO no es más
  rápido que el solver, nunca compensa y ``N* = inf``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np


def time_callable(fn: Callable[[], object], warmup: int = 2, repeats: int = 5) -> dict[str, float]:
    """Mide ``fn()``: ``warmup`` llamadas sin medir y ``repeats`` medidas.

    Returns:
        ``median``, ``q25``, ``q75`` y ``min`` en segundos, y ``repeats``.
    """
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup debe ser >= 0 y repeats >= 1")
    for _ in range(warmup):
        fn()
    times = np.empty(repeats)
    for i in range(repeats):
        t0 = time.perf_counter()
        fn()
        times[i] = time.perf_counter() - t0
    return {"median": float(np.median(times)), "q25": float(np.percentile(times, 25)),
            "q75": float(np.percentile(times, 75)), "min": float(times.min()), "repeats": repeats}


def breakeven(c_data: float, c_train: float, c_solver: float, c_fno: float) -> float:
    """Número de simulaciones ``N*`` a partir del cual el FNO sale más barato que el solver.

    Args:
        c_data: coste de generar el conjunto de entrenamiento (s).
        c_train: coste de entrenar el modelo (s).
        c_solver: coste del solver por simulación (s).
        c_fno: coste del FNO por simulación (s).

    Returns:
        ``(c_data + c_train) / (c_solver - c_fno)``, o ``inf`` si ``c_fno >= c_solver``.
    """
    if min(c_data, c_train, c_solver, c_fno) < 0:
        raise ValueError("los costes deben ser >= 0")
    saving = c_solver - c_fno
    return math.inf if saving <= 0 else (c_data + c_train) / saving
