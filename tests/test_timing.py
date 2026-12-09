"""Tests de la medición de tiempos y del punto de equilibrio (``src/evaluation/timing.py``).

Referencias independientes de la implementación: funciones de duración conocida
(``time.sleep``), un contador de llamadas, y ``N*`` calculado a mano con la
definición ``(C_datos + C_entrenamiento) / (C_solver - C_FNO)``.
"""

from __future__ import annotations

import math
import time

import pytest

from src.evaluation.timing import breakeven, time_callable


def test_time_callable_counts_calls_and_measures_known_duration() -> None:
    calls = []

    def fn() -> None:
        calls.append(1)
        time.sleep(0.02)

    out = time_callable(fn, warmup=2, repeats=3)
    assert len(calls) == 5 and out["repeats"] == 3
    assert 0.018 <= out["min"] <= out["q25"] <= out["median"] <= out["q75"]
    assert out["median"] < 0.2          # holgura para un sistema cargado


def test_time_callable_median_ignores_one_slow_outlier() -> None:
    """Una repetición lenta (interrupción del sistema) no mueve la mediana."""
    durations = iter([0.0, 0.01, 0.01, 0.5, 0.01, 0.01])   # 1 de calentamiento + 5 medidas; media ~0.11

    def fn() -> None:
        time.sleep(next(durations))

    out = time_callable(fn, warmup=1, repeats=5)
    assert out["median"] < 0.05


@pytest.mark.parametrize("warmup, repeats", [(-1, 3), (0, 0)])
def test_time_callable_rejects_invalid_arguments(warmup: int, repeats: int) -> None:
    with pytest.raises(ValueError):
        time_callable(lambda: None, warmup=warmup, repeats=repeats)


def test_breakeven_hand_value() -> None:
    """Datos 80 s + entrenamiento 1200 s; ahorro de 0.08 - 0.008 = 0.072 s => N* = 1280/0.072."""
    assert breakeven(80.0, 1200.0, 0.08, 0.008) == pytest.approx(1280.0 / 0.072, rel=1e-12)


def test_breakeven_infinite_when_fno_is_not_faster() -> None:
    assert breakeven(80.0, 1200.0, 0.08, 0.08) == math.inf
    assert breakeven(80.0, 1200.0, 0.08, 0.1) == math.inf


def test_breakeven_monotonicity() -> None:
    """N* baja si el FNO es más barato o el solver más caro, y sube con el coste inicial."""
    base = breakeven(100.0, 1000.0, 0.1, 0.01)
    assert breakeven(100.0, 1000.0, 0.1, 0.001) < base
    assert breakeven(100.0, 1000.0, 0.5, 0.01) < base
    assert breakeven(300.0, 1000.0, 0.1, 0.01) > base


def test_breakeven_rejects_negative_costs() -> None:
    with pytest.raises(ValueError):
        breakeven(-1.0, 10.0, 0.1, 0.01)
