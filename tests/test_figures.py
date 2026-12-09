"""Tests de la figura conjunta de E2–E4 (``src/evaluation/figures.py``).

Datos sintéticos en memoria. Se comprueba la regla de selección del detalle de
E3 (fijada antes de ver la figura: muestra mediana de la familia A según el
error del modelo base, y su choque de mayor salto de presión) y que la figura
se genera sin predicciones, como ocurre en un clon sin los ``.npz``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluation import figures
from src.state import GasParams, primitive_to_conservative

GAS = GasParams()
NX = 128


def _two_shock_state() -> np.ndarray:
    """Dos franjas rápidas: choques en ``x = 0.4`` (``p`` 2 -> 1) y ``x = 0.9`` (``p`` 4 -> 1)."""
    x = (np.arange(NX) + 0.5) / NX
    first, second = (x > 0.1) & (x < 0.4), (x > 0.6) & (x < 0.9)
    fast = first | second
    p = np.where(first, 2.0, np.where(second, 4.0, 1.0))
    return primitive_to_conservative(np.stack([np.where(fast, 1.0, 0.5), np.where(fast, 0.5, -0.5), p]), GAS)


def test_select_shock_zoom_picks_median_riemann_sample_and_strongest_shock() -> None:
    """Familia A con errores 0.1, 0.3, 0.2: su mediana es la muestra 3 (0.2).

    Los errores de la familia B (0.15, 0.17) están elegidos para que la mediana
    de TODAS las muestras sea otra (la 4, de la familia B): así se comprueba que
    la selección se restringe a la familia A.
    """
    U = _two_shock_state()
    UT = np.stack([U] * 5)
    family = np.array(["riemann", "smooth", "riemann", "riemann", "smooth"])
    pred = UT.copy()
    for i, err in ((0, 0.1), (1, 0.15), (2, 0.3), (3, 0.2), (4, 0.17)):
        pred[i] *= 1.0 + err                       # L2 relativo exactamente |err|
    i, j = figures.select_shock_zoom({"UT": UT, "family": family}, pred, GAS)
    assert i == 3
    assert abs((j + 0.5) / NX - 0.9) <= 1.0 / NX   # el salto 4 -> 1, no el 2 -> 1


def _fake_metrics() -> tuple[dict, dict]:
    def rep(v: float) -> dict:
        fam = {"l2_total": {"mean": v}}
        return {"metrics": {"all": fam, "riemann": fam, "smooth": {"l2_total": {"mean": v / 5}}}}

    e2 = {"baseline_persistence": {f: {"l2_total": {"mean": 0.5}} for f in ("all", "riemann", "smooth")},
          "runs": {f"n{n}": dict(rep(0.3 * n ** -0.35), n_train=n) for n in (100, 300, 1000)}}
    e4 = {"solver_repeat": {"nx512": rep(0.03), "nx1024": rep(0.04)},
          "runs": {"modes32": {"k_c": 16, "nx": {"nx256": rep(0.11), "nx512": rep(0.118), "nx1024": rep(0.123)},
                               "fno_repeat": {"nx512": rep(0.119), "nx1024": rep(0.124)}}}}
    return e2, e4


def test_figure_is_built_without_predictions(tmp_path: Path) -> None:
    """Sin datos ni predicciones (clon sin ``.npz``) la figura se genera igual, con el panel (b) vacío."""
    e2, e4 = _fake_metrics()
    path = figures.make_fno_e2_e4_figure(e2, e4, None, None, tmp_path)
    assert path.exists() and path.read_bytes()[:4] == b"%PDF"


def test_figure_with_zoom_is_deterministic(tmp_path: Path) -> None:
    """Con datos y predicciones, dos generaciones dan el mismo PDF byte a byte (sin diffs en Git)."""
    e2, e4 = _fake_metrics()
    U = _two_shock_state()
    test = {"UT": np.stack([U] * 2), "family": np.array(["riemann", "smooth"])}
    preds = {k_c: test["UT"] * (1 + 0.01 * k) for k, k_c in enumerate((8, 16, 32))}
    a = figures.make_fno_e2_e4_figure(e2, e4, test, preds, tmp_path / "a").read_bytes()
    b = figures.make_fno_e2_e4_figure(e2, e4, test, preds, tmp_path / "b").read_bytes()
    assert a == b
