"""Métricas de error físico de las predicciones del FNO en Euler 1D (E2–E7).

Funciones puras en NumPy sobre arrays ``(N, 3, Nx)`` con ``U = (rho, rho u, E)``
en unidades adimensionales y dominio periódico ``[0, 1)`` con malla uniforme.
Todas devuelven valores POR MUESTRA; :func:`summarize` los agrega para
``metrics.json``, globalmente y por familia de condiciones iniciales.

* **Error L2 relativo:** ``||pred - true||_2 / ||true||_2``, global (sobre los
  tres canales, la misma definición que ``src.training.trainer.relative_l2``)
  y por canal. Con malla uniforme el factor ``dx`` se cancela.
* **Error de conservación** ``ε_cons(q) = |∫q_pred(T) - ∫q(0)| / S_q``. En
  periódico el total exacto en ``T`` es el de ``t = 0``, así que la referencia
  es ``U0`` y no ``UT``. La escala ``S_q`` es
  :func:`src.data.audit.conservation_scale` (decisión de la Fase 4.1): la
  definición literal ``|∫q(0)|`` se anula para ``rho u`` en datos periódicos.
* **Positividad:** ``rho > 0`` y ``p > 0`` en todas las celdas. El FNO no la
  garantiza por construcción.
"""

from __future__ import annotations

import numpy as np

from src.data.audit import conservation_scale
from src.state import FloatArray, GasParams, conservative_to_primitive, validate_state_shape

L2_KEYS: tuple[str, ...] = ("total", "rho", "rho_u", "E")
CONS_KEYS: tuple[str, ...] = ("rho", "rho_u", "E")


def _check_pair(U_pred: FloatArray, U_ref: FloatArray) -> None:
    """Comprueba que ambos arrays son ``(N, 3, Nx)`` con la misma forma."""
    validate_state_shape(U_pred)
    if U_pred.ndim != 3 or U_pred.shape != U_ref.shape:
        raise ValueError(f"se esperaban dos arrays (N, 3, Nx) iguales, recibido "
                         f"{U_pred.shape} y {U_ref.shape}")


def relative_l2_by_variable(U_pred: FloatArray, U_true: FloatArray) -> FloatArray:
    """Error L2 relativo global y por canal conservativo.

    Args:
        U_pred: predicción ``(N, 3, Nx)``.
        U_true: verdad terreno ``(N, 3, Nx)`` en la misma malla.

    Returns:
        ``(N, 4)`` con columnas ``L2_KEYS = (total, rho, rho_u, E)``. El
        denominador de ``rho_u`` puede ser pequeño si el gas está casi en
        reposo; por eso el error global es la métrica principal.
    """
    _check_pair(U_pred, U_true)
    pred, true = np.asarray(U_pred, dtype=float), np.asarray(U_true, dtype=float)
    tiny = np.finfo(float).tiny
    diff = pred - true
    total = np.linalg.norm(diff, axis=(1, 2)) / np.maximum(np.linalg.norm(true, axis=(1, 2)), tiny)
    per_var = np.linalg.norm(diff, axis=2) / np.maximum(np.linalg.norm(true, axis=2), tiny)
    return np.column_stack([total, per_var])


def conservation_error(U_pred: FloatArray, U0: FloatArray, gas: GasParams) -> FloatArray:
    """Error de conservación ``|∫q_pred - ∫q_0| / S_q`` de cada variable.

    Args:
        U_pred: predicción en ``T``, ``(N, 3, Nx)``.
        U0: condición inicial en la MISMA malla, ``(N, 3, Nx)``.
        gas: parámetros del gas (la escala de ``rho u`` usa ``c_0``).

    Returns:
        ``(N, 3)`` con columnas ``CONS_KEYS = (rho, rho_u, E)``. Un solver
        conservativo da ``~1e-16``; el FNO, en general, no.
    """
    _check_pair(U_pred, U0)
    pred, u0 = np.asarray(U_pred, dtype=float), np.asarray(U0, dtype=float)
    drift = np.abs(pred.mean(-1) - u0.mean(-1))  # ∫ = media en [0, 1)
    return drift / conservation_scale(u0, gas)


def positivity_report(U_pred: FloatArray, gas: GasParams) -> dict[str, FloatArray]:
    """Positividad de densidad y presión de cada predicción.

    Args:
        U_pred: predicción ``(N, 3, Nx)``.
        gas: parámetros del gas.

    Returns:
        ``rho_min`` y ``p_min`` ``(N,)``, y ``physical`` ``(N,)`` booleano:
        ``True`` si la muestra es finita con ``rho > 0`` y ``p > 0`` en todas
        las celdas. Con ``rho <= 0`` la presión puede ser ``NaN``; esa muestra
        cuenta como no física.
    """
    validate_state_shape(U_pred)
    U = np.asarray(U_pred, dtype=float)
    W = conservative_to_primitive(U, gas)
    rho_min, p_min = W[:, 0].min(-1), W[:, 2].min(-1)
    finite = np.all(np.isfinite(U), axis=(1, 2)) & np.isfinite(p_min)
    return {"rho_min": rho_min, "p_min": p_min,
            "physical": finite & (rho_min > 0.0) & (p_min > 0.0)}


def _stats(values: FloatArray) -> dict[str, float]:
    """Media, mediana, percentil 95 y máximo de un vector."""
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def summarize(per_sample: dict[str, FloatArray], family: np.ndarray) -> dict[str, dict]:
    """Agrega métricas por muestra para ``metrics.json``.

    Args:
        per_sample: nombre de la métrica -> vector ``(N,)``. Los booleanos
            (por ejemplo ``physical``) se resumen como fracción de ``True``.
        family: etiquetas ``(N,)`` (``"riemann"`` o ``"smooth"``).

    Returns:
        ``{"all": {...}, "<familia>": {...}}``. Cada entrada es ``n`` y, por
        métrica, ``{mean, median, p95, max}`` o la fracción si es booleana.
    """
    family = np.asarray(family)
    groups = {"all": np.ones(family.shape, dtype=bool)}
    groups.update({str(f): family == f for f in np.unique(family)})
    out: dict[str, dict] = {}
    for name, mask in groups.items():
        entry: dict[str, object] = {"n": int(mask.sum())}
        for key, values in per_sample.items():
            v = np.asarray(values)
            if v.shape != family.shape:
                raise ValueError(f"'{key}' tiene forma {v.shape}, se esperaba {family.shape}")
            entry[key] = float(v[mask].mean()) if v.dtype == bool else _stats(v[mask])
        out[name] = entry
    return out
