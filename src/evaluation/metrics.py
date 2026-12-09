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
* **Oscilaciones de Gibbs y nitidez (E3),** sobre ``rho`` y ``p``:

  - cociente de variación total periódica ``TV(pred) / TV(true)``: ``> 1``
    indica oscilaciones espurias y ``< 1``, una solución suavizada;
  - sobreoscilación local junto a los choques de la VERDAD: cuánto se sale
    la predicción del intervalo ``[min, max]`` de la verdad a distancia
    ``<= OVERSHOOT_HALF_WIDTH`` del choque, dividido por el salto ``max - min``.
    La ventana es una LONGITUD FÍSICA (decisión de la Fase 4.3): ``0.078``,
    1.25 veces la distancia ``1 / (2 k_c)`` del primer lóbulo de Gibbs con el
    menor ``k_c = 8`` de E3; son ±20 celdas en 256 y vale igual en E4. Es la medida directa del
    fenómeno de Gibbs (``~0.09`` para una serie de Fourier truncada de un
    escalón).
"""

from __future__ import annotations

import numpy as np

from src.data.audit import conservation_scale
from src.state import FloatArray, GasParams, conservative_to_primitive, validate_state_shape

L2_KEYS: tuple[str, ...] = ("total", "rho", "rho_u", "E")
CONS_KEYS: tuple[str, ...] = ("rho", "rho_u", "E")
GIBBS_KEYS: tuple[str, ...] = ("rho", "p")
SHOCK_JUMP_MIN: float = 0.1     # mismo umbral que src.data.generate / src.data.audit
OVERSHOOT_HALF_WIDTH: float = 0.078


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


def _rho_p(U: FloatArray, gas: GasParams) -> FloatArray:
    """Densidad y presión ``(N, 2, Nx)`` a partir de conservativas ``(N, 3, Nx)``."""
    W = conservative_to_primitive(np.asarray(U, dtype=float), gas)
    return W[:, [0, 2]]


def total_variation_ratio(U_pred: FloatArray, U_true: FloatArray, gas: GasParams) -> FloatArray:
    """Cociente de variación total periódica ``TV(pred) / TV(true)`` de ``rho`` y ``p``.

    ``TV(w) = sum_j |w_{j+1} - w_j|`` con ``w_{Nx} = w_0``. Es independiente
    de las unidades y de traslaciones periódicas comunes.

    Returns:
        ``(N, 2)`` con columnas ``GIBBS_KEYS = (rho, p)``. Si la verdad es
        constante (``TV = 0``), el cociente es ``inf`` o ``NaN``.
    """
    _check_pair(U_pred, U_true)

    def tv(w: FloatArray) -> FloatArray:
        return np.abs(np.roll(w, -1, axis=-1) - w).sum(-1)

    with np.errstate(divide="ignore", invalid="ignore"):
        return tv(_rho_p(U_pred, gas)) / tv(_rho_p(U_true, gas))


def shock_centers(U: FloatArray, gas: GasParams, window: int = 3) -> np.ndarray:
    """Índices de los choques de un estado ``(3, Nx)``, con el criterio de ``src.data.audit``.

    Una celda es choque si el flujo se comprime (``u_{j-1} > u_{j+1}``), su
    sensor ``|p_{j+1} - p_{j-1}| / min`` es ``>= SHOCK_JUMP_MIN`` y es la
    primera posición del máximo del sensor en ``±window`` celdas (un choque
    cuenta una sola vez; Error 15).
    """
    W = conservative_to_primitive(np.asarray(U, dtype=float), gas)
    u, p = W[1], W[2]
    p_r, p_l = np.roll(p, -1), np.roll(p, 1)
    sensor = np.abs(p_r - p_l) / np.minimum(p_r, p_l) * (np.roll(u, 1) > np.roll(u, -1))
    idx = (np.arange(p.size)[:, None] + np.arange(-window, window + 1)[None, :]) % p.size
    return np.flatnonzero((sensor >= SHOCK_JUMP_MIN) & (sensor[idx].argmax(axis=1) == window))


def shock_overshoot(U_pred: FloatArray, U_true: FloatArray, gas: GasParams,
                    half_width: float = OVERSHOOT_HALF_WIDTH) -> FloatArray:
    """Mayor sobreoscilación relativa de ``rho`` y ``p`` junto a los choques de la verdad.

    En cada choque ``j`` de ``U_true`` (ver :func:`shock_centers`) y su ventana
    periódica ``V = [j - w, j + w]``, con ``w = round(half_width · Nx)`` celdas
    (``half_width`` es una longitud en el dominio ``[0, 1)``)::

        o = max(max_V pred - max_V true, min_V true - min_V pred, 0) / (max_V true - min_V true)

    El valor por muestra es el máximo sobre sus choques. ``o = 0`` si la
    predicción no se sale del rango de la verdad (aunque esté suavizada).

    Returns:
        ``(N, 2)`` con columnas ``(rho, p)``; ``NaN`` si la verdad no tiene choques.
    """
    _check_pair(U_pred, U_true)
    wp, wt = _rho_p(U_pred, gas), _rho_p(U_true, gas)
    nx = wt.shape[-1]
    window = int(round(half_width * nx))
    if not 1 <= window < nx // 2:
        raise ValueError(f"half_width = {half_width} da una ventana de {window} celdas con Nx = {nx}")
    out = np.full((wt.shape[0], 2), np.nan)
    for i in range(wt.shape[0]):
        centers = shock_centers(np.asarray(U_true[i], dtype=float), gas)
        if centers.size == 0:
            continue
        idx = (centers[:, None] + np.arange(-window, window + 1)[None, :]) % nx   # (S, 2w+1)
        tp, pp = wt[i][:, idx], wp[i][:, idx]                                      # (2, S, 2w+1)
        t_max, t_min = tp.max(-1), tp.min(-1)
        over = np.maximum(np.maximum(pp.max(-1) - t_max, t_min - pp.min(-1)), 0.0)
        out[i] = (over / (t_max - t_min)).max(-1)
    return out


def _stats(values: FloatArray) -> dict[str, float]:
    """Media, mediana, percentil 95 y máximo, ignorando ``NaN``.

    Si hay ``NaN`` (por ejemplo, muestras sin choques), añade ``n_valid``.
    """
    v = np.asarray(values, dtype=float)
    valid = v[~np.isnan(v)]
    if valid.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "p95": float("nan"),
                "max": float("nan"), "n_valid": 0}
    out = {"mean": float(valid.mean()), "median": float(np.median(valid)),
           "p95": float(np.percentile(valid, 95)), "max": float(valid.max())}
    if valid.size < v.size:
        out["n_valid"] = int(valid.size)
    return out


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
