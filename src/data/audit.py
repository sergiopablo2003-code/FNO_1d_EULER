"""Auditoría del dataset de Euler 1D: integridad, rangos, intensidad de choques y consistencia.

Funciones puras sobre el ``dict`` de un conjunto, tal como lo devuelve
:func:`src.data.generate.generate_split` o lo lee ``np.load``. Las usan
``tests/test_dataset.py`` y el notebook 03.

Intensidad de choque
--------------------
Se mide con el número de Mach del choque relativo al gas sin chocar,
``M = sqrt(1 + (gamma+1)/(2 gamma) (p2/p1 - 1))``, siendo ``p2/p1`` la razón
de presiones a través del choque (Rankine-Hugoniot; Toro, ec. 3.48).
* Familia A, en ``t = 0``: valor **exacto**. Se calcula con ``p*`` del solver
  exacto para cada salto inicial (cada salto da 0, 1 o 2 choques).
* Ambas familias, en ``t = T``: **estimación numérica**. Es la razón
  ``max p / min p`` en una ventana de ``±WINDOW`` celdas alrededor de cada
  máximo local del sensor de choques.
"""

from __future__ import annotations

import numpy as np

from src.data.generate import SHOCK_JUMP_MIN
from src.data.initial_conditions import sample_riemann_params
from src.solvers.exact_riemann import star_state
from src.state import FloatArray, GasParams, conservative_to_primitive, sound_speed

WINDOW: int = 3
PERCENTILES: tuple[int, ...] = (1, 50, 99)


def mach_from_pressure_ratio(ratio: FloatArray | float, gas: GasParams) -> FloatArray:
    """Mach del choque a partir de ``p2/p1 >= 1`` (Rankine-Hugoniot)."""
    g = gas.gamma
    return np.sqrt(1.0 + (g + 1.0) / (2.0 * g) * (np.asarray(ratio, dtype=float) - 1.0))


def conservation_scale(U0: FloatArray, gas: GasParams) -> FloatArray:
    """Escala ``S_q`` ``(..., 3)`` para normalizar la deriva de los totales conservados.

    * ``rho`` y ``E``: ``S = ∫|q(x,0)| dx``, que es ``> 0`` en cualquier estado físico.
    * ``rho u``: ``S = ∫rho_0 (|u_0| + c_0) dx``, el momento característico del gas
      moviéndose a su velocidad más la del sonido. Tiene las unidades del momento,
      no se anula nunca (``c_0 > 0``) y es ``>= ∫|rho u|``.

    No se usa ``|∫q(0)|`` (la definición literal de ``ε_cons`` del enunciado) ni
    ``∫|rho u|``, porque ambos pueden ser 0 en datos periódicos, por ejemplo en
    Sod con ``u = 0`` (Errores 4–5 y 16 de la bitácora). Integrales en ``[0, 1)``
    con malla uniforme: ``∫ = media``.
    """
    W = conservative_to_primitive(U0, gas)
    scale = np.abs(U0).mean(-1)
    scale[..., 1] = (W[..., 0, :] * (np.abs(W[..., 1, :]) + sound_speed(W, gas))).mean(-1)
    return scale


def integrity_report(data: dict, gas: GasParams) -> dict[str, float | int]:
    """``NaN``, positividad y deriva de conservación de un conjunto.

    La deriva de cada variable ``q`` es ``|∫q(T) - ∫q(0)| / S_q``, con la escala
    de :func:`conservation_scale`.

    Returns:
        ``n_nonfinite``, ``frac_nonpositive_rho`` y ``frac_nonpositive_p``
        (sobre todas las celdas de ``U0``, ``UT`` y ``U_traj``, si existe), y
        ``max_conservation_drift``.
    """
    arrays = [data["U0"], data["UT"]] + ([data["U_traj"]] if "U_traj" in data else [])
    n_nonfinite = int(sum(np.count_nonzero(~np.isfinite(a)) for a in arrays))
    n_cells = n_bad_rho = n_bad_p = 0
    for a in arrays:
        W = conservative_to_primitive(a, gas)
        n_cells += W[..., 0, :].size
        n_bad_rho += int(np.count_nonzero(~(W[..., 0, :] > 0)))
        n_bad_p += int(np.count_nonzero(~(W[..., 2, :] > 0)))
    I0, IT = data["U0"].mean(-1), data["UT"].mean(-1)          # (N, 3); dx = 1/Nx
    drift = np.abs(IT - I0) / conservation_scale(data["U0"], gas)
    return {"n_nonfinite": n_nonfinite, "frac_nonpositive_rho": n_bad_rho / n_cells,
            "frac_nonpositive_p": n_bad_p / n_cells, "max_conservation_drift": float(drift.max())}


def _summary(values: FloatArray) -> dict[str, float]:
    out = {"min": float(values.min()), "max": float(values.max())}
    out.update({f"p{q}": float(np.percentile(values, q)) for q in PERCENTILES})
    return out


def range_report(data: dict, gas: GasParams) -> dict[str, dict[str, dict[str, float]]]:
    """Rangos de ``rho``, ``u``, ``p`` y del Mach del flujo ``|u|/c``, por familia y tiempo.

    Returns:
        ``{"<familia>/<t0|T>": {"rho"|"u"|"p"|"mach": {min, p1, p50, p99, max}}}``.
    """
    report: dict[str, dict[str, dict[str, float]]] = {}
    for family in np.unique(data["family"]):
        mask = data["family"] == family
        for label, key in (("t0", "U0"), ("T", "UT")):
            W = conservative_to_primitive(data[key][mask], gas)
            mach = np.abs(W[:, 1]) / sound_speed(W, gas)
            report[f"{family}/{label}"] = {
                "rho": _summary(W[:, 0]), "u": _summary(W[:, 1]),
                "p": _summary(W[:, 2]), "mach": _summary(mach)}
    return report


def initial_jump_mach(seed: int, gas: GasParams) -> FloatArray:
    """Mach exacto de los choques que nacen de los saltos iniciales de una muestra de la familia A.

    Reconstruye los parámetros con la misma secuencia aleatoria que
    :func:`sample_initial_condition`. En el salto ``i``, el estado izquierdo es
    el del tramo ``i-1`` (periódico) y el derecho el del tramo ``i``. Hay choque
    a la izquierda si ``p* > p_L`` y a la derecha si ``p* > p_R``.
    """
    params = sample_riemann_params(np.random.default_rng(seed))
    W = params.W_states
    machs: list[float] = []
    for i in range(len(W)):
        W_L, W_R = tuple(W[i - 1]), tuple(W[i])
        p_star, _ = star_state(W_L, W_R, gas)
        machs += [float(mach_from_pressure_ratio(p_star / p, gas)) for p in (W_L[2], W_R[2])
                  if p_star > p]
    return np.array(machs)


def final_shock_mach(UT: FloatArray, gas: GasParams) -> FloatArray:
    """Estimación numérica del Mach de los choques presentes en ``UT`` ``(3, Nx)``.

    Una celda es candidata si el flujo se comprime (``u_{j-1} > u_{j+1}``), su
    sensor ``|p_{j+1} - p_{j-1}| / min`` es ``>= SHOCK_JUMP_MIN`` y es la primera
    posición del máximo del sensor en su ventana de ``±WINDOW`` celdas (así un
    empate entre celdas vecinas cuenta un solo choque). La razón de presiones es
    ``max p / min p`` en esa ventana.
    """
    W = conservative_to_primitive(UT, gas)
    u, p = W[1], W[2]
    p_r, p_l = np.roll(p, -1), np.roll(p, 1)
    sensor = np.abs(p_r - p_l) / np.minimum(p_r, p_l) * (np.roll(u, 1) > np.roll(u, -1))
    offsets = np.arange(-WINDOW, WINDOW + 1)
    idx = (np.arange(p.size)[:, None] + offsets[None, :]) % p.size     # (Nx, 2W+1)
    # Pico = primera posición del máximo en su ventana (argmax). Con ``sensor ==
    # max`` dos celdas empatadas, como las vecinas de un escalón nítido, contaban
    # el mismo choque dos veces (Error 15).
    is_peak = (sensor >= SHOCK_JUMP_MIN) & (sensor[idx].argmax(axis=1) == WINDOW)
    ratios = p[idx[is_peak]].max(axis=1) / p[idx[is_peak]].min(axis=1)
    return mach_from_pressure_ratio(ratios, gas)


def split_consistency(train: dict, tests: dict[int, dict]) -> dict[str, float | bool]:
    """Semillas disjuntas, alineación entre resoluciones de test y balance de familias.

    Args:
        train: conjunto de entrenamiento.
        tests: ``{nx: conjunto de test}``, por ejemplo ``{256: ..., 512: ..., 1024: ...}``.

    Returns:
        ``seeds_disjoint``, ``test_seeds_equal``, ``max_alignment_error`` (la
        media por bloques de cada malla fina frente a la más gruesa) y las
        fracciones de la familia A (``riemann``) en cada conjunto.
    """
    nxs = sorted(tests)
    base = tests[nxs[0]]
    out: dict[str, float | bool] = {
        "seeds_disjoint": not set(train["seeds"]) & set(base["seeds"]),
        "test_seeds_equal": all(np.array_equal(tests[n]["seeds"], base["seeds"]) for n in nxs),
        "frac_riemann_train": float(np.mean(train["family"] == "riemann")),
    }
    err = 0.0
    for n in nxs:
        out[f"frac_riemann_test_{n}"] = float(np.mean(tests[n]["family"] == "riemann"))
        r = n // nxs[0]
        coarse = tests[n]["U0"].reshape(*base["U0"].shape, r).mean(-1)
        err = max(err, float(np.abs(coarse - base["U0"]).max()))
    out["max_alignment_error"] = err
    return out
