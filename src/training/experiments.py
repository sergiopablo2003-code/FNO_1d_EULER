"""Ejecutor común de los experimentos E2–E7 del FNO en Euler 1D.

Cada entrenamiento ("run") se guarda en su propia subcarpeta del experimento
(decisión de la Fase 4.2)::

    results/E2_dataset_size/
        metrics.json            # agrega todos los runs (versionado en Git)
        n100/model.pt           # state_dict (fuera de Git)
        n100/predictions.npz    # U_pred (N_test, 3, Nx), inference_times (N_test,)
        ...

Presupuesto de entrenamiento: el mismo número de pasos del optimizador para
cualquier tamaño de conjunto (decisión de la Fase 4.2), de modo que E2 aísla
el efecto de la cantidad de datos y no mezcla "pocos datos" con "poco
entrenamiento". Con ``batch_size = 32``, 6400 pasos son 200 épocas con
``N = 1000``.

Todas las magnitudes son adimensionales (``U = (rho, rho u, E)``, dominio
periódico ``[0, 1)``, ``T = 0.2``).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from src.evaluation import metrics
from src.evaluation.timing import breakeven, time_callable
from src.models.fno1d import FNO1dConfig, NormalizedFNO1d
from src.state import FloatArray, GasParams, conservative_to_primitive
from src.training.trainer import TrainConfig, evaluate_model, train_model

BASE_MODEL = FNO1dConfig(in_channels=3, out_channels=3, n_modes=32, hidden_channels=64, n_layers=4)
BASE_TRAIN = TrainConfig(epochs=200, batch_size=32, lr=1e-3, weight_decay=1e-4, seed=0)
TARGET_STEPS: int = 6400
E2_SIZES: tuple[int, ...] = (100, 300, 1000)
E3_MODES: tuple[int, ...] = (16, 32, 64)   # k_c = n_modes / 2 = 8, 16, 32 (decisión de la Fase 4.1)
E5_STEPS: tuple[int, ...] = (2, 5, 10)      # pasos autorregresivos (decisión de la Fase 4.5)


def load_split(path: Path) -> dict[str, np.ndarray]:
    """Lee un conjunto ``.npz`` (sin ``allow_pickle``) como ``dict`` en memoria."""
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def epochs_for_steps(n_samples: int, batch_size: int, target_steps: int) -> int:
    """Épocas necesarias para dar al menos ``target_steps`` pasos del optimizador.

    Cada época da ``ceil(n_samples / batch_size)`` pasos (el último lote puede
    ser incompleto).
    """
    if n_samples < 1 or batch_size < 1 or target_steps < 1:
        raise ValueError("n_samples, batch_size y target_steps deben ser >= 1")
    return math.ceil(target_steps / math.ceil(n_samples / batch_size))


def evaluate_predictions(U_pred: FloatArray, U0: FloatArray, UT: FloatArray,
                         family: np.ndarray, gas: GasParams) -> dict[str, dict]:
    """Métricas físicas de un conjunto de predicciones, resumidas para ``metrics.json``.

    Args:
        U_pred: predicción en ``T``, ``(N, 3, Nx)``.
        U0: condición inicial (referencia de ``ε_cons``), ``(N, 3, Nx)``.
        UT: verdad terreno del solver en ``T``, ``(N, 3, Nx)``.
        family: etiquetas ``(N,)``.
        gas: parámetros del gas.

    Returns:
        Salida de :func:`src.evaluation.metrics.summarize` con ``l2_<canal>``,
        ``cons_<variable>``, ``rho_min``, ``p_min`` y ``physical``.
    """
    l2 = metrics.relative_l2_by_variable(U_pred, UT)
    cons = metrics.conservation_error(U_pred, U0, gas)
    pos = metrics.positivity_report(U_pred, gas)
    per_sample: dict[str, np.ndarray] = {f"l2_{k}": l2[:, i] for i, k in enumerate(metrics.L2_KEYS)}
    per_sample.update({f"cons_{k}": cons[:, i] for i, k in enumerate(metrics.CONS_KEYS)})
    per_sample.update(pos)
    return metrics.summarize(per_sample, family)


def run_training(model_cfg: FNO1dConfig, train_cfg: TrainConfig,
                 train: dict[str, np.ndarray], test: dict[str, np.ndarray],
                 run_dir: Path, gas: GasParams) -> dict:
    """Entrena un FNO, lo evalúa en ``test`` y guarda modelo y predicciones.

    Args:
        model_cfg, train_cfg: arquitectura e hiperparámetros.
        train: conjunto con ``U0`` y ``UT`` ``(N, 3, Nx)``.
        test: conjunto con ``U0``, ``UT`` y ``family``.
        run_dir: carpeta del run; se crea si no existe.
        gas: parámetros del gas.

    Returns:
        Resumen del run, serializable a JSON: configuración, ``n_train``,
        ``n_params``, ``train_time_s``, ``loss`` (por época), ``final_loss``,
        tiempo medio de inferencia y ``metrics`` (ver
        :func:`evaluate_predictions`).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(train_cfg.seed)   # inicialización de pesos reproducible
    model = NormalizedFNO1d(model_cfg)
    history = train_model(model, train["U0"], train["UT"], train_cfg)
    ev = evaluate_model(model, test["U0"], test["UT"], device=train_cfg.device)
    torch.save(model.state_dict(), run_dir / "model.pt")
    np.savez_compressed(run_dir / "predictions.npz", U_pred=ev["U_pred"],
                        inference_times=ev["inference_times"])
    return {
        "model_config": asdict(model_cfg),
        "train_config": asdict(train_cfg),
        "n_train": int(train["U0"].shape[0]),
        "n_params": int(history["n_params"]),
        "train_time_s": float(history["train_time_s"]),
        "loss": [float(v) for v in history["loss"]],
        "final_loss": float(history["loss"][-1]),
        "inference_time_mean_s": float(np.mean(ev["inference_times"])),
        "metrics": evaluate_predictions(ev["U_pred"], test["U0"], test["UT"], test["family"], gas),
    }


def run_e2(out_dir: Path, train: dict[str, np.ndarray], test: dict[str, np.ndarray],
           gas: GasParams, sizes: tuple[int, ...] = E2_SIZES,
           model_cfg: FNO1dConfig = BASE_MODEL, base_train: TrainConfig = BASE_TRAIN,
           target_steps: int = TARGET_STEPS) -> dict:
    """E2: error en test frente al tamaño del conjunto de entrenamiento.

    Usa las primeras ``N`` muestras de ``train`` (las familias se alternan, así
    que cada subconjunto es 50/50) con el mismo número de pasos del optimizador.
    Incluye la referencia trivial ``U_pred = U0`` (persistencia), que cualquier
    modelo útil debe mejorar. Escribe ``out_dir/metrics.json``.

    Returns:
        ``{"target_steps", "baseline_persistence", "runs": {"n100": ..., ...}}``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {
        "target_steps": target_steps,
        "baseline_persistence": evaluate_predictions(test["U0"], test["U0"], test["UT"],
                                                     test["family"], gas),
        "runs": {},
    }
    for n in sizes:
        if n > train["U0"].shape[0]:
            raise ValueError(f"N = {n} supera el conjunto de entrenamiento ({train['U0'].shape[0]})")
        subset = {"U0": train["U0"][:n], "UT": train["UT"][:n]}
        cfg = replace(base_train, epochs=epochs_for_steps(n, base_train.batch_size, target_steps))
        result["runs"][f"n{n}"] = run_training(model_cfg, cfg, subset, test, out_dir / f"n{n}", gas)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def gibbs_report(U_pred: FloatArray, UT: FloatArray, family: np.ndarray, gas: GasParams) -> dict:
    """Variación total relativa y sobreoscilación junto a los choques, resumidas (E3)."""
    tv = metrics.total_variation_ratio(U_pred, UT, gas)
    over = metrics.shock_overshoot(U_pred, UT, gas)
    per_sample = {f"tv_ratio_{k}": tv[:, i] for i, k in enumerate(metrics.GIBBS_KEYS)}
    per_sample.update({f"overshoot_{k}": over[:, i] for i, k in enumerate(metrics.GIBBS_KEYS)})
    return metrics.summarize(per_sample, family)


def run_e3(out_dir: Path, train: dict[str, np.ndarray], test: dict[str, np.ndarray],
           gas: GasParams, modes: tuple[int, ...] = E3_MODES,
           reuse: dict[int, tuple[dict, Path]] | None = None,
           base_train: TrainConfig = BASE_TRAIN, target_steps: int = TARGET_STEPS) -> dict:
    """E3: error, oscilaciones de Gibbs y nitidez frente al número de modos de Fourier.

    Entrena con todo ``train`` un modelo por cada ``n_modes`` (el resto de la
    arquitectura es ``BASE_MODEL``), con el mismo presupuesto de pasos que E2.

    Args:
        reuse: ``n_modes -> (resumen del run, carpeta del run)`` de un
            experimento anterior con la MISMA configuración (por ejemplo, el
            ``n1000`` de E2 para ``n_modes = 32``). Se comprueba que modelo,
            entrenamiento y tamaño coinciden; si no, ``ValueError``.

    Returns:
        ``{"modes": {"modes16": {...}, ...}}``; cada run añade ``k_c`` y
        ``gibbs`` (ver :func:`gibbs_report`). Escribe ``out_dir/metrics.json``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse = reuse or {}
    n = int(train["U0"].shape[0])
    train_cfg = replace(base_train, epochs=epochs_for_steps(n, base_train.batch_size, target_steps))
    result: dict = {"target_steps": target_steps,
                    "gibbs_truth_vs_truth": gibbs_report(test["UT"], test["UT"], test["family"], gas),
                    "modes": {}}
    for m in modes:
        model_cfg = replace(BASE_MODEL, n_modes=m)
        if m in reuse:
            summary, run_dir = reuse[m]
            same = (summary["model_config"] == asdict(model_cfg)
                    and summary["train_config"] == asdict(train_cfg) and summary["n_train"] == n)
            if not same:
                raise ValueError(f"el run reutilizado para n_modes = {m} no tiene la misma configuración")
            summary = dict(summary, reused_from=f"{run_dir.parent.name}/{run_dir.name}")
        else:
            run_dir = out_dir / f"modes{m}"
            summary = run_training(model_cfg, train_cfg, train, test, run_dir, gas)
        with np.load(run_dir / "predictions.npz") as pred:
            U_pred = pred["U_pred"]
        summary["k_c"] = m // 2
        summary["gibbs"] = gibbs_report(U_pred, test["UT"], test["family"], gas)
        result["modes"][f"modes{m}"] = summary
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_trained_model(summary: dict, run_dir: Path) -> NormalizedFNO1d:
    """Reconstruye un FNO entrenado a partir de su resumen (``model_config``) y su ``model.pt``."""
    model = NormalizedFNO1d(FNO1dConfig(**summary["model_config"]))
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    return model.eval()


def upsample_repeat(U: FloatArray, factor: int) -> FloatArray:
    """Pasa ``(N, 3, Nx)`` a ``(N, 3, factor·Nx)`` repitiendo cada celda (constante a trozos).

    Conserva exactamente las medias de celda y los totales: es la forma más
    simple de llevar una solución gruesa a la malla fina (referencia de E4).
    """
    if factor < 1:
        raise ValueError(f"factor debe ser >= 1, recibido {factor}")
    return np.repeat(np.asarray(U), factor, axis=-1)


def _full_report(U_pred: FloatArray, test: dict[str, np.ndarray], gas: GasParams) -> dict:
    """Métricas físicas y de Gibbs de unas predicciones frente a un conjunto de test."""
    return {"metrics": evaluate_predictions(U_pred, test["U0"], test["UT"], test["family"], gas),
            "gibbs": gibbs_report(U_pred, test["UT"], test["family"], gas)}


def run_e4(out_dir: Path, runs: dict[str, tuple[dict, Path]], tests: dict[int, dict[str, np.ndarray]],
           gas: GasParams, nx_train: int = 256) -> dict:
    """E4: superresolución sin reentrenar (evaluar en mallas más finas que la de entrenamiento).

    Para cada modelo entrenado en ``nx_train`` y cada malla de ``tests`` (alineadas
    por semilla), evalúa el FNO directamente en esa malla y guarda
    ``out_dir/<run>/nx<Nx>/predictions.npz``. En las mallas finas añade dos
    referencias que repiten celdas de ``nx_train``:

    * ``solver_repeat``: verdad del solver en ``nx_train``. Su error es el suelo
      debido a que la propia verdad cambia al refinar (no a ningún modelo).
    * ``<run>/fno_repeat``: predicción del FNO en ``nx_train``. Si evaluar el
      FNO en la malla fina no la mejora, la superresolución no aporta nada
      frente a interpolar.

    Args:
        runs: ``nombre -> (resumen del run, carpeta con model.pt)``.
        tests: ``Nx -> conjunto`` (``U0``, ``UT``, ``family``, ``seeds``); debe
            incluir ``nx_train``.

    Returns:
        ``{"solver_repeat": {"nx512": ...}, "runs": {nombre: {"k_c", "source",
        "nx": {"nx256": ...}, "fno_repeat": {"nx512": ...}}}}``. Escribe
        ``out_dir/metrics.json``.
    """
    if nx_train not in tests:
        raise ValueError(f"tests debe incluir la malla de entrenamiento {nx_train}")
    base = tests[nx_train]
    for nx, test in tests.items():
        if nx % nx_train or not np.array_equal(test["seeds"], base["seeds"]):
            raise ValueError(f"el test de Nx = {nx} no está alineado con el de Nx = {nx_train}")
    fine = sorted(nx for nx in tests if nx != nx_train)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"nx_train": nx_train,
                    "solver_repeat": {f"nx{nx}": _full_report(upsample_repeat(base["UT"], nx // nx_train),
                                                              tests[nx], gas) for nx in fine},
                    "runs": {}}
    for name, (summary, run_dir) in runs.items():
        model = load_trained_model(summary, run_dir)
        entry: dict = {"k_c": summary["model_config"]["n_modes"] // 2,
                       "source": f"{run_dir.parent.name}/{run_dir.name}", "nx": {}, "fno_repeat": {}}
        preds: dict[int, np.ndarray] = {}
        for nx in sorted(tests):
            ev = evaluate_model(model, tests[nx]["U0"], tests[nx]["UT"])
            preds[nx] = ev["U_pred"]
            nx_dir = out_dir / name / f"nx{nx}"
            nx_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(nx_dir / "predictions.npz", U_pred=ev["U_pred"],
                                inference_times=ev["inference_times"])
            entry["nx"][f"nx{nx}"] = dict(_full_report(ev["U_pred"], tests[nx], gas),
                                          inference_time_mean_s=float(np.mean(ev["inference_times"])))
        for nx in fine:
            entry["fno_repeat"][f"nx{nx}"] = _full_report(upsample_repeat(preds[nx_train], nx // nx_train),
                                                          tests[nx], gas)
        result["runs"][name] = entry
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def trajectory_pairs(U_traj: FloatArray, n: int) -> tuple[FloatArray, FloatArray]:
    """Pares ``(U_k, U_{k+1})`` con paso ``Δt = T/n`` a partir de las trayectorias guardadas.

    Args:
        U_traj: ``(N, S+1, 3, Nx)`` con ``S`` pasos equiespaciados en ``[0, T]``
            (``S = 10`` en el dataset).
        n: pasos autorregresivos; debe dividir a ``S``.

    Returns:
        ``(X, Y)``, cada uno ``(N·n, 3, Nx)``: las ``n`` transiciones de cada
        trayectoria entre las instantáneas ``0, S/n, 2S/n, ..., S``.
    """
    n_snap = U_traj.shape[1] - 1
    if n < 1 or n_snap % n:
        raise ValueError(f"n = {n} no divide los {n_snap} pasos de la trayectoria")
    idx = np.arange(0, n_snap + 1, n_snap // n)
    shape = (-1, *U_traj.shape[2:])
    return U_traj[:, idx[:-1]].reshape(shape), U_traj[:, idx[1:]].reshape(shape)


@torch.no_grad()
def rollout(model: NormalizedFNO1d, U0: FloatArray, n: int,
            device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    """Aplica el modelo de un paso ``n`` veces desde ``U0``, muestra a muestra.

    No se corrige ni se detiene un estado no físico: el despliegue sigue y
    las métricas lo registran (E5 mide el esquema tal cual).

    Returns:
        ``states`` ``(N, n+1, 3, Nx)`` (float32; ``states[:, 0] = U0``) y
        ``times`` ``(N,)``: segundos de las ``n`` llamadas de cada muestra (E7).
    """
    model.eval().to(device)
    x = torch.as_tensor(np.asarray(U0), dtype=torch.float32)
    states, times = [], []
    for i in range(x.shape[0]):
        u = x[i : i + 1].to(device)
        traj = [u.cpu()]
        t0 = time.perf_counter()
        for _ in range(n):
            u = model(u)
            traj.append(u.cpu())
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        states.append(torch.stack(traj, dim=1))
    return torch.cat(states).numpy(), np.asarray(times)


def _growth(states: FloatArray, test: dict[str, np.ndarray], n: int, gas: GasParams) -> dict:
    """Error, conservación y positividad en cada paso del despliegue frente a ``U_traj``."""
    n_snap = test["U_traj"].shape[1] - 1
    out: dict[str, list] = {"step": [], "t_fraction": [], "l2_mean": [], "l2_mean_riemann": [],
                            "l2_mean_smooth": [], "cons_E_mean": [], "physical": []}
    fam = np.asarray(test["family"])
    for k in range(1, n + 1):
        ref = test["U_traj"][:, k * n_snap // n]
        l2 = metrics.relative_l2_by_variable(states[:, k], ref)[:, 0]
        out["step"].append(k)
        out["t_fraction"].append(k / n)
        out["l2_mean"].append(float(np.mean(l2)))
        out["l2_mean_riemann"].append(float(np.mean(l2[fam == "riemann"])))
        out["l2_mean_smooth"].append(float(np.mean(l2[fam == "smooth"])))
        out["cons_E_mean"].append(float(np.mean(metrics.conservation_error(states[:, k], test["U0"], gas)[:, 2])))
        out["physical"].append(float(np.mean(metrics.positivity_report(states[:, k], gas)["physical"])))
    return out


def run_e5(out_dir: Path, train: dict[str, np.ndarray], test: dict[str, np.ndarray], gas: GasParams,
           steps: tuple[int, ...] = E5_STEPS, direct: tuple[dict, Path] | None = None,
           model_cfg: FNO1dConfig = BASE_MODEL, base_train: TrainConfig = BASE_TRAIN,
           target_steps: int = TARGET_STEPS) -> dict:
    """E5: modelo directo ``U(0) -> U(T)`` frente a ``n`` pasos autorregresivos de ``Δt = T/n``.

    Para cada ``n`` entrena un modelo de un paso con los pares de
    :func:`trajectory_pairs` (entrenamiento de un paso, con cada par
    independiente) y el MISMO presupuesto de pasos del optimizador que el
    directo (decisiones de la Fase 4.5). Lo despliega desde ``U0`` en test y
    compara el estado final con el mismo ``UT`` que el modelo directo.

    Args:
        direct: ``(resumen, carpeta)`` del modelo directo ya entrenado (el
            ``n1000`` de E2), que se añade como ``n = 1``.

    Returns:
        ``{"runs": {"n1": ..., "n2": ..., ...}}``; cada run tiene ``metrics``,
        ``gibbs``, ``growth`` (por paso) y tiempos. Escribe ``out_dir/metrics.json``
        y ``out_dir/n<k>/{model.pt, predictions.npz}`` (``predictions.npz``
        incluye además ``U_rollout`` ``(N, n+1, 3, Nx)``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict = {"target_steps": target_steps, "runs": {}}
    if direct is not None:
        summary, run_dir = direct
        with np.load(run_dir / "predictions.npz") as pred:
            U_pred = pred["U_pred"]
        result["runs"]["n1"] = dict(summary, n=1, reused_from=f"{run_dir.parent.name}/{run_dir.name}",
                                    gibbs=gibbs_report(U_pred, test["UT"], test["family"], gas),
                                    growth=_growth(np.stack([test["U0"], U_pred], axis=1), test, 1, gas))
    for n in steps:
        X, Y = trajectory_pairs(train["U_traj"], n)
        cfg = replace(base_train, epochs=epochs_for_steps(X.shape[0], base_train.batch_size, target_steps))
        run_dir = out_dir / f"n{n}"
        run_dir.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)
        model = NormalizedFNO1d(model_cfg)
        history = train_model(model, X, Y, cfg)
        torch.save(model.state_dict(), run_dir / "model.pt")
        states, times = rollout(model, test["U0"], n, device=cfg.device)
        np.savez_compressed(run_dir / "predictions.npz", U_pred=states[:, -1], inference_times=times,
                            U_rollout=states)
        result["runs"][f"n{n}"] = {
            "n": n, "model_config": asdict(model_cfg), "train_config": asdict(cfg),
            "n_pairs": int(X.shape[0]), "n_params": int(history["n_params"]),
            "train_time_s": float(history["train_time_s"]),
            "loss": [float(v) for v in history["loss"]], "final_loss": float(history["loss"][-1]),
            "inference_time_mean_s": float(np.mean(times)),
            **_full_report(states[:, -1], test, gas),
            "growth": _growth(states, test, n, gas),
        }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def ood_case_report(U_pred: FloatArray, case: dict[str, np.ndarray], gas: GasParams) -> dict[str, float]:
    """Métricas de UNA predicción ``(1, 3, Nx)`` en un caso fuera de distribución (sin resumir)."""
    l2 = metrics.relative_l2_by_variable(U_pred, case["UT"])[0]
    cons = metrics.conservation_error(U_pred, case["U0"], gas)[0]
    pos = metrics.positivity_report(U_pred, gas)
    tv = metrics.total_variation_ratio(U_pred, case["UT"], gas)[0]
    over = metrics.shock_overshoot(U_pred, case["UT"], gas)[0]
    out = {f"l2_{k}": float(l2[i]) for i, k in enumerate(metrics.L2_KEYS)}
    out.update({f"cons_{k}": float(cons[i]) for i, k in enumerate(metrics.CONS_KEYS)})
    out.update({"rho_min": float(pos["rho_min"][0]), "p_min": float(pos["p_min"][0]),
                "physical": bool(pos["physical"][0])})
    out.update({f"tv_ratio_{k}": float(tv[i]) for i, k in enumerate(metrics.GIBBS_KEYS)})
    out.update({f"overshoot_{k}": float(over[i]) for i, k in enumerate(metrics.GIBBS_KEYS)})
    return out


def run_e6(out_dir: Path, train: dict[str, np.ndarray], test: dict[str, np.ndarray],
           ood: dict[str, dict[str, np.ndarray]], gas: GasParams, base: tuple[dict, Path],
           autoregressive: tuple[dict, Path], model_cfg: FNO1dConfig = BASE_MODEL,
           base_train: TrainConfig = BASE_TRAIN, target_steps: int = TARGET_STEPS) -> dict:
    """E6: variables de entrada (conservativas frente a primitivas) y casos fuera de distribución.

    1. Entrena un modelo con ENTRADA primitiva ``W(0) = (rho, u, p)`` y la misma
       salida conservativa ``U(T)`` que el modelo base (decisión de la Fase 4.6:
       sólo cambia la entrada), con la misma arquitectura y presupuesto. Se
       compara con el base en ``test``.
    2. Evalúa en cada caso de ``ood`` (Sod, Lax, Shu-Osher; ``N = 1``) el
       directo conservativo, el directo primitivo, el autorregresivo y la
       persistencia ``U_pred = U0``.

    Args:
        base: ``(resumen, carpeta)`` del directo conservativo (``n1000`` de E2).
        autoregressive: ``(resumen, carpeta)`` de un run de E5; su resumen
            debe tener ``n`` (pasos del despliegue).

    Returns:
        ``{"inputs": {"conservative": ..., "primitive": ...}, "ood": {caso:
        {modelo: métricas}}}``. Escribe ``out_dir/metrics.json``,
        ``out_dir/primitive/{model.pt, predictions.npz}`` y
        ``out_dir/ood_predictions.npz`` (claves ``<caso>__<modelo>``).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    to_w = lambda U: conservative_to_primitive(np.asarray(U, dtype=float), gas)  # noqa: E731

    # 1. Entrada primitiva frente a conservativa
    cfg = replace(base_train, epochs=epochs_for_steps(train["U0"].shape[0], base_train.batch_size, target_steps))
    prim_dir = out_dir / "primitive"
    prim_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    prim = NormalizedFNO1d(model_cfg)
    history = train_model(prim, to_w(train["U0"]), train["UT"], cfg)
    torch.save(prim.state_dict(), prim_dir / "model.pt")
    ev = evaluate_model(prim, to_w(test["U0"]), test["UT"], device=cfg.device)
    np.savez_compressed(prim_dir / "predictions.npz", U_pred=ev["U_pred"], inference_times=ev["inference_times"])
    base_summary, base_dir = base
    with np.load(base_dir / "predictions.npz") as pred:
        base_pred = pred["U_pred"]
    result: dict = {"inputs": {
        "conservative": {"reused_from": f"{base_dir.parent.name}/{base_dir.name}",
                         "final_loss": base_summary["final_loss"], **_full_report(base_pred, test, gas)},
        "primitive": {"input": "W = (rho, u, p)", "model_config": asdict(model_cfg),
                      "train_config": asdict(cfg), "train_time_s": float(history["train_time_s"]),
                      "loss": [float(v) for v in history["loss"]], "final_loss": float(history["loss"][-1]),
                      "inference_time_mean_s": float(np.mean(ev["inference_times"])),
                      **_full_report(ev["U_pred"], test, gas)},
    }, "ood": {}}

    # 2. Casos fuera de distribución
    cons_model = load_trained_model(*base)
    auto_summary, auto_dir = autoregressive
    auto_model, n_auto = load_trained_model(auto_summary, auto_dir), int(auto_summary["n"])
    arrays: dict[str, np.ndarray] = {}
    for name, case in ood.items():
        preds = {
            "persistence": np.asarray(case["U0"], dtype=float),
            "direct_conservative": evaluate_model(cons_model, case["U0"], case["UT"])["U_pred"],
            "direct_primitive": evaluate_model(prim, to_w(case["U0"]), case["UT"])["U_pred"],
            f"autoregressive_n{n_auto}": rollout(auto_model, case["U0"], n_auto)[0][:, -1],
        }
        result["ood"][name] = {model: ood_case_report(U, case, gas) for model, U in preds.items()}
        arrays.update({f"{name}__{model}": U for model, U in preds.items()})
    np.savez_compressed(out_dir / "ood_predictions.npz", **arrays)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_e7(out_dir: Path, tests: dict[int, dict[str, np.ndarray]], models: list[dict],
           solve_fn: Callable[[np.ndarray, int], object], detector_fn: Callable[[int], object],
           detector_seeds: list[int], n_train: int, n_detector_calls: int,
           n_samples: int = 20, warmup: int = 2, repeats: int = 5) -> dict:
    """E7: coste del solver y del FNO en CPU y punto de equilibrio ``N*``.

    Todo se mide en la misma sesión con :func:`time_callable` (mediana de
    ``repeats`` tras ``warmup``), sobre las ``n_samples`` primeras condiciones
    iniciales de cada malla de ``tests``. El coste por simulación es la media,
    sobre esas muestras, de las medianas.

    * Solver: ``solve_fn(U0, nx)`` en cada malla.
    * Datos de entrenamiento (decisión de la Fase 4.7): ``literal = n_train ·
      C_solver(256)``; ``real = literal + n_detector_calls · C_detector``, con
      ``C_detector`` medido con ``detector_fn(seed)`` en ``detector_seeds``.
    * FNO, muestra a muestra (la misma tarea que el solver) y por lote (las
      ``N`` del test a la vez, dividido entre ``N``). Un modelo autorregresivo
      (``n > 1``) cuenta sus ``n`` llamadas.

    Args:
        models: lista de ``{"name", "summary", "run_dir", "n", "nx"}``; ``nx``
            es la lista de mallas de evaluación; ``summary`` debe tener
            ``model_config`` y ``train_time_s`` (coste de entrenamiento).

    Returns:
        ``{"solver": {...}, "data_cost_s": {...}, "models": {nombre: {nx: {...}}}}``,
        con ``N*`` literal y real, muestra a muestra y por lote. Escribe
        ``out_dir/metrics.json``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    solver = {}
    for nx, test in sorted(tests.items()):
        per = [time_callable(lambda u=u: solve_fn(u, nx), warmup=1, repeats=max(1, repeats // 2))["median"]
               for u in test["U0"][:n_samples]]
        solver[f"nx{nx}"] = {"mean_s": float(np.mean(per)), "std_s": float(np.std(per)), "n_samples": len(per)}
    det = [time_callable(lambda s=s: detector_fn(s), warmup=0, repeats=1)["median"] for s in detector_seeds]
    c_det = float(np.mean(det))
    c_lit = n_train * solver[f"nx{min(tests)}"]["mean_s"]
    result: dict = {
        "threads": {"torch": torch.get_num_threads()},
        "solver": solver,
        "data_cost_s": {"literal": c_lit, "detector_per_call_s": c_det,
                        "n_detector_calls": n_detector_calls, "real": c_lit + n_detector_calls * c_det},
        "models": {},
    }
    for spec in models:
        model = load_trained_model(spec["summary"], spec["run_dir"])
        n_steps, c_train = int(spec.get("n", 1)), float(spec["summary"]["train_time_s"])

        @torch.no_grad()
        def step(u: torch.Tensor, model: NormalizedFNO1d = model, n_steps: int = n_steps) -> torch.Tensor:
            for _ in range(n_steps):
                u = model(u)
            return u

        entry = {"n": n_steps, "train_time_s": c_train, "nx": {}}
        for nx in spec["nx"]:
            x = torch.as_tensor(tests[nx]["U0"], dtype=torch.float32)
            single = float(np.mean([time_callable(lambda u=x[i : i + 1]: step(u), warmup, repeats)["median"]
                                    for i in range(n_samples)]))
            batch = time_callable(lambda: step(x), warmup=1, repeats=max(1, repeats // 2))["median"] / x.shape[0]
            c_sol = solver[f"nx{nx}"]["mean_s"]
            entry["nx"][f"nx{nx}"] = {
                "single_s": single, "batch_per_sample_s": batch, "speedup_single": c_sol / single,
                "speedup_batch": c_sol / batch,
                "n_star": {f"{kind}_{cost}": breakeven(result["data_cost_s"][cost], c_train, c_sol, c_fno)
                           for kind, c_fno in (("single", single), ("batch", batch))
                           for cost in ("literal", "real")},
            }
        result["models"][spec["name"]] = entry
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# --- Apéndice A: FNO de juguete en la ecuación del calor -----------------------------

TOY_NU, TOY_T = 0.01, 0.1
TOY_NX_TRAIN, TOY_NX_TESTS = 128, (128, 256, 512)
TOY_MODEL = FNO1dConfig(in_channels=1, out_channels=1, n_modes=16, hidden_channels=64, n_layers=4)
TOY_TRAIN = TrainConfig(epochs=100, batch_size=32, lr=1e-3, weight_decay=1e-4, seed=0)


def toy_diffusion_datasets(n_train: int = 1000, n_test: int = 200) -> tuple[dict, dict[int, dict]]:
    """Datos del notebook 02: ``u(x,0) -> u(x,T)`` del calor periódico, con solución exacta.

    Entrenamiento con la semilla 0 en ``TOY_NX_TRAIN`` nodos; test con la semilla 1
    en cada malla de ``TOY_NX_TESTS`` (mismas funciones en las tres mallas).
    """
    from src.data.diffusion import make_diffusion_dataset   # import local: sólo lo usa el juguete

    train = make_diffusion_dataset(seed=0, n_samples=n_train, nx=TOY_NX_TRAIN, nu=TOY_NU, t=TOY_T)
    tests = {nx: make_diffusion_dataset(seed=1, n_samples=n_test, nx=nx, nu=TOY_NU, t=TOY_T)
             for nx in TOY_NX_TESTS}
    return train, tests


def run_toy_diffusion(out_dir: Path, train: dict, tests: dict[int, dict],
                      model_cfg: FNO1dConfig = TOY_MODEL, train_cfg: TrainConfig = TOY_TRAIN) -> dict:
    """Entrena el FNO de juguete del apéndice A y lo evalúa en mallas más finas sin reentrenar.

    Reproduce el entrenamiento del notebook 02 (misma semilla de pesos y de
    datos). Guarda ``model.pt`` y ``nx{N}/predictions.npz`` (``U_pred``,
    ``inference_times``) en ``out_dir``.

    Returns:
        Resumen serializable (también en ``out_dir/metrics.json``): configuración,
        ``train_time_s``, ``loss`` y, por malla, ``rel_l2`` por muestra con su
        media y desviación. ``superres_ratio`` es ``max(error fino) / error de
        entrenamiento``; el criterio de la Fase 2 es ``<= 1.05``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(train_cfg.seed)
    model = NormalizedFNO1d(model_cfg)
    history = train_model(model, train["U0"], train["UT"], train_cfg)
    torch.save(model.state_dict(), out_dir / "model.pt")
    per_nx = {}
    for nx, d in tests.items():
        ev = evaluate_model(model, d["U0"], d["UT"], device=train_cfg.device)
        (out_dir / f"nx{nx}").mkdir(exist_ok=True)
        np.savez_compressed(out_dir / f"nx{nx}" / "predictions.npz", U_pred=ev["U_pred"],
                            inference_times=ev["inference_times"])
        per_nx[f"nx{nx}"] = {"rel_l2": [float(v) for v in ev["rel_l2"]], "rel_l2_mean": ev["rel_l2_mean"],
                             "rel_l2_std": ev["rel_l2_std"]}
    nx_train = int(np.asarray(train["U0"]).shape[-1])
    fine = [v["rel_l2_mean"] for k, v in per_nx.items() if k != f"nx{nx_train}"]
    result = {
        "model_config": asdict(model_cfg), "train_config": asdict(train_cfg),
        "nu": TOY_NU, "T": TOY_T, "nx_train": nx_train,
        "train_time_s": float(history["train_time_s"]),
        "loss": [float(v) for v in history["loss"]], "nx": per_nx,
        "superres_ratio": (max(fine) / per_nx[f"nx{nx_train}"]["rel_l2_mean"]) if fine else None,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
