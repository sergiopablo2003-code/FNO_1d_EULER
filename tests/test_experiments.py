"""Tests del ejecutor de experimentos (``src/training/experiments.py``).

Datos sintéticos ligeros en memoria (``Nx = 32``, modelos pequeños, pocos
pasos). Las referencias salen de la especificación y de la física:

* el presupuesto de pasos del optimizador se deriva de su definición
  (``épocas · ceil(N / B) >= pasos``, y es la mínima);
* la predicción de persistencia ``U_pred = U0`` conserva exactamente los
  totales y es física, sea cual sea el modelo;
* un checkpoint guardado reproduce bit a bit las predicciones guardadas;
* una traslación periódica ``U(T) = roll(U0)`` es un operador que el FNO
  puede representar, así que la pérdida debe bajar al entrenar.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import src.training.experiments as ex
from src.models.fno1d import FNO1dConfig, NormalizedFNO1d
from src.state import GasParams, is_physical, primitive_to_conservative
from src.training.trainer import TrainConfig

GAS = GasParams()
NX = 32
TINY_MODEL = FNO1dConfig(in_channels=3, out_channels=3, n_modes=8, hidden_channels=8, n_layers=2)


def _dataset(n: int, seed: int = 0, shift: int = 3) -> dict[str, np.ndarray]:
    """Estados físicos suaves aleatorios; ``UT`` es la traslación periódica de ``U0``."""
    rng = np.random.default_rng(seed)
    x = (np.arange(NX) + 0.5) / NX
    U0 = []
    for _ in range(n):
        k = rng.integers(1, 4)
        ph = rng.uniform(0, 2 * np.pi, 3)
        rho = 1.0 + 0.3 * np.sin(2 * np.pi * k * x + ph[0])
        u = 0.5 * np.sin(2 * np.pi * k * x + ph[1])
        p = 1.0 + 0.3 * np.cos(2 * np.pi * k * x + ph[2])
        U0.append(primitive_to_conservative(np.stack([rho, u, p]), GAS))
    U0 = np.stack(U0)
    family = np.array(["riemann", "smooth"] * (n // 2) + ["riemann"] * (n % 2))
    return {"U0": U0, "UT": np.roll(U0, shift, axis=-1), "family": family}


# --- Presupuesto de pasos ---------------------------------------------------------

@pytest.mark.parametrize("n, batch, steps", [(1000, 32, 6400), (300, 32, 6400), (100, 32, 6400),
                                             (10, 32, 7), (64, 32, 5), (33, 32, 1)])
def test_epochs_reach_target_steps_minimally(n: int, batch: int, steps: int) -> None:
    """Con ``e`` épocas se dan ``e·ceil(N/B)`` pasos: deben llegar al objetivo y ``e - 1`` no."""
    e = ex.epochs_for_steps(n, batch, steps)
    per_epoch = math.ceil(n / batch)
    assert e * per_epoch >= steps
    assert e == 1 or (e - 1) * per_epoch < steps


def test_epochs_for_steps_of_the_e2_design() -> None:
    """Valores del diseño aprobado: 200 épocas con N = 1000 y exactamente 6400 pasos en los tres tamaños."""
    epochs = [ex.epochs_for_steps(n, 32, ex.TARGET_STEPS) for n in ex.E2_SIZES]
    assert epochs == [1600, 640, 200]
    assert [e * math.ceil(n / 32) for e, n in zip(epochs, ex.E2_SIZES)] == [6400] * 3


@pytest.mark.parametrize("args", [(0, 32, 10), (10, 0, 10), (10, 32, 0)])
def test_epochs_for_steps_rejects_invalid(args: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError):
        ex.epochs_for_steps(*args)


# --- Evaluación --------------------------------------------------------------------

def test_persistence_prediction_conserves_exactly() -> None:
    """``U_pred = U0`` conserva los totales y es física por construcción; su L2 frente a ``UT`` no es 0."""
    data = _dataset(6)
    out = ex.evaluate_predictions(data["U0"], data["U0"], data["UT"], data["family"], GAS)
    for key in ("cons_rho", "cons_rho_u", "cons_E"):
        assert out["all"][key]["max"] == 0.0
    assert out["all"]["physical"] == 1.0
    assert out["all"]["l2_total"]["mean"] > 0.0
    assert out["riemann"]["n"] + out["smooth"]["n"] == 6


def test_load_split_roundtrip(tmp_path: Path) -> None:
    data = _dataset(4)
    np.savez_compressed(tmp_path / "s.npz", **data)
    loaded = ex.load_split(tmp_path / "s.npz")
    assert set(loaded) == set(data)
    for key in data:
        np.testing.assert_array_equal(loaded[key], data[key])


# --- Un run completo ------------------------------------------------------------------

def _run(tmp_path: Path, name: str, epochs: int = 3, lr: float = 1e-3) -> dict:
    train, test = _dataset(8, seed=1), _dataset(4, seed=2)
    cfg = TrainConfig(epochs=epochs, batch_size=4, lr=lr, seed=0)
    return ex.run_training(TINY_MODEL, cfg, train, test, tmp_path / name, GAS)


def test_run_training_outputs_and_checkpoint_reproduce_predictions(tmp_path: Path) -> None:
    """Formatos estándar, y el ``model.pt`` recargado reproduce ``U_pred`` bit a bit.

    La inferencia se repite muestra a muestra, como en ``evaluate_model``: en
    float32 la FFT por lotes redondea distinto (~2e-7) que muestra a muestra.
    """
    summary = _run(tmp_path, "r")
    run_dir = tmp_path / "r"
    with np.load(run_dir / "predictions.npz") as pred:
        assert set(pred.files) == {"U_pred", "inference_times"}
        U_pred, times = pred["U_pred"], pred["inference_times"]
    assert U_pred.shape == (4, 3, NX) and times.shape == (4,)
    assert np.all(times > 0)
    assert summary["n_train"] == 8 and len(summary["loss"]) == 3
    assert summary["n_params"] == sum(p.numel() for p in NormalizedFNO1d(TINY_MODEL).parameters())
    json.dumps(summary)  # serializable

    model = NormalizedFNO1d(TINY_MODEL)
    model.load_state_dict(torch.load(run_dir / "model.pt", weights_only=True))
    model.eval()
    U0_test = torch.as_tensor(_dataset(4, seed=2)["U0"], dtype=torch.float32)
    with torch.no_grad():
        again = np.concatenate([model(U0_test[i : i + 1]).numpy() for i in range(4)])
    np.testing.assert_array_equal(again, U_pred)


def test_run_training_is_reproducible(tmp_path: Path) -> None:
    """Misma semilla => misma curva de pérdida y mismas predicciones."""
    a, b = _run(tmp_path, "a"), _run(tmp_path, "b")
    assert a["loss"] == b["loss"]
    with np.load(tmp_path / "a" / "predictions.npz") as pa, np.load(tmp_path / "b" / "predictions.npz") as pb:
        np.testing.assert_array_equal(pa["U_pred"], pb["U_pred"])


def test_training_learns_a_periodic_shift(tmp_path: Path) -> None:
    """La traslación periódica es representable por el FNO: la pérdida baja con claridad.

    Medido: con 120 pasos y lr 1e-2 baja de ~1.0 a ~0.09 (con lr 1e-3, sólo a 0.87).
    """
    summary = _run(tmp_path, "shift", epochs=60, lr=1e-2)
    assert summary["final_loss"] < 0.2 * summary["loss"][0]


# --- E2 ---------------------------------------------------------------------------------

def test_run_e2_subsets_budget_and_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cada run recibe las N primeras muestras (50/50) y el mismo presupuesto de pasos."""
    calls: list[tuple[dict, TrainConfig]] = []

    def fake_run(model_cfg, train_cfg, subset, test, run_dir, gas):  # noqa: ANN001
        calls.append((subset, train_cfg))
        return {"n_train": int(subset["U0"].shape[0])}

    monkeypatch.setattr(ex, "run_training", fake_run)
    train, test = _dataset(40, seed=3), _dataset(4, seed=4)
    base = TrainConfig(batch_size=4)
    result = ex.run_e2(tmp_path, train, test, GAS, sizes=(6, 10, 40), base_train=base, target_steps=30)

    assert list(result["runs"]) == ["n6", "n10", "n40"]
    for (subset, cfg), n in zip(calls, (6, 10, 40)):
        np.testing.assert_array_equal(subset["U0"], train["U0"][:n])
        np.testing.assert_array_equal(subset["UT"], train["UT"][:n])
        fam = train["family"][:n]
        assert abs(np.sum(fam == "riemann") - np.sum(fam == "smooth")) <= 1
        steps = cfg.epochs * math.ceil(n / base.batch_size)
        assert 30 <= steps < 30 + math.ceil(n / base.batch_size)
    assert json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8")) == result
    # Persistencia U_pred = U0: conserva exactamente, pero NO acierta (UT es una traslación de U0).
    baseline = result["baseline_persistence"]["all"]
    assert baseline["cons_rho"]["max"] == 0.0
    l2_by_hand = np.linalg.norm(test["U0"] - test["UT"], axis=(1, 2)) / np.linalg.norm(test["UT"], axis=(1, 2))
    assert baseline["l2_total"]["mean"] == pytest.approx(l2_by_hand.mean(), rel=1e-12)
    assert baseline["l2_total"]["mean"] > 0.1


def test_run_e2_rejects_size_larger_than_train(tmp_path: Path) -> None:
    train, test = _dataset(4), _dataset(2)
    with pytest.raises(ValueError):
        ex.run_e2(tmp_path, train, test, GAS, sizes=(5,))


def test_dataset_helper_is_physical() -> None:
    """Salvaguarda de los datos sintéticos: todas las muestras son físicas."""
    assert is_physical(_dataset(10)["U0"], GAS)
