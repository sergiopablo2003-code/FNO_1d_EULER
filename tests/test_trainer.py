"""Tests del entrenador y evaluador (``src/training/trainer.py``).

Con datos de difusión sintéticos en memoria y modelos pequeños, se verifican
la métrica L2 relativa en casos analíticos, la capacidad de sobreajuste, la
reproducibilidad, la ausencia de fuga de información test -> normalizadores
y el formato de salida de la evaluación.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.diffusion import make_diffusion_dataset
from src.models.fno1d import FNO1dConfig, NormalizedFNO1d
from src.training.trainer import TrainConfig, evaluate_model, relative_l2, train_model


def _small_model() -> NormalizedFNO1d:
    torch.manual_seed(0)
    return NormalizedFNO1d(FNO1dConfig(1, 1, n_modes=16, hidden_channels=16, n_layers=2))


@pytest.fixture(scope="module")
def tiny_data() -> dict:
    return make_diffusion_dataset(seed=0, n_samples=8, nx=64)


# --- Métrica ----------------------------------------------------------------

def test_relative_l2_analytic_cases() -> None:
    target = torch.randn(5, 3, 32, generator=torch.Generator().manual_seed(0))
    torch.testing.assert_close(relative_l2(target, target), torch.tensor(0.0))
    torch.testing.assert_close(relative_l2(torch.zeros_like(target), target), torch.tensor(1.0))
    torch.testing.assert_close(relative_l2(2 * target, target), torch.tensor(1.0))
    pred = target + 0.1 * torch.randn_like(target)
    torch.testing.assert_close(relative_l2(7.0 * pred, 7.0 * target), relative_l2(pred, target))


def test_relative_l2_is_per_sample() -> None:
    """La media del lote es la media de los errores individuales, no el error global."""
    target = torch.ones(2, 1, 16)
    target[1] *= 100.0
    pred = target.clone()
    pred[0] = 0.0  # error relativo 1 en la muestra 0 y 0 en la 1
    per_sample = relative_l2(pred, target, reduce=False)
    torch.testing.assert_close(per_sample, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(relative_l2(pred, target), torch.tensor(0.5))


# --- Entrenamiento ---------------------------------------------------------

def test_overfits_tiny_dataset(tiny_data: dict) -> None:
    """Los gradientes atraviesan la normalización: la pérdida cae más de 10 veces."""
    hist = train_model(_small_model(), tiny_data["U0"], tiny_data["UT"],
                       TrainConfig(epochs=150, batch_size=8, lr=3e-3, weight_decay=0.0))
    assert hist["loss"][-1] < hist["loss"][0] / 10
    assert np.all(np.isfinite(hist["loss"]))
    assert hist["train_time_s"] > 0 and hist["n_params"] > 0


def test_training_is_reproducible_with_same_seed(tiny_data: dict) -> None:
    cfg = TrainConfig(epochs=5, batch_size=4, seed=3)
    h1 = train_model(_small_model(), tiny_data["U0"], tiny_data["UT"], cfg)
    h2 = train_model(_small_model(), tiny_data["U0"], tiny_data["UT"], cfg)
    assert h1["loss"] == h2["loss"]


def test_normalizers_use_only_training_data(tiny_data: dict) -> None:
    """Las estadísticas son las del entrenamiento y evaluar sobre el test no las cambia."""
    model = _small_model()
    train_model(model, tiny_data["U0"], tiny_data["UT"], TrainConfig(epochs=1, batch_size=8))
    u0 = tiny_data["U0"].astype(np.float32)
    np.testing.assert_allclose(model.in_norm.mean.numpy().ravel(), [u0.mean()], rtol=1e-5)
    np.testing.assert_allclose(model.in_norm.std.numpy().ravel(), [u0.std(ddof=1)], rtol=1e-4)

    before = {k: v.clone() for k, v in model.state_dict().items()}
    test = make_diffusion_dataset(seed=99, n_samples=4, nx=128)
    evaluate_model(model, 10.0 * test["U0"] + 5.0, test["UT"])
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)


# --- Evaluación -------------------------------------------------------------

def test_evaluate_model_contract_and_independent_metric(tiny_data: dict) -> None:
    model = _small_model()
    train_model(model, tiny_data["U0"], tiny_data["UT"], TrainConfig(epochs=2, batch_size=8))
    test = make_diffusion_dataset(seed=1, n_samples=5, nx=256)  # superresolución
    out = evaluate_model(model, test["U0"], test["UT"])
    assert out["U_pred"].shape == (5, 1, 256)
    assert out["rel_l2"].shape == out["inference_times"].shape == (5,)
    assert np.all(out["inference_times"] > 0)

    diff = (out["U_pred"].astype(np.float64) - test["UT"]).reshape(5, -1)
    ref = test["UT"].reshape(5, -1)
    expected = np.linalg.norm(diff, axis=1) / np.linalg.norm(ref, axis=1)
    np.testing.assert_allclose(out["rel_l2"], expected, rtol=1e-4)
    assert out["rel_l2_mean"] == pytest.approx(expected.mean(), rel=1e-4)
