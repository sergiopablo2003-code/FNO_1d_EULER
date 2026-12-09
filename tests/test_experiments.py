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
import time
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


# --- E3 ---------------------------------------------------------------------------------

def _shock_dataset(n: int) -> dict[str, np.ndarray]:
    """Estados con un choque (franja que avanza contra el gas en reposo) en posiciones distintas."""
    x = (np.arange(NX) + 0.5) / NX
    U = []
    for i in range(n):
        a = 0.1 + 0.05 * i
        inside = (x > a) & (x < a + 0.4)
        U.append(primitive_to_conservative(np.stack([np.where(inside, 1.0, 0.5), np.where(inside, 0.5, -0.5),
                                                     np.where(inside, 2.0, 1.0)]), GAS))
    U0 = np.stack(U)
    return {"U0": U0, "UT": U0.copy(), "family": np.array(["riemann", "smooth"] * (n // 2))}


def _fake_training(calls: list) -> callable:
    """Sustituto de ``run_training``: guarda ``U_pred = UT`` (predicción perfecta) sin entrenar."""
    def fake(model_cfg, train_cfg, train, test, run_dir, gas):  # noqa: ANN001
        calls.append((model_cfg, train_cfg))
        run_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(run_dir / "predictions.npz", U_pred=test["UT"],
                            inference_times=np.ones(len(test["UT"])))
        return {"model_config": ex.asdict(model_cfg), "train_config": ex.asdict(train_cfg),
                "n_train": int(train["U0"].shape[0])}
    return fake


def _reusable_run(tmp_path: Path, train: dict, test: dict, n_modes: int, **overrides) -> tuple[dict, Path]:
    """Run anterior en ``E2/n1000`` cuya predicción es ``UT`` con ``E`` (y por tanto ``p``) un 30 % mayor.

    Con ``u`` y ``rho`` iguales, ``p`` sube un 30 %: en la meseta alta (``p = 2``)
    sobresale ``0.6`` por encima del rango local, y ``Δp = 1`` => sobreoscilación ``0.6``.
    """
    run_dir = tmp_path / "E2" / "n1000"
    run_dir.mkdir(parents=True)
    pred = test["UT"].copy()
    kinetic = 0.5 * pred[:, 1] ** 2 / pred[:, 0]
    pred[:, 2] = kinetic + 1.3 * (pred[:, 2] - kinetic)
    np.savez_compressed(run_dir / "predictions.npz", U_pred=pred, inference_times=np.ones(len(pred)))
    cfg = ex.replace(ex.BASE_TRAIN, epochs=ex.epochs_for_steps(len(train["U0"]), 32, ex.TARGET_STEPS))
    summary = {"model_config": ex.asdict(ex.replace(ex.BASE_MODEL, n_modes=n_modes)),
               "train_config": ex.asdict(cfg), "n_train": len(train["U0"])}
    summary.update(overrides)
    return summary, run_dir


def test_run_e3_trains_missing_modes_and_reuses_the_matching_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Entrena sólo 16 y 64; el run de 32 se reutiliza y sus métricas de Gibbs salen de SUS predicciones."""
    calls: list = []
    monkeypatch.setattr(ex, "run_training", _fake_training(calls))
    train, test = _shock_dataset(4), _shock_dataset(4)
    reused = _reusable_run(tmp_path, train, test, 32)
    result = ex.run_e3(tmp_path / "E3", train, test, GAS, reuse={32: reused})

    assert [c[0].n_modes for c in calls] == [16, 64]
    assert all(c[1].epochs == ex.epochs_for_steps(4, 32, ex.TARGET_STEPS) for c in calls)
    assert list(result["modes"]) == ["modes16", "modes32", "modes64"]
    assert [r["k_c"] for r in result["modes"].values()] == [8, 16, 32]
    assert result["modes"]["modes32"]["reused_from"] == "E2/n1000"
    perfect, reused_g = result["modes"]["modes16"]["gibbs"]["all"], result["modes"]["modes32"]["gibbs"]["all"]
    assert perfect["tv_ratio_p"]["max"] == pytest.approx(1.0) and perfect["overshoot_p"]["max"] == 0.0
    assert reused_g["overshoot_p"]["mean"] == pytest.approx(0.6, rel=1e-9)   # predicciones del run reutilizado
    assert reused_g["overshoot_rho"]["max"] == 0.0 and reused_g["tv_ratio_p"]["mean"] == pytest.approx(1.3)
    truth = result["gibbs_truth_vs_truth"]["all"]
    assert truth["overshoot_rho"]["max"] == 0.0 and truth["tv_ratio_rho"]["mean"] == pytest.approx(1.0)
    assert json.loads((tmp_path / "E3" / "metrics.json").read_text(encoding="utf-8")) == result


@pytest.mark.parametrize("override", [{"n_train": 3}, {"model_config": {"n_modes": 32}},
                                      {"train_config": {"epochs": 1}}])
def test_run_e3_rejects_reuse_with_different_configuration(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: dict) -> None:
    monkeypatch.setattr(ex, "run_training", _fake_training([]))
    train, test = _shock_dataset(4), _shock_dataset(4)
    reused = _reusable_run(tmp_path, train, test, 32, **override)
    with pytest.raises(ValueError):
        ex.run_e3(tmp_path / "E3", train, test, GAS, reuse={32: reused})


def test_run_e3_rejects_reuse_under_wrong_mode_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Un run de ``n_modes = 32`` no puede hacerse pasar por el de 64."""
    monkeypatch.setattr(ex, "run_training", _fake_training([]))
    train, test = _shock_dataset(4), _shock_dataset(4)
    with pytest.raises(ValueError):
        ex.run_e3(tmp_path / "E3", train, test, GAS, reuse={64: _reusable_run(tmp_path, train, test, 32)})


# --- E4 ---------------------------------------------------------------------------------

def _multires(n: int, nxs: tuple[int, ...] = (32, 64, 128)) -> dict[int, dict[str, np.ndarray]]:
    """Las mismas ``n`` funciones suaves muestreadas en varias mallas, alineadas por semilla.

    ``UT`` en cada malla es la traslación periódica de ``U0`` en una longitud fija
    (``0.125``), así que también es la misma función continua en todas las mallas.
    """
    rng = np.random.default_rng(7)
    params = [(rng.integers(1, 4), rng.uniform(0, 2 * np.pi, 3)) for _ in range(n)]
    out = {}
    for nx in nxs:
        def state(shift: float) -> np.ndarray:
            x = (np.arange(nx) + 0.5) / nx - shift
            return np.stack([primitive_to_conservative(np.stack([
                1.0 + 0.3 * np.sin(2 * np.pi * k * x + ph[0]), 0.5 * np.sin(2 * np.pi * k * x + ph[1]),
                1.0 + 0.3 * np.cos(2 * np.pi * k * x + ph[2])]), GAS) for k, ph in params])
        out[nx] = {"U0": state(0.0), "UT": state(0.125), "seeds": np.arange(n),
                   "family": np.array(["riemann", "smooth"] * (n // 2))}
    return out


def test_upsample_repeat_conserves_and_inverts_block_average() -> None:
    U = _dataset(3)["U0"]
    for factor in (1, 2, 4):
        fine = ex.upsample_repeat(U, factor)
        assert fine.shape == (3, 3, NX * factor)
        np.testing.assert_array_equal(fine.reshape(3, 3, NX, factor).mean(-1), U)
        np.testing.assert_allclose(fine.mean(-1), U.mean(-1), rtol=1e-14)   # totales (redondeo de la media)
    np.testing.assert_array_equal(ex.upsample_repeat(U, 1), U)
    with pytest.raises(ValueError):
        ex.upsample_repeat(U, 0)


def test_e4_solver_floor_is_zero_when_truth_does_not_change_and_hand_value_otherwise(
        tmp_path: Path) -> None:
    """Suelo de E4: 0 si la verdad fina es la gruesa repetida; ``||δ||/||UT_fino||`` si se le suma ``δ``."""
    tests = _multires(4, (32, 64))
    tests[64]["UT"] = ex.upsample_repeat(tests[32]["UT"], 2)
    tests[64]["U0"] = ex.upsample_repeat(tests[32]["U0"], 2)
    out = ex.run_e4(tmp_path / "a", {}, tests, GAS, nx_train=32)
    assert out["solver_repeat"]["nx64"]["metrics"]["all"]["l2_total"]["max"] == 0.0

    delta = np.zeros_like(tests[64]["UT"])
    delta[:, 0, ::2] = 1e-2                       # oscilación de rejilla en rho que la malla gruesa no ve
    delta[:, 0, 1::2] = -1e-2
    tests[64]["UT"] = tests[64]["UT"] + delta
    out = ex.run_e4(tmp_path / "b", {}, tests, GAS, nx_train=32)
    hand = np.linalg.norm(delta, axis=(1, 2)) / np.linalg.norm(tests[64]["UT"], axis=(1, 2))
    assert out["solver_repeat"]["nx64"]["metrics"]["all"]["l2_total"]["mean"] == pytest.approx(hand.mean(), rel=1e-12)


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    """Un FNO pequeño entrenado unos pasos en ``Nx = 32`` y guardado en disco."""
    run_dir = tmp_path_factory.mktemp("E3") / "modes8"
    data = _multires(8, (32,))[32]
    summary = ex.run_training(TINY_MODEL, TrainConfig(epochs=5, batch_size=4, lr=1e-2, seed=0),
                              data, data, run_dir, GAS)
    return summary, run_dir


def test_load_trained_model_reproduces_saved_predictions(tiny_run: tuple[dict, Path]) -> None:
    summary, run_dir = tiny_run
    model = ex.load_trained_model(summary, run_dir)
    assert not model.training
    with np.load(run_dir / "predictions.npz") as pred:
        saved = pred["U_pred"]
    U0 = torch.as_tensor(_multires(8, (32,))[32]["U0"], dtype=torch.float32)
    with torch.no_grad():
        again = np.concatenate([model(U0[i : i + 1]).numpy() for i in range(len(U0))])
    np.testing.assert_array_equal(again, saved)


def test_run_e4_outputs_and_consistency(tmp_path: Path, tiny_run: tuple[dict, Path]) -> None:
    """Predicciones y JSON en cada malla; la de entrenamiento coincide con la evaluación original."""
    tests = _multires(8)
    out = ex.run_e4(tmp_path, {"modes8": tiny_run}, tests, GAS, nx_train=32)
    entry = out["runs"]["modes8"]
    assert entry["k_c"] == TINY_MODEL.n_modes // 2 and entry["source"].endswith("/modes8")
    assert list(entry["nx"]) == ["nx32", "nx64", "nx128"]
    assert list(entry["fno_repeat"]) == list(out["solver_repeat"]) == ["nx64", "nx128"]
    for nx in (32, 64, 128):
        with np.load(tmp_path / "modes8" / f"nx{nx}" / "predictions.npz") as pred:
            assert pred["U_pred"].shape == (8, 3, nx) and pred["inference_times"].shape == (8,)
            if nx == 32:
                with np.load(tiny_run[1] / "predictions.npz") as original:
                    np.testing.assert_array_equal(pred["U_pred"], original["U_pred"])
    # fno_repeat: la predicción en 32 repetida, no la evaluación directa en la malla fina.
    with np.load(tmp_path / "modes8" / "nx32" / "predictions.npz") as pred:
        coarse = ex.upsample_repeat(pred["U_pred"], 4)
    hand = np.linalg.norm(coarse - tests[128]["UT"], axis=(1, 2)) / np.linalg.norm(tests[128]["UT"], axis=(1, 2))
    rep = entry["fno_repeat"]["nx128"]["metrics"]["all"]["l2_total"]["mean"]
    assert rep == pytest.approx(hand.mean(), rel=1e-6)
    assert rep != pytest.approx(entry["nx"]["nx128"]["metrics"]["all"]["l2_total"]["mean"], rel=1e-6)
    # Sin choques en estos datos, la sobreoscilación es NaN (NaN != NaN): se compara el JSON serializado.
    loaded = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert json.dumps(loaded, sort_keys=True) == json.dumps(out, sort_keys=True)


def test_run_e4_rejects_misaligned_or_incomplete_tests(tmp_path: Path) -> None:
    tests = _multires(4, (32, 64))
    bad_seeds = {32: tests[32], 64: dict(tests[64], seeds=tests[64]["seeds"][::-1])}
    with pytest.raises(ValueError):
        ex.run_e4(tmp_path, {}, bad_seeds, GAS, nx_train=32)
    with pytest.raises(ValueError):
        ex.run_e4(tmp_path, {}, {64: tests[64]}, GAS, nx_train=32)
    with pytest.raises(ValueError):
        ex.run_e4(tmp_path, {}, {32: tests[32], 48: _multires(4, (48,))[48]}, GAS, nx_train=32)


def test_constant_output_operator_is_discretization_invariant(tmp_path: Path) -> None:
    """Un FNO con todos los pesos a 0 devuelve la media de salida: idéntica en cualquier malla."""
    model = NormalizedFNO1d(TINY_MODEL)
    data = _multires(4)
    model.fit_normalizers(torch.as_tensor(data[32]["U0"], dtype=torch.float32),
                          torch.as_tensor(data[32]["UT"], dtype=torch.float32))
    with torch.no_grad():
        for p in model.fno.parameters():
            p.zero_()
    torch.save(model.state_dict(), tmp_path / "model.pt")
    summary = {"model_config": ex.asdict(TINY_MODEL)}
    out = ex.run_e4(tmp_path / "E4", {"zero": (summary, tmp_path)}, data, GAS, nx_train=32)
    preds = {}
    for nx in (32, 64, 128):
        with np.load(tmp_path / "E4" / "zero" / f"nx{nx}" / "predictions.npz") as p:
            preds[nx] = p["U_pred"]
    mean = model.out_norm.mean.numpy()[0, :, 0]
    for nx, U in preds.items():
        np.testing.assert_allclose(U, np.broadcast_to(mean[None, :, None], U.shape), rtol=1e-6)
    direct, repeat = out["runs"]["zero"]["nx"]["nx128"], out["runs"]["zero"]["fno_repeat"]["nx128"]
    assert direct["metrics"]["all"]["l2_total"]["mean"] == pytest.approx(repeat["metrics"]["all"]["l2_total"]["mean"])


# --- E5 ---------------------------------------------------------------------------------

def _trajectories(n: int, n_snap: int = 10, nx: int = NX) -> np.ndarray:
    """``U_traj`` ``(n, n_snap+1, 3, nx)``: una traslación de una celda por instantánea.

    Cada instantánea es distinta de las demás, así que un índice equivocado se detecta.
    """
    U0 = _dataset(n, seed=11)["U0"][..., :nx]
    traj = np.stack([np.roll(U0, k, axis=-1) for k in range(n_snap + 1)], axis=1)
    return traj


class _RollOneCell(torch.nn.Module):
    """'Modelo' exacto de un paso: traslación periódica de una celda."""

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return torch.roll(u, 1, dims=-1)


def test_trajectory_pairs_indices() -> None:
    traj = _trajectories(3)
    X, Y = ex.trajectory_pairs(traj, 1)
    np.testing.assert_array_equal(X, traj[:, 0])
    np.testing.assert_array_equal(Y, traj[:, 10])
    X, Y = ex.trajectory_pairs(traj, 5)
    assert X.shape == (15, 3, NX)
    np.testing.assert_array_equal(X[:5], traj[0, [0, 2, 4, 6, 8]])    # orden: muestra, después transición
    np.testing.assert_array_equal(Y[:5], traj[0, [2, 4, 6, 8, 10]])
    X, Y = ex.trajectory_pairs(traj, 10)
    np.testing.assert_array_equal(Y.reshape(3, 10, 3, NX)[:, :-1], X.reshape(3, 10, 3, NX)[:, 1:])
    for bad in (0, 3, 4, 20):
        with pytest.raises(ValueError):
            ex.trajectory_pairs(traj, bad)


def test_rollout_applies_the_step_n_times() -> None:
    """Con un paso exacto (traslación de una celda), el estado ``k`` es ``roll(U0, k)``."""
    U0 = _dataset(3)["U0"]
    states, times = ex.rollout(_RollOneCell(), U0, 4)
    assert states.shape == (3, 5, 3, NX) and times.shape == (3,) and np.all(times > 0)
    for k in range(5):
        np.testing.assert_allclose(states[:, k], np.roll(U0, k, axis=-1).astype(np.float32), rtol=0, atol=0)


def test_rollout_matches_successive_forward_calls(tiny_run: tuple[dict, Path]) -> None:
    model = ex.load_trained_model(*tiny_run)
    U0 = _multires(4, (32,))[32]["U0"]
    states, _ = ex.rollout(model, U0, 3)
    with torch.no_grad():
        u = torch.as_tensor(U0[1:2], dtype=torch.float32)
        for _ in range(3):
            u = model(u)
    np.testing.assert_array_equal(states[1, -1], u[0].numpy())


def test_growth_zero_for_exact_rollout_and_hand_value_for_persistence() -> None:
    traj = _trajectories(4)
    test = {"U0": traj[:, 0], "U_traj": traj, "family": np.array(["riemann", "smooth"] * 2)}
    exact = ex._growth(traj[:, [0, 2, 4, 6, 8, 10]], test, 5, GAS)
    assert exact["step"] == [1, 2, 3, 4, 5] and exact["t_fraction"] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert exact["l2_mean"] == [0.0] * 5 and exact["physical"] == [1.0] * 5
    assert max(exact["cons_E_mean"]) < 1e-15

    persistence = np.repeat(traj[:, :1], 3, axis=1)              # n = 2: U0, U0, U0
    grown = ex._growth(persistence, test, 2, GAS)
    for k, snap in ((1, 5), (2, 10)):
        ref = traj[:, snap]
        hand = np.linalg.norm(traj[:, 0] - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))
        assert grown["l2_mean"][k - 1] == pytest.approx(hand.mean(), rel=1e-12)
        assert grown["l2_mean_riemann"][k - 1] == pytest.approx(hand[::2].mean(), rel=1e-12)


def _e5_data() -> tuple[dict, dict]:
    traj_train, traj_test = _trajectories(4), _trajectories(4)[::-1].copy()
    train = {"U0": traj_train[:, 0], "UT": traj_train[:, -1], "U_traj": traj_train}
    test = {"U0": traj_test[:, 0], "UT": traj_test[:, -1], "U_traj": traj_test,
            "family": np.array(["riemann", "smooth"] * 2)}
    return train, test


def test_run_e5_outputs_budget_and_consistency(tmp_path: Path) -> None:
    train, test = _e5_data()
    base = TrainConfig(batch_size=4, lr=1e-3, seed=0)
    out = ex.run_e5(tmp_path, train, test, GAS, steps=(2, 5), model_cfg=TINY_MODEL, base_train=base,
                    target_steps=10)
    assert list(out["runs"]) == ["n2", "n5"]
    for n in (2, 5):
        r = out["runs"][f"n{n}"]
        assert r["n_pairs"] == 4 * n
        steps = r["train_config"]["epochs"] * math.ceil(4 * n / 4)
        assert 10 <= steps < 10 + math.ceil(4 * n / 4)
        assert len(r["growth"]["l2_mean"]) == n
        with np.load(tmp_path / f"n{n}" / "predictions.npz") as pred:
            assert pred["U_rollout"].shape == (4, n + 1, 3, NX)
            np.testing.assert_array_equal(pred["U_rollout"][:, -1], pred["U_pred"])
            np.testing.assert_array_equal(pred["U_rollout"][:, 0], test["U0"].astype(np.float32))
            assert pred["inference_times"].shape == (4,)
        # El L2 en T (frente a UT) y el último punto de la curva (frente a U_traj[-1]) coinciden aquí: UT = U_traj[-1].
        assert r["metrics"]["all"]["l2_total"]["mean"] == pytest.approx(r["growth"]["l2_mean"][-1], rel=1e-9)
    loaded = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert json.dumps(loaded, sort_keys=True) == json.dumps(out, sort_keys=True)


def test_run_e5_includes_direct_model_and_rejects_mismatch(tmp_path: Path) -> None:
    train, test = _e5_data()
    run_dir = tmp_path / "E2" / "n1000"
    run_dir.mkdir(parents=True)
    np.savez_compressed(run_dir / "predictions.npz", U_pred=test["UT"], inference_times=np.ones(4))
    out = ex.run_e5(tmp_path / "E5", train, test, GAS, steps=(), direct=({"n_train": 4}, run_dir))
    n1 = out["runs"]["n1"]
    assert n1["n"] == 1 and n1["reused_from"] == "E2/n1000" and n1["n_train"] == 4
    assert n1["growth"]["l2_mean"] == [0.0] and n1["gibbs"]["all"]["tv_ratio_rho"]["mean"] == pytest.approx(1.0)
    np.savez_compressed(run_dir / "predictions.npz", U_pred=test["UT"][:2], inference_times=np.ones(2))
    with pytest.raises(ValueError):
        ex.run_e5(tmp_path / "E5b", train, test, GAS, steps=(), direct=({"n_train": 4}, run_dir))


# --- E6 ---------------------------------------------------------------------------------

def test_ood_case_report_exact_prediction_and_negative_pressure() -> None:
    case = {"U0": _shock_dataset(2)["U0"][:1], "UT": _shock_dataset(2)["UT"][1:]}
    exact = ex.ood_case_report(case["UT"], case, GAS)
    assert exact["l2_total"] == 0.0 and exact["tv_ratio_p"] == pytest.approx(1.0)
    assert exact["overshoot_p"] == 0.0 and exact["physical"] is True
    assert max(exact[f"cons_{k}"] for k in ("rho", "rho_u", "E")) < 1e-15   # U0 y UT son traslaciones
    bad = case["UT"].copy()
    kinetic = 0.5 * bad[0, 1, 5] ** 2 / bad[0, 0, 5]
    bad[0, 2, 5] = kinetic - 0.1 / (GAS.gamma - 1.0)                       # p = -0.1 en la celda 5
    rep = ex.ood_case_report(bad, case, GAS)
    assert rep["physical"] is False and rep["p_min"] == pytest.approx(-0.1, rel=1e-9)
    json.dumps(rep)


def test_run_e6_primitive_input_references_and_ood(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   tiny_run: tuple[dict, Path]) -> None:
    """El modelo primitivo recibe W(0) (no U(0)) y predice U(T); ε_cons sigue referido a U(0)."""
    from src.state import conservative_to_primitive
    from src.training.trainer import train_model as real_train_model

    seen: list = []

    def spy(model, inputs, targets, cfg):  # noqa: ANN001
        seen.append((np.asarray(inputs), np.asarray(targets)))
        return real_train_model(model, inputs, targets, replace_epochs(cfg))

    def replace_epochs(cfg: TrainConfig) -> TrainConfig:
        return ex.replace(cfg, epochs=1, batch_size=4)

    monkeypatch.setattr(ex, "train_model", spy)
    test = _multires(8, (32,))[32]                 # las predicciones de tiny_run son sobre estos datos
    train = _multires(8, (32,))[32]
    shock = _shock_dataset(2)
    ood = {"sod": {"U0": shock["U0"][:1], "UT": np.roll(shock["U0"][:1], 1, axis=-1)},
           "lax": {"U0": shock["U0"][1:], "UT": np.roll(shock["U0"][1:], 1, axis=-1)}}
    auto = (dict(tiny_run[0], n=2), tiny_run[1])
    out = ex.run_e6(tmp_path, train, test, ood, GAS, base=tiny_run, autoregressive=auto,
                    model_cfg=TINY_MODEL, base_train=TrainConfig(seed=0), target_steps=2)

    (inputs, targets), = seen
    np.testing.assert_allclose(inputs, conservative_to_primitive(train["U0"], GAS))
    np.testing.assert_array_equal(targets, train["UT"])

    with np.load(tmp_path / "primitive" / "predictions.npz") as pred:
        prim_pred = pred["U_pred"]
    from src.evaluation import metrics
    cons_hand = metrics.conservation_error(prim_pred, test["U0"], GAS)[:, 0].mean()
    assert out["inputs"]["primitive"]["metrics"]["all"]["cons_rho"]["mean"] == pytest.approx(cons_hand, rel=1e-12)

    with np.load(tiny_run[1] / "predictions.npz") as pred:
        base_pred = pred["U_pred"]
    l2_hand = metrics.relative_l2_by_variable(base_pred, test["UT"])[:, 0].mean()
    assert out["inputs"]["conservative"]["metrics"]["all"]["l2_total"]["mean"] == pytest.approx(l2_hand, rel=1e-12)

    models = {"persistence", "direct_conservative", "direct_primitive", "autoregressive_n2"}
    assert set(out["ood"]) == {"sod", "lax"} and all(set(v) == models for v in out["ood"].values())
    assert out["ood"]["sod"]["persistence"]["cons_E"] == 0.0
    with np.load(tmp_path / "ood_predictions.npz") as arrays:
        assert set(arrays.files) == {f"{c}__{m}" for c in ("sod", "lax") for m in models}
        manual, _ = ex.rollout(ex.load_trained_model(*tiny_run), ood["lax"]["U0"], 2)
        np.testing.assert_array_equal(arrays["lax__autoregressive_n2"], manual[:, -1])
        prim_model = ex.load_trained_model({"model_config": ex.asdict(TINY_MODEL)}, tmp_path / "primitive")
        with torch.no_grad():
            w0 = torch.as_tensor(conservative_to_primitive(ood["sod"]["U0"], GAS), dtype=torch.float32)
            np.testing.assert_array_equal(arrays["sod__direct_primitive"], prim_model(w0).numpy())
            w_test = torch.as_tensor(conservative_to_primitive(test["U0"], GAS), dtype=torch.float32)
            per_sample = np.concatenate([prim_model(w_test[i : i + 1]).numpy() for i in range(len(w_test))])
    np.testing.assert_array_equal(prim_pred, per_sample)     # predicciones de test hechas con W(0)
    loaded = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert json.dumps(loaded, sort_keys=True) == json.dumps(out, sort_keys=True)


# --- E7 ---------------------------------------------------------------------------------

class _SlowIdentity(torch.nn.Module):
    """'Modelo' de coste fijo: 5 ms por llamada (los tiempos del test no dependen del ruido de la CPU)."""

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        time.sleep(0.005)
        return u


def test_run_e7_costs_and_breakeven(tmp_path: Path, tiny_run: tuple[dict, Path],
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """Solver, detector y modelo de coste fijo (sleep): costes, ahorro y N* coherentes con su definición."""
    from src.evaluation.timing import breakeven

    monkeypatch.setattr(ex, "load_trained_model", lambda summary, run_dir: _SlowIdentity())

    solver_cost = {32: 0.02, 64: 0.04}
    tests = _multires(4, (32, 64))
    calls: list[int] = []

    def solve_fn(U0: np.ndarray, nx: int) -> None:
        time.sleep(solver_cost[nx])

    def detector_fn(seed: int) -> None:
        calls.append(seed)
        time.sleep(0.03)

    summary = dict(tiny_run[0], train_time_s=100.0)
    models = [{"name": "direct", "summary": summary, "run_dir": tiny_run[1], "nx": [32, 64]},
              {"name": "auto3", "summary": summary, "run_dir": tiny_run[1], "n": 3, "nx": [32]}]
    out = ex.run_e7(tmp_path, tests, models, solve_fn, detector_fn, detector_seeds=[5, 6],
                    n_train=10, n_detector_calls=7, n_samples=2, warmup=1, repeats=3)

    assert calls == [5, 6]
    for nx, c in solver_cost.items():
        assert c <= out["solver"][f"nx{nx}"]["mean_s"] < c + 0.03
    d = out["data_cost_s"]
    assert d["literal"] == pytest.approx(10 * out["solver"]["nx32"]["mean_s"], rel=1e-12)
    assert d["real"] == pytest.approx(d["literal"] + 7 * d["detector_per_call_s"], rel=1e-12)
    assert 0.03 <= d["detector_per_call_s"] < 0.06

    direct, auto = out["models"]["direct"]["nx"]["nx32"], out["models"]["auto3"]["nx"]["nx32"]
    assert set(out["models"]["direct"]["nx"]) == {"nx32", "nx64"}
    assert 0.005 <= direct["single_s"] < 0.015 <= auto["single_s"]  # 1 llamada frente a 3 de 5 ms
    assert auto["batch_per_sample_s"] < auto["single_s"]           # el lote reparte el coste entre 4 muestras
    for v, nx in ((direct, 32), (out["models"]["direct"]["nx"]["nx64"], 64)):
        c_sol = out["solver"][f"nx{nx}"]["mean_s"]
        assert v["speedup_single"] == pytest.approx(c_sol / v["single_s"], rel=1e-12)
        assert v["n_star"]["single_real"] == pytest.approx(breakeven(d["real"], 100.0, c_sol, v["single_s"]), rel=1e-12)
        assert v["n_star"]["batch_literal"] == pytest.approx(
            breakeven(d["literal"], 100.0, c_sol, v["batch_per_sample_s"]), rel=1e-12)
        assert v["n_star"]["single_real"] > v["n_star"]["single_literal"]
    assert torch.is_grad_enabled()                                # no deja desactivados los gradientes
    assert json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8")) == out


# --- Apéndice A: FNO de juguete (ecuación del calor) ------------------------------------

TOY_TINY = FNO1dConfig(1, 1, n_modes=8, hidden_channels=8, n_layers=2)
TOY_TINY_TRAIN = TrainConfig(epochs=2, batch_size=8, lr=1e-3, seed=0)


def test_toy_datasets_are_exact_heat_solutions_aligned_across_grids() -> None:
    """Cada modo k se amortigua exactamente por exp(-nu (2 pi k)^2 T); la media se conserva; las mallas coinciden."""
    train, tests = ex.toy_diffusion_datasets(n_train=12, n_test=4)
    a, b = np.fft.rfft(train["U0"][:, 0]), np.fft.rfft(train["UT"][:, 0])
    k = np.arange(1, 17)
    np.testing.assert_allclose(b[:, k] / a[:, k], np.broadcast_to(np.exp(-ex.TOY_NU * (2 * np.pi * k) ** 2 * ex.TOY_T),
                                                                 (12, 16)), rtol=0, atol=1e-12)
    np.testing.assert_allclose(train["UT"].mean(-1), train["U0"].mean(-1), atol=1e-13)
    assert list(tests) == list(ex.TOY_NX_TESTS)
    for nx in ex.TOY_NX_TESTS[1:]:
        step = nx // ex.TOY_NX_TRAIN
        np.testing.assert_allclose(tests[nx]["UT"][..., ::step], tests[ex.TOY_NX_TRAIN]["UT"], atol=1e-13)


@pytest.fixture(scope="module")
def toy_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path, dict]:
    train, tests = ex.toy_diffusion_datasets(n_train=16, n_test=5)
    out = tmp_path_factory.mktemp("toy")
    return ex.run_toy_diffusion(out, train, tests, TOY_TINY, TOY_TINY_TRAIN), out, tests


def test_run_toy_diffusion_saves_consistent_metrics_and_predictions(toy_run: tuple[dict, Path, dict]) -> None:
    res, out, tests = toy_run
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8")) == res
    for nx, d in tests.items():
        v = res["nx"][f"nx{nx}"]
        rel = np.asarray(v["rel_l2"], dtype=np.float32)
        assert rel.shape == (5,)
        assert v["rel_l2_mean"] == pytest.approx(float(rel.mean()), rel=1e-6)
        assert v["rel_l2_std"] == pytest.approx(float(rel.std()), rel=1e-5)
        with np.load(out / f"nx{nx}" / "predictions.npz") as z:
            assert z["U_pred"].shape == d["U0"].shape and z["inference_times"].shape == (5,)
            # Error recalculado a mano con las predicciones guardadas
            num = np.linalg.norm((z["U_pred"] - d["UT"]).reshape(5, -1), axis=1)
            np.testing.assert_allclose(num / np.linalg.norm(d["UT"].reshape(5, -1), axis=1), rel, rtol=1e-4)
    fine = max(res["nx"]["nx256"]["rel_l2_mean"], res["nx"]["nx512"]["rel_l2_mean"])
    assert res["superres_ratio"] == pytest.approx(fine / res["nx"]["nx128"]["rel_l2_mean"], rel=1e-12)
    assert res["nx_train"] == 128 and len(res["loss"]) == TOY_TINY_TRAIN.epochs


def test_run_toy_diffusion_checkpoint_and_seed_reproducibility(tmp_path: Path, toy_run: tuple[dict, Path, dict]) -> None:
    res, out, tests = toy_run
    model = NormalizedFNO1d(TOY_TINY)
    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    model.eval()
    with torch.no_grad(), np.load(out / "nx256" / "predictions.npz") as z:
        for i in range(5):     # muestra a muestra, como evaluate_model (FFT por lotes redondea distinto)
            got = model(torch.as_tensor(tests[256]["U0"][i : i + 1], dtype=torch.float32)).numpy()
            np.testing.assert_array_equal(got, z["U_pred"][i : i + 1])
    train, tests2 = ex.toy_diffusion_datasets(n_train=16, n_test=5)
    again = ex.run_toy_diffusion(tmp_path, train, tests2, TOY_TINY, TOY_TINY_TRAIN)
    assert again["loss"] == res["loss"] and again["nx"] == res["nx"]
