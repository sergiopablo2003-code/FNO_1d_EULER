"""Tests del pipeline de generación del dataset de Euler (``src/data/generate.py``).

Se verifican el sensor de choques en casos analíticos, el detector por
refinamiento con condiciones iniciales construidas con tiempos de rotura
conocidos, la selección de semillas y, en los conjuntos generados, la
conservación de los totales periódicos a precisión de máquina, la positividad,
el formato y la alineación entre resoluciones. Todo con mallas pequeñas y en
memoria.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import src.data.generate as gen
from src.data.initial_conditions import sample_initial_condition
from src.state import GasParams, conservative_to_primitive, primitive_to_conservative

GAS = GasParams()
CFG = gen.default_solver_config()


def _state_from_primitives(rho: np.ndarray, u: np.ndarray, p: np.ndarray) -> np.ndarray:
    return primitive_to_conservative(np.stack([rho, u, p]), GAS)


def _centers(nx: int) -> np.ndarray:
    return (np.arange(nx) + 0.5) / nx


# --- Sensor de choques ------------------------------------------------------

@pytest.mark.parametrize(("sign", "expected"), [(-1.0, 1.0), (1.0, 0.0)])
def test_sensor_on_pressure_steps_counts_only_compression(sign: float, expected: float) -> None:
    """Saltos de p de 1 a 0.5 en x = 0 y x = 0.5, con u = sign * 0.3 sin(4 pi x).

    Con ``sign = -1`` ambos saltos son compresivos (u decrece a través de ellos) y
    el sensor vale ``|0.5 - 1| / 0.5 = 1``. Con ``sign = +1`` ambos son expansivos y
    el sensor vale 0.
    """
    x = _centers(128)
    p = np.where(x < 0.5, 1.0, 0.5)
    U = _state_from_primitives(np.ones_like(x), sign * 0.3 * np.sin(4 * np.pi * x), p)
    assert gen.shock_sensor(U, GAS) == pytest.approx(expected, abs=1e-12)


def test_sensor_is_zero_for_uniform_state_and_without_compression() -> None:
    x = _centers(64)
    assert gen.shock_sensor(_state_from_primitives(1 + 0 * x, 0.3 + 0 * x, 1 + 0 * x), GAS) == 0.0
    p_jump = np.where(x < 0.5, 1.0, 0.2)  # salto de presión con u uniforme: no hay compresión
    assert gen.shock_sensor(_state_from_primitives(1 + 0 * x, 0 * x, p_jump), GAS) == 0.0


def test_sensor_halves_on_refinement_for_smooth_gradient() -> None:
    """Principio del detector: en un perfil suave, el salto en 2 celdas escala con dx."""
    def sensor(nx: int) -> float:
        x = _centers(nx)
        return gen.shock_sensor(_state_from_primitives(
            1 + 0 * x, -0.1 * np.sin(2 * np.pi * x), 1 + 0.2 * np.sin(2 * np.pi * x)), GAS)
    ratio = sensor(512) / sensor(256)
    assert 0.45 < ratio < 0.55


# --- Detector por refinamiento ----------------------------------------------

def _patch_ic(monkeypatch: pytest.MonkeyPatch, u_amp: float, k: int) -> None:
    """Sustituye la condición inicial por rho = p = 1 y u = u_amp sin(2 pi k x)."""
    def fake_ic(seed: int, family: str, nx: int, gas: GasParams | None = None) -> np.ndarray:
        x = _centers(nx)
        return _state_from_primitives(1 + 0 * x, u_amp * np.sin(2 * np.pi * k * x), 1 + 0 * x)
    monkeypatch.setattr(gen, "sample_initial_condition", fake_ic)


def test_detector_finds_shock_in_fast_breaking_wave(monkeypatch: pytest.MonkeyPatch) -> None:
    """u = 0.8 sin(4 pi x): t_b ~ 1/((gamma+1)/2 * 0.8 * 4 pi) ~ 0.08 < T = 0.2."""
    _patch_ic(monkeypatch, 0.8, 2)
    assert gen.has_shock(0, "smooth", GAS, CFG)


def test_detector_rejects_weak_acoustic_wave(monkeypatch: pytest.MonkeyPatch) -> None:
    """u = 0.01 sin(2 pi x): t_b ~ 13 >> T, la solución sigue siendo suave."""
    _patch_ic(monkeypatch, 0.01, 1)
    assert not gen.has_shock(0, "smooth", GAS, CFG)


def test_detector_rejects_steep_but_smooth_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Un gradiente suave pero empinado supera SHOCK_JUMP_MIN y tiene razón ~0.5: no es un choque.

    Se sustituye ``solve`` por la identidad, de modo que el detector ve directamente
    ``p = 1 + 0.9 sin(8 pi x)`` con compresión. Sensor en 256 de unos 0.18 (> 0.1);
    se reduce a la mitad en 512.
    """
    def fake_ic(seed: int, family: str, nx: int, gas: GasParams | None = None) -> np.ndarray:
        x = _centers(nx)
        return _state_from_primitives(1 + 0 * x, -0.1 * np.sin(8 * np.pi * x),
                                      1 + 0.9 * np.sin(8 * np.pi * x))
    monkeypatch.setattr(gen, "sample_initial_condition", fake_ic)
    monkeypatch.setattr(gen, "solve", lambda U0, grid, gas, cfg: U0)
    coarse = gen.shock_sensor(fake_ic(0, "smooth", 256), GAS)
    assert coarse > gen.SHOCK_JUMP_MIN
    assert not gen.has_shock(0, "smooth", GAS, CFG)


# --- Selección de semillas --------------------------------------------------

def test_select_seeds_alternates_families_and_rejects_consistently() -> None:
    seeds, families, stats = gen.select_seeds(6, 0, GAS, CFG)
    assert families == ["riemann", "smooth"] * 3
    assert seeds == sorted(set(seeds))
    for s, f in zip(seeds, families):
        if f == "smooth":
            assert gen.has_shock(s, f, GAS, CFG)
    # Cada semilla saltada antes de una semilla de la familia B es un rechazo.
    skipped = sum(seeds[i] - seeds[i - 1] - 1 for i in range(1, len(seeds)))
    assert stats["smooth_rejected"] == skipped
    assert stats["smooth_tried"] == 3 + stats["smooth_rejected"]


def test_select_seeds_fails_loudly_instead_of_hanging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si el detector no acepta nunca (rangos mal calibrados), error claro y no bucle infinito."""
    calls = []
    monkeypatch.setattr(gen, "has_shock", lambda seed, *a: calls.append(seed) or False)
    with pytest.raises(RuntimeError, match="rechazos seguidos"):
        gen.select_seeds(4, 0, GAS, CFG, max_tries_per_sample=5)
    assert len(calls) == 5


def test_train_and_test_seed_ranges_are_disjoint() -> None:
    assert gen.TEST_SEED_START - gen.TRAIN_SEED_START > 10 * 1000


# --- Conjunto generado ------------------------------------------------------

@pytest.fixture(scope="module")
def small_split() -> dict:
    seeds, families = [0, 1, 2, 3], ["riemann", "smooth", "riemann", "smooth"]
    return gen.generate_split(seeds, families, 64, GAS, CFG, n_steps=4, extra_meta={"tag": "x"})


def test_generated_split_conserves_totals_and_stays_physical(small_split: dict) -> None:
    I0 = small_split["U0"].mean(-1)
    IT = small_split["UT"].mean(-1)
    np.testing.assert_allclose(IT, I0, rtol=0, atol=1e-13 * max(1.0, np.abs(I0).max()))
    W = conservative_to_primitive(small_split["UT"], GAS)
    assert np.all(np.isfinite(small_split["UT"]))
    assert W[:, 0].min() > 0 and W[:, 2].min() > 0
    traj_I = small_split["U_traj"].mean(-1)
    np.testing.assert_allclose(traj_I, np.broadcast_to(I0[:, None], traj_I.shape),
                               rtol=0, atol=1e-13 * max(1.0, np.abs(I0).max()))


def test_generated_split_contract(small_split: dict) -> None:
    d = small_split
    assert d["U0"].shape == d["UT"].shape == (4, 3, 64)
    assert d["U_traj"].shape == (4, 5, 3, 64)
    np.testing.assert_array_equal(d["U_traj"][:, 0], d["U0"])
    rel = np.linalg.norm((d["U_traj"][:, -1] - d["UT"]).reshape(4, -1), axis=1) / \
        np.linalg.norm(d["UT"].reshape(4, -1), axis=1)
    assert rel.max() < 1e-2
    assert list(d["family"]) == ["riemann", "smooth", "riemann", "smooth"]
    np.testing.assert_array_equal(d["seeds"], [0, 1, 2, 3])
    assert np.all(d["solver_times"] > 0)
    np.testing.assert_allclose(d["x"], _centers(64))
    meta = json.loads(d["meta"])
    assert meta["T"] == gen.T_FINAL and meta["gamma"] == GAS.gamma
    assert meta["shock_ratio_min"] == gen.SHOCK_RATIO_MIN and meta["tag"] == "x"


def test_initial_conditions_aligned_across_resolutions() -> None:
    seeds, families = [5, 6], ["riemann", "smooth"]
    coarse = gen.generate_split(seeds, families, 32, GAS, CFG)
    fine = gen.generate_split(seeds, families, 64, GAS, CFG)
    np.testing.assert_allclose(fine["U0"].reshape(2, 3, 32, 2).mean(-1), coarse["U0"], atol=1e-13)
    assert "U_traj" not in coarse


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError):
        gen.generate_split([0, 1], ["riemann"], 32, GAS, CFG)


def test_save_npz_roundtrip_without_pickle(small_split: dict, tmp_path: Path) -> None:
    path = gen.save_npz(tmp_path / "nested" / "dir" / "split.npz", small_split)
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == set(small_split)
        for key, value in small_split.items():
            if key == "meta":
                assert str(z[key]) == value
            else:
                np.testing.assert_array_equal(z[key], value)


def test_seed_defines_initial_condition_used_in_split(small_split: dict) -> None:
    np.testing.assert_array_equal(small_split["U0"][1], sample_initial_condition(1, "smooth", 64))
