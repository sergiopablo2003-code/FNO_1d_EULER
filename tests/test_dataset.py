"""Auditoría del dataset real en ``data/`` (criterio de cierre de la Fase 3).

Lee los ``.npz`` generados y aplica los criterios fijados ANTES de ver los
datos (bitácora, Fase 3.4a). Si los archivos no existen (están fuera de Git),
el módulo entero se omite.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.audit import initial_jump_mach, integrity_report, split_consistency
from src.data.generate import SHOCK_JUMP_MIN, shock_sensor
from src.data.ood import OOD_NAMES
from src.state import GasParams

DATA = Path(__file__).resolve().parents[1] / "data"
SPLITS = {"train": "train_256.npz", 256: "test_256.npz", 512: "test_512.npz", 1024: "test_1024.npz"}
FILES = [DATA / f for f in SPLITS.values()] + [DATA / "ood" / f"{n}.npz" for n in OOD_NAMES]
GAS = GasParams()

pytestmark = pytest.mark.skipif(not all(f.exists() for f in FILES),
                                reason="dataset no generado (python run_all.py --stage data)")


def _load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def splits() -> dict:
    return {key: _load(DATA / name) for key, name in SPLITS.items()}


def test_sizes_and_trajectories(splits: dict) -> None:
    assert splits["train"]["U0"].shape == (1000, 3, 256)
    for nx in (256, 512, 1024):
        assert splits[nx]["U0"].shape == (200, 3, nx)
    for key in ("train", 256):                       # U_traj sólo en 256 (E5)
        assert splits[key]["U_traj"].shape[0] == splits[key]["U0"].shape[0]


@pytest.mark.parametrize("key", list(SPLITS))
def test_integrity_nan_positivity_conservation(splits: dict, key: object) -> None:
    rep = integrity_report(splits[key], GAS)
    assert rep["n_nonfinite"] == 0
    assert rep["frac_nonpositive_rho"] == 0.0 and rep["frac_nonpositive_p"] == 0.0
    assert rep["max_conservation_drift"] <= 1e-12


def test_split_consistency(splits: dict) -> None:
    rep = split_consistency(splits["train"], {n: splits[n] for n in (256, 512, 1024)})
    assert rep["seeds_disjoint"] and rep["test_seeds_equal"]
    assert rep["max_alignment_error"] <= 1e-12
    for k, v in rep.items():
        if k.startswith("frac_riemann"):
            assert v == 0.5, k


@pytest.mark.parametrize("key", ["train", 256])
def test_all_smooth_samples_have_a_shock(splits: dict, key: object) -> None:
    d = splits[key]
    sensors = [shock_sensor(d["UT"][i], GAS) for i in np.flatnonzero(d["family"] == "smooth")]
    assert min(sensors) >= SHOCK_JUMP_MIN


def test_initial_shock_strengths_cover_weak_and_strong(splits: dict) -> None:
    d = splits["train"]
    machs = np.concatenate([initial_jump_mach(int(s), GAS)
                            for s in d["seeds"][d["family"] == "riemann"]])
    assert np.mean(machs < 1.5) >= 0.05
    assert np.mean(machs > 2.5) >= 0.05


@pytest.mark.parametrize("name", OOD_NAMES)
def test_ood_cases_present(name: str) -> None:
    d = _load(DATA / "ood" / f"{name}.npz")
    assert d["U0"].shape == d["UT"].shape == (1, 3, 256)
    assert str(d["family"][0]) == name
    rep = integrity_report(d, GAS)
    assert rep["n_nonfinite"] == 0 and rep["frac_nonpositive_p"] == 0.0
    assert rep["frac_nonpositive_rho"] == 0.0
    assert rep["max_conservation_drift"] <= 1e-12   # Sod tiene rho u = 0 en t = 0 (Error 16)
