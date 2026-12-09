"""Tests de los casos fuera de distribución (``src/data/ood.py``).

* Medias de celda exactas: Shu-Osher frente a una cuadratura adaptativa
  independiente y a su integral analítica; Sod y Lax con celdas puras o
  ponderadas por fracción según la malla.
* Validación cruzada de la incrustación periódica de Sod frente al solver
  exacto de Riemann, antes de que las ondas interaccionen, y simetría especular.
* Conservación de los totales periódicos a precisión de máquina y positividad
  tras resolver hasta ``T``.
* Alineación entre resoluciones y formato de salida.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.integrate import quad

from src.data.generate import default_solver_config
from src.data.ood import OOD_NAMES, generate_ood_case, ood_initial_condition
from src.evaluation.solver_verification import exact_cell_averages
from src.solvers.muscl_hllc import solve
from src.state import (
    GasParams,
    Grid,
    SolverConfig,
    conservative_to_primitive,
    primitive_to_conservative,
)

GAS = GasParams()
CFG = default_solver_config()

# Valores de la literatura, escritos aquí de forma independiente del módulo:
# Sod (1978) y Lax (1954) según Toro (2009, tabla 4.1 y sec. 6.4); Shu y Osher (1989).
LITERATURE_RIEMANN = {
    "sod": ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1)),           # (estado izquierdo, derecho)
    "lax": ((0.445, 0.698, 3.528), (0.5, 0.0, 0.571)),
}
SHU_OSHER_LEFT = (3.857143, 2.629369, 10.33333)            # x_orig < -4


@pytest.fixture(scope="module")
def solved_cases() -> dict[str, dict]:
    return {name: generate_ood_case(name, 256, GAS, CFG) for name in OOD_NAMES}


# --- Medias de celda exactas -----------------------------------------------

def _shu_osher_rho(x: float) -> float:
    """Densidad de Shu-Osher en [0, 1) escrita desde la definición original en [-5, 5]."""
    x_orig = 10.0 * x - 5.0
    return SHU_OSHER_LEFT[0] if x_orig < -4.0 else 1.0 + 0.2 * np.sin(5.0 * x_orig)


def test_shu_osher_cell_averages_match_adaptive_quadrature() -> None:
    nx = 256
    U = ood_initial_condition("shu_osher", nx, GAS)
    for j in (0, 24, 25, 26, 100, 255):        # j = 25 contiene el salto en x = 0.1
        ref = quad(_shu_osher_rho, j / nx, (j + 1) / nx, points=[0.1], epsabs=1e-14)[0]
        assert U[0, j] == pytest.approx(ref * nx, rel=1e-12)


def test_shu_osher_totals_match_analytic_integrals() -> None:
    rho_L, u_L, p_L = SHU_OSHER_LEFT
    # int_{0.1}^{1} 0.2 sin(50 x - 25) dx = 0.2/50 [cos(-20) - cos(25)]
    mass = 0.1 * rho_L + 0.9 + 0.2 / 50.0 * (np.cos(-20.0) - np.cos(25.0))
    energy = 0.1 * (p_L / 0.4 + 0.5 * rho_L * u_L**2) + 0.9 * (1.0 / 0.4)
    for nx in (256, 1000):
        U = ood_initial_condition("shu_osher", nx, GAS)
        assert U[0].mean() == pytest.approx(mass, rel=1e-13)
        assert U[1].mean() == pytest.approx(0.1 * rho_L * u_L, rel=1e-13)
        assert U[2].mean() == pytest.approx(energy, rel=1e-13)


@pytest.mark.parametrize("name", ["sod", "lax"])
def test_riemann_ood_plateaus_and_cut_cells(name: str) -> None:
    W_in, W_out = LITERATURE_RIEMANN[name]
    U_in = primitive_to_conservative(np.array(W_in)[:, None], GAS)[:, 0]
    U_out = primitive_to_conservative(np.array(W_out)[:, None], GAS)[:, 0]
    # Nx múltiplo de 4: los saltos caen en aristas y todas las celdas son puras.
    # Tolerancia 1e-12: la media es nx * (F(x_{j+1}) - F(x_j)), y esa diferencia de la
    # primitiva amplifica el redondeo en un factor ~nx (unos 2.2e-16 * 256 * |F| ~ 1e-13).
    U = ood_initial_condition(name, 256, GAS)
    x = (np.arange(256) + 0.5) / 256
    inside = (x > 0.25) & (x < 0.75)
    np.testing.assert_allclose(U[:, inside], np.broadcast_to(U_in[:, None], U[:, inside].shape), rtol=1e-12)
    np.testing.assert_allclose(U[:, ~inside], np.broadcast_to(U_out[:, None], U[:, ~inside].shape), rtol=1e-12)
    # Nx = 250: x = 0.25 cae en la mitad de la celda 62 (62.5 celdas).
    U = ood_initial_condition(name, 250, GAS)
    np.testing.assert_allclose(U[:, 62], 0.5 * (U_in + U_out), rtol=1e-13)


# --- Validación cruzada de la incrustación -----------------------------------

def test_sod_embedding_matches_exact_riemann_before_interaction() -> None:
    """A t = 0.1 las ondas de x = 0.75 no han alcanzado las de x = 0.25 (choque en ~0.14).

    En [0.5, 1) la solución periódica debe ser el problema de Riemann aislado con el
    estado interior a la izquierda de 0.75 (orientación correcta de la incrustación).
    """
    nx, t = 512, 0.1
    grid = Grid(nx)
    W_in, W_out = LITERATURE_RIEMANN["sod"]
    UT = solve(ood_initial_condition("sod", nx, GAS), grid, GAS, SolverConfig(cfl=0.9, t_final=t))
    W_num = conservative_to_primitive(UT, GAS)
    W_ex = exact_cell_averages(W_in, W_out, 0.75, t, grid, GAS)
    region = slice(nx // 2, nx)
    l1 = np.abs(W_num[:, region] - W_ex[:, region]).mean(axis=1)
    assert np.all(l1 < 5e-3), l1


def test_sod_embedding_is_mirror_symmetric() -> None:
    """Datos simétricos respecto a x = 0.5 con u = 0: rho(x) = rho(1-x), u(x) = -u(1-x)."""
    W = conservative_to_primitive(generate_ood_case("sod", 256, GAS, CFG)["UT"][0], GAS)
    np.testing.assert_allclose(W[0], W[0, ::-1], atol=1e-10)
    np.testing.assert_allclose(W[1], -W[1, ::-1], atol=1e-10)
    np.testing.assert_allclose(W[2], W[2, ::-1], atol=1e-10)


# --- Conservación, positividad, alineación y formato ------------------------

@pytest.mark.parametrize("name", OOD_NAMES)
def test_solution_conserves_totals_and_stays_physical(solved_cases: dict, name: str) -> None:
    d = solved_cases[name]
    I0, IT = d["U0"][0].mean(-1), d["UT"][0].mean(-1)
    np.testing.assert_allclose(IT, I0, rtol=0, atol=1e-13 * max(1.0, np.abs(I0).max()))
    W = conservative_to_primitive(d["UT"][0], GAS)
    assert np.all(np.isfinite(W)) and W[0].min() > 0 and W[2].min() > 0


@pytest.mark.parametrize("name", OOD_NAMES)
def test_initial_conditions_aligned_across_resolutions(name: str) -> None:
    fine = ood_initial_condition(name, 1024, GAS)
    coarse = ood_initial_condition(name, 256, GAS)
    np.testing.assert_allclose(fine.reshape(3, 256, 4).mean(-1), coarse, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("name", OOD_NAMES)
def test_ood_case_contract(solved_cases: dict, name: str) -> None:
    d = solved_cases[name]
    assert d["U0"].shape == d["UT"].shape == (1, 3, 256)
    assert list(d["family"]) == [name] and d["solver_times"].shape == (1,)
    assert d["solver_times"][0] > 0
    np.testing.assert_allclose(d["x"], (np.arange(256) + 0.5) / 256)
    meta = json.loads(d["meta"])
    assert meta["case"] == name and meta["T"] == CFG.t_final
    assert meta["wave_interaction_before_T"] is True


def test_unknown_case_raises() -> None:
    with pytest.raises(ValueError):
        ood_initial_condition("blast_wave", 64, GAS)
