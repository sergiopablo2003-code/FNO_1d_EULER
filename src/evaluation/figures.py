"""Figuras del informe (PDF vectorial) generadas a partir de ``results/`` y ``src/``.

Módulo común a todos los experimentos: cada E* añade aquí sus funciones de
dibujo. Criterios de estilo (figura impresa, sin interacción):

* Paleta categórica fija en orden (nunca cíclica); la identidad de cada serie se
  codifica también con la forma del marcador (legible en gris / con daltonismo).
* Texto en tinta neutra; rejilla tenue; líneas finas; leyenda si hay >= 2 series.
* Etiquetas en español; anchura pensada para ``\\textwidth`` del informe.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin ventana: reproducible en run_all.py
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluation.solver_verification import TORO_PROBLEMS  # noqa: E402
from src.solvers.exact_riemann import exact_riemann_solution  # noqa: E402
from src.solvers.muscl_hllc import solve  # noqa: E402
from src.state import (  # noqa: E402
    GasParams,
    Grid,
    SolverConfig,
    conservative_to_primitive,
    primitive_to_conservative,
)

SERIES: tuple[str, ...] = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P")
INK, INK_SOFT, GRID = "#191919", "#666666", "#e3e3e3"
TEXT_WIDTH_IN: float = 6.3
PDF_METADATA: dict[str, None] = {"CreationDate": None}  # PDF deterministas (sin diffs en Git)
VAR_LABELS: tuple[str, str, str] = (r"$\rho$", r"$u$", r"$p$")


def apply_style() -> None:
    """Estilo común de matplotlib para todas las figuras del informe."""
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK_SOFT,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.4, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.bbox": "tight",
    })


def plot_toro_profiles(
    problem: str, nx: int, out_path: Path, gas: GasParams = GasParams(), cfl: float = 0.9
) -> None:
    """Paneles ``rho, u, p`` en ``t``: solución exacta (línea) frente a MUSCL-HLLC
    (marcadores, ``nx`` celdas, contornos transmisivos)."""
    W_L, W_R, x0, t = TORO_PROBLEMS[problem]
    grid = Grid(nx)
    W0 = np.where(grid.x_centers < x0, np.array(W_L)[:, None], np.array(W_R)[:, None])
    U = solve(primitive_to_conservative(W0, gas), grid, gas,
              SolverConfig(cfl=cfl, t_final=t), bc="transmissive")
    W_num = conservative_to_primitive(U, gas)
    x_fine = np.linspace(0.0, 1.0, 4001)
    W_ex = exact_riemann_solution(W_L, W_R, x_fine, t, x0, gas)

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.1), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(x_fine, W_ex[i], color=INK, lw=1.0, label="Exacta", zorder=2)
        ax.plot(grid.x_centers, W_num[i], ls="none", marker="o", ms=2.6, mfc="none",
                mew=0.7, color=SERIES[0], label=f"MUSCL-HLLC ($N_x={nx}$)", zorder=3)
        ax.set_xlabel(r"$x$")
        ax.set_title(VAR_LABELS[i], fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))  # banda superior para la leyenda común
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out_path, metadata=PDF_METADATA)
    plt.close(fig)


def plot_e1_convergence(metrics: dict, out_path: Path) -> None:
    """Error L1 de ``rho`` frente a ``N_x`` (log-log): tests 1–5 de Toro y onda de
    entropía suave, con rectas de referencia de pendiente 1 y 2."""
    fig, ax = plt.subplots(figsize=(0.62 * TEXT_WIDTH_IN, 3.0))
    for k, (name, data) in enumerate(metrics["toro"].items()):
        ax.loglog(data["nx"], data["l1"]["rho"], marker=MARKERS[k], ms=4.5,
                  color=SERIES[k], label=f"Toro {name[-1]}")
    s = metrics["smooth"]
    ax.loglog(s["nx"], s["l1_rho"], marker=MARKERS[5], ms=5, color=SERIES[5],
              label="Onda suave")
    for order, nx_ref, err_ref, ls in ((1, metrics["toro"]["test1"]["nx"],
                                        metrics["toro"]["test1"]["l1"]["rho"], "--"),
                                       (2, s["nx"], s["l1_rho"], ":")):
        n = np.asarray(nx_ref, dtype=float)
        ref = 0.5 * err_ref[0] * (n / n[0]) ** (-order)
        ax.loglog(n, ref, ls=ls, color=INK_SOFT, lw=0.9)
        ax.annotate(f"orden {order}", (n[-1], ref[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=INK_SOFT)
    ax.set_xlabel(r"$N_x$")
    ax.set_ylabel(r"Error $L^1$ en $\rho$")
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, metadata=PDF_METADATA)
    plt.close(fig)


def make_e1_figures(metrics: dict, fig_dir: Path) -> list[Path]:
    """Genera las figuras de E1 en ``fig_dir`` y devuelve sus rutas."""
    apply_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [fig_dir / "e1_sod_profiles.pdf", fig_dir / "e1_test3_profiles.pdf",
             fig_dir / "e1_convergence.pdf"]
    plot_toro_profiles("test1", 200, paths[0])
    plot_toro_profiles("test3", 200, paths[1])
    plot_e1_convergence(metrics, paths[2])
    return paths
