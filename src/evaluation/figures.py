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

import matplotlib.pyplot as plt  # backend: lo fija quien importa (Agg en run_all.py)
import numpy as np

from src.evaluation.metrics import relative_l2_by_variable, shock_centers
from src.evaluation.solver_verification import TORO_PROBLEMS
from src.solvers.exact_riemann import exact_riemann_solution
from src.solvers.muscl_hllc import solve
from src.state import (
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
    """Genera las figuras de E1 que usa el informe en ``fig_dir`` y devuelve sus rutas.

    Sólo la convergencia: los perfiles de Sod salieron del informe por espacio
    (Fase R3c). :func:`plot_toro_profiles` sigue disponible para los notebooks.
    """
    apply_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / "e1_convergence.pdf"
    plot_e1_convergence(metrics, path)
    return [path]


# --- E2–E4: figura conjunta del FNO -------------------------------------------------

FAMILY_LABELS: dict[str, str] = {"riemann": "Familia A (Riemann)", "smooth": "Familia B (suave)"}
ZOOM_HALF_WIDTH: float = 0.1


def select_shock_zoom(test: dict[str, np.ndarray], U_pred_base: np.ndarray,
                      gas: GasParams = GasParams()) -> tuple[int, int]:
    """Muestra y choque representativos para el detalle de E3, elegidos sin mirar las figuras.

    Muestra: la de la familia A cuyo error L2 con el modelo base es la mediana
    de su familia. Choque: el de mayor salto de presión de la verdad en esa muestra.

    Returns:
        ``(índice de la muestra, índice de la celda del choque)``.
    """
    riemann = np.flatnonzero(np.asarray(test["family"]) == "riemann")
    l2 = relative_l2_by_variable(U_pred_base[riemann], test["UT"][riemann])[:, 0]
    i = int(riemann[np.argsort(l2)[len(l2) // 2]])
    p = conservative_to_primitive(test["UT"][i], gas)[2]
    centers = shock_centers(test["UT"][i], gas)
    jumps = np.abs(np.roll(p, -1)[centers] - np.roll(p, 1)[centers])
    return i, int(centers[np.argmax(jumps)])


def _log_ticks(ax: plt.Axes, ticks: tuple[float, ...]) -> None:
    """Marcas legibles (0.03, 0.1, ...) en un eje y logarítmico."""
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())


def plot_fno_e2_e4(e2: dict, e4: dict, zoom: dict | None, out_path: Path) -> None:
    """Figura de tres paneles para E2–E4.

    (a) E2: L2 medio frente a ``N`` (log-log) por familia, con la persistencia
    ``U_pred = U0`` como referencia (punteada). (b) E3: ``p`` junto a un choque,
    verdad y predicciones con ``k_c = 8, 16, 32``; si ``zoom`` es ``None``
    (faltan las predicciones, que no se versionan), el panel lo indica. (c) E4:
    L2 medio frente a ``N_x`` por familia: evaluación directa (``k_c = 16``),
    predicción en 256 repetida y suelo del solver repetido.

    Color = familia; estilo de línea = tipo de curva (leyenda común arriba).

    Args:
        e2, e4: ``metrics.json`` de E2 y E4.
        zoom: ``{"dx", "p_true", "p_pred": {k_c: p}}``: distancia al choque y presiones.
    """
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.55))
    fams = ("riemann", "smooth")

    ax = axes[0]
    sizes = [r["n_train"] for r in e2["runs"].values()]
    for k, fam in enumerate(fams):
        l2 = [r["metrics"][fam]["l2_total"]["mean"] for r in e2["runs"].values()]
        ax.loglog(sizes, l2, marker=MARKERS[k], ms=4.5, color=SERIES[k])
        ax.axhline(e2["baseline_persistence"][fam]["l2_total"]["mean"], color=SERIES[k], lw=0.9, ls=":")
    glob = [r["metrics"]["all"]["l2_total"]["mean"] for r in e2["runs"].values()]
    slope = np.polyfit(np.log(sizes), np.log(glob), 1)[0]
    ax.annotate(f"global $\\propto N^{{{slope:.2f}}}$", (0.04, 0.04), xycoords="axes fraction",
                fontsize=7.5, color=INK_SOFT)
    ax.set_xlabel(r"$N$ (muestras de entrenamiento)")
    ax.set_ylabel(r"Error $L^2$ relativo medio")
    ax.set_title("(a) E2: tamaño del conjunto", fontsize=9)
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    _log_ticks(ax, (0.03, 0.1, 0.3, 0.7))

    ax = axes[1]
    if zoom is None:
        ax.text(0.5, 0.5, "predicciones no disponibles\n(python run_all.py --rerun)", ha="center",
                va="center", transform=ax.transAxes, fontsize=7.5, color=INK_SOFT)
    else:
        ax.plot(zoom["dx"], zoom["p_true"], color=INK, lw=1.1, label="Solver")
        for k, (k_c, p) in enumerate(sorted(zoom["p_pred"].items())):
            ax.plot(zoom["dx"], p, color=SERIES[3 + k], lw=1.0, marker=MARKERS[2 + k], ms=2.5,
                    markevery=4, label=f"$k_c={k_c}$")
        ax.set_xlim(zoom["dx"][0], zoom["dx"][-1])
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.45 * (hi - lo))          # banda libre para la leyenda
        ax.legend(loc="upper center", ncol=2, fontsize=7, columnspacing=0.8, handlelength=1.6)
    ax.set_xlabel(r"$x - x_{\mathrm{choque}}$")
    ax.set_ylabel(r"$p$")
    ax.set_title("(b) E3: detalle de un choque", fontsize=9)

    ax = axes[2]
    base = next(r for r in e4["runs"].values() if r["k_c"] == 16)
    nxs = [int(k[2:]) for k in base["nx"]]
    fine = [int(k[2:]) for k in e4["solver_repeat"]]
    for k, fam in enumerate(fams):
        ax.loglog(nxs, [v["metrics"][fam]["l2_total"]["mean"] for v in base["nx"].values()],
                  marker=MARKERS[k], ms=4.5, color=SERIES[k])
        ax.loglog(fine, [v["metrics"][fam]["l2_total"]["mean"] for v in base["fno_repeat"].values()],
                  marker=MARKERS[k], ms=4.5, mfc="none", ls="--", lw=1.0, color=SERIES[k])
        ax.loglog(fine, [v["metrics"][fam]["l2_total"]["mean"] for v in e4["solver_repeat"].values()],
                  marker="x", ms=4, ls=":", lw=1.0, color=SERIES[k])
    ax.set_xticks(nxs, [str(n) for n in nxs])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    _log_ticks(ax, (0.01, 0.03, 0.1, 0.3))
    ax.set_ylim(0.009, 0.35)
    ax.set_xlabel(r"$N_x$ de evaluación")
    ax.set_title("(c) E4: superresolución", fontsize=9)

    gray = INK_SOFT
    handles = [Line2D([], [], color=SERIES[0], marker=MARKERS[0], ms=4.5, label=FAMILY_LABELS["riemann"]),
               Line2D([], [], color=SERIES[1], marker=MARKERS[1], ms=4.5, label=FAMILY_LABELS["smooth"]),
               Line2D([], [], color=gray, ls=":", lw=0.9, label=r"(a) persistencia $U_{\mathrm{pred}}=U_0$"),
               Line2D([], [], color=gray, marker="o", ms=4, label=r"(c) FNO directo ($k_c=16$)"),
               Line2D([], [], color=gray, marker="o", ms=4, mfc="none", ls="--", lw=1.0,
                      label="(c) FNO en 256 repetido"),
               Line2D([], [], color=gray, marker="x", ms=4, ls=":", lw=1.0, label="(c) solver 256 repetido")]
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
    fig.savefig(out_path, metadata=PDF_METADATA)
    plt.close(fig)


def make_fno_e2_e4_figure(e2: dict, e4: dict, test: dict[str, np.ndarray] | None,
                          preds: dict[int, np.ndarray] | None, fig_dir: Path,
                          gas: GasParams = GasParams()) -> Path:
    """Prepara el detalle de E3 (si hay datos y predicciones) y dibuja ``fno_e2_e4.pdf``.

    Args:
        test: ``test_256`` (``UT``, ``family``) o ``None``.
        preds: ``k_c -> U_pred`` de E3 en ``test_256`` o ``None``.
    """
    apply_style()
    fig_dir.mkdir(parents=True, exist_ok=True)
    zoom = None
    if test is not None and preds:
        i, j = select_shock_zoom(test, preds[16], gas)
        nx = test["UT"].shape[-1]
        w = int(round(ZOOM_HALF_WIDTH * nx))
        idx = (np.arange(j - w, j + w + 1)) % nx
        to_p = lambda U: conservative_to_primitive(U, gas)[2][idx]  # noqa: E731
        zoom = {"dx": np.arange(-w, w + 1) / nx, "p_true": to_p(test["UT"][i]),
                "p_pred": {k_c: to_p(U[i]) for k_c, U in preds.items()}, "sample": i}
    path = fig_dir / "fno_e2_e4.pdf"
    plot_fno_e2_e4(e2, e4, zoom, path)
    return path


# --- Apéndice B: resumen del conjunto de datos ----------------------------------------

#: Mach del choque principal de los casos fuera de distribución (auditoría de la Fase 3).
MACH_OOD: dict[str, float] = {"Lax": 1.96, "Shu–Osher": 3.0}


def shock_mach_samples(train: dict[str, np.ndarray],
                       gas: GasParams = GasParams()) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Números de Mach de los choques del conjunto de entrenamiento.

    Returns:
        ``(mach0, machT)``. ``mach0`` son los Mach exactos de los choques que
        nacen de los saltos iniciales de la familia A (``initial_jump_mach``,
        reconstruidos desde la semilla). ``machT`` es ``{"riemann", "smooth"}``
        -> Mach estimados en ``UT`` (``final_shock_mach``).
    """
    from src.data.audit import final_shock_mach, initial_jump_mach   # import local: evita ciclos

    fam = np.asarray(train["family"])
    mach0 = np.concatenate([initial_jump_mach(int(s), gas) for s in train["seeds"][fam == "riemann"]])
    machT = {f: np.concatenate([final_shock_mach(train["UT"][i], gas) for i in np.flatnonzero(fam == f)])
             for f in ("riemann", "smooth")}
    return mach0, machT


def plot_mach_hist(ax: plt.Axes, mach0: np.ndarray, machT: dict[str, np.ndarray]) -> None:
    """Histograma (densidad, escala log) de la intensidad de los choques, con Lax y Shu–Osher marcados."""
    bins = np.linspace(1.0, 7.0, 49)
    ax.hist(mach0, bins=bins, density=True, histtype="stepfilled", alpha=0.25, color=SERIES[0],
            label="A, $t=0$ (exacto)")
    ax.hist(machT["riemann"], bins=bins, density=True, histtype="step", color=SERIES[0], label="A, $t=T$")
    ax.hist(machT["smooth"], bins=bins, density=True, histtype="step", color=SERIES[1], label="B, $t=T$")
    for k, (name, M) in enumerate(MACH_OOD.items()):
        ax.axvline(M, color=INK_SOFT, ls=":" if k == 0 else "--", lw=1)
        ax.text(M + 0.05, 0.93 - 0.08 * k, name, transform=ax.get_xaxis_transform(), fontsize=7, color=INK_SOFT)
    ax.set_xlabel("número de Mach del choque $M$")
    ax.set_ylabel("densidad")
    ax.set_yscale("log")
    ax.legend(fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.72))


def plot_dataset_overview(train: dict[str, np.ndarray], mach0: np.ndarray,
                          machT: dict[str, np.ndarray], out_path: Path,
                          gas: GasParams = GasParams(), close: bool = True) -> plt.Figure:
    """Figura del apéndice B: presión en t = 0 y T de la primera muestra de cada familia, e histograma de Mach.

    Con ``close=False`` la figura queda abierta para mostrarla en un notebook.
    """
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    x = train["x"]
    fam = np.asarray(train["family"])
    for ax, f, tag, color in ((axes[0], "riemann", "(a) familia A", SERIES[0]),
                              (axes[1], "smooth", "(b) familia B", SERIES[1])):
        i = int(np.flatnonzero(fam == f)[0])
        ax.plot(x, conservative_to_primitive(train["U0"][i], gas)[2], color=INK_SOFT, ls="--", lw=1.0,
                label="$t=0$")
        ax.plot(x, conservative_to_primitive(train["UT"][i], gas)[2], color=color, label="$t=T$")
        ax.set_title(tag, fontsize=8)
        ax.set_xlabel("$x$")
    axes[0].set_ylabel("$p$")
    axes[0].legend(fontsize=6)
    plot_mach_hist(axes[2], mach0, machT)
    axes[2].set_title("(c) intensidad de los choques", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, metadata=PDF_METADATA)
    if close:
        plt.close(fig)
    return fig


def make_dataset_overview_figure(train: dict[str, np.ndarray], fig_dir: Path,
                                 gas: GasParams = GasParams()) -> Path:
    """Calcula los Mach y escribe ``fig_dir/dataset_overview.pdf`` (unos 30 s en CPU)."""
    apply_style()
    mach0, machT = shock_mach_samples(train, gas)
    path = fig_dir / "dataset_overview.pdf"
    plot_dataset_overview(train, mach0, machT, path, gas)
    return path


# --- Apéndice A: FNO de juguete (ecuación del calor) ----------------------------------

def plot_toy_superres(tests: dict[int, dict], preds: dict[int, np.ndarray], rel_l2: dict[int, np.ndarray],
                      out_path: Path, close: bool = True) -> plt.Figure:
    """Figura del apéndice A: (a) una muestra mediana predicha en tres mallas; (b) error medio ± desviación.

    Args:
        tests: ``{N_x: dataset}`` del calor (``x``, ``U0``, ``UT``), con la malla
            de entrenamiento como primera clave.
        preds: ``{N_x: U_pred (N, 1, N_x)}``.
        rel_l2: ``{N_x: error L2 relativo por muestra (N,)}``.
        close: ``False`` deja la figura abierta para mostrarla en un notebook.
    """
    nxs = list(tests)
    nx_train, nx_fine = nxs[0], nxs[-1]
    i = int(np.argsort(rel_l2[nx_train])[len(rel_l2[nx_train]) // 2])   # muestra mediana
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})

    ax = axes[0]
    d = tests[nx_fine]
    ax.plot(d["x"], d["U0"][i, 0], color=INK_SOFT, lw=1.0, ls="--", label=r"$u(x,0)$")
    ax.plot(d["x"], d["UT"][i, 0], color=INK, lw=2.2, alpha=0.35, label=r"$u(x,T)$ exacta")
    for j, nx in enumerate(nxs):
        step = max(1, nx // 64)
        ax.plot(tests[nx]["x"][::step], preds[nx][i, 0, ::step], ls="none", marker=MARKERS[j], ms=3.2,
                color=SERIES[j], label=f"FNO, $N_x={nx}$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u$")
    ax.set_title("(a) misma red, tres mallas", fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc="best")

    ax = axes[1]
    means = [float(np.mean(rel_l2[n])) for n in nxs]
    stds = [float(np.std(rel_l2[n])) for n in nxs]
    ax.errorbar(range(len(nxs)), means, yerr=stds, color=SERIES[0], marker=MARKERS[0], capsize=3)
    ax.set_xticks(range(len(nxs)), [f"{n}\n{'(entren.)' if n == nx_train else '(nueva)'}" for n in nxs])
    ax.set_xlabel("$N_x$ de evaluación")
    ax.set_ylabel(r"error $L^2$ relativo")
    ax.set_ylim(0, 2 * max(m + s for m, s in zip(means, stds)))
    ax.set_title(f"(b) error en test ({len(rel_l2[nx_train])} muestras)", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, metadata=PDF_METADATA)
    if close:
        plt.close(fig)
    return fig


def make_toy_figure(metrics: dict, run_dir: Path, tests: dict[int, dict], fig_dir: Path) -> Path:
    """Dibuja ``fig_dir/fno_toy_superres.pdf`` desde lo que guardó ``run_toy_diffusion`` en ``run_dir``."""
    apply_style()
    preds, rel = {}, {}
    for nx in tests:
        with np.load(run_dir / f"nx{nx}" / "predictions.npz") as z:
            preds[nx] = z["U_pred"]
        # float32 como el que devuelve evaluate_model: la media y la desviación salen bit a bit iguales
        rel[nx] = np.asarray(metrics["nx"][f"nx{nx}"]["rel_l2"], dtype=np.float32)
    path = fig_dir / "fno_toy_superres.pdf"
    plot_toy_superres(tests, preds, rel, path)
    return path
