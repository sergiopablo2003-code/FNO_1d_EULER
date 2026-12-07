# Bitácora técnica de sesiones con el agente (Claude Code)

Registro cronológico de las tareas realizadas con el agente, cambios producidos,
verificaciones y errores detectados.

---

### [2026-12-05] - Fase 0a: esqueleto del repositorio, entorno y GitHub
- **Prompt / Objetivo:** Preparar la estructura del repositorio según `CLAUDE.md`/`ROADMAP.md` (Fase 0), crear el entorno virtual con Python 3.14, instalar dependencias y `gh`, y conectar con el repositorio público `sergiopablo2003-code/FNO_1d_EULER`. Se decide representar los estados como arrays `numpy` de forma `(..., 3, Nx)` (para la sub-tarea 0b).
- **Cambios producidos:**
  - Carpetas `src/`, `tests/`, `notebooks/`, `results/`, `report/` (con `.gitkeep` donde están vacías).
  - `.gitignore` (excluye `.venv/`, `libs/`, cachés, `results/*`, datasets `*.npz/*.h5`, checkpoints `*.pt`).
  - `pyproject.toml` (dependencias, paquete `src` instalable en modo editable, configuración de `pytest` con `pythonpath = ["."]`).
  - `requirements.txt` con versiones fijadas (`pip freeze`) para reproducibilidad.
  - `run_all.py` (stub del pipeline maestro), `README.md`, `src/__init__.py`, este `report/claude_log.md`.
  - Entorno `.venv` (Python 3.14.7): numpy 2.5.5, scipy 1.18.1, torch 2.15.0+cpu, neuraloperator 2.0.0, h5py 3.16.0, matplotlib 3.11.2, pytest 9.2.0, jupyter. GitHub CLI 2.106.1 vía `winget`. `git init` en rama `main` con remoto `origin`.
- **Verificación / Errores detectados:**
  - **Error 1 (entorno):** la carpeta `libs/` original contenía paquetes compilados para Linux/CPython 3.10 (`*.cpython-310-x86_64-linux-gnu.so`); en Windows `import numpy` fallaba con `ImportError`. Detectado al importar numpy con `PYTHONPATH=libs` e inspeccionar las etiquetas `WHEEL`. Resolución: el usuario eliminó `libs/` y se creó un `.venv` nativo con Python 3.14.
  - Importación de `numpy, scipy, torch, neuralop, h5py, matplotlib, pytest` correcta; `pip install -e ".[dev]"` correcto (`import src` funciona desde fuera del repo); `python run_all.py` ejecuta sin errores.
  - `pytest`: "no tests ran" (esperado, aún no hay tests; llegan en la sub-tarea 0b).

### [2026-12-05] - Fase 0b: contratos de datos y conversiones conservativas <-> primitivas
- **Prompt / Objetivo:** Definir los contratos de datos inmutables (gas, malla, solver, experimento) y las conversiones `U=(rho, rho u, E)` <-> `W=(rho, u, p)` sobre arrays `numpy` de forma `(..., 3, Nx)`. Decisión del investigador: las conversiones NO validan positividad; esa comprobación es explícita con `is_physical`.
- **Cambios producidos:**
  - `src/state.py`: dataclasses `frozen` `GasParams` (gamma>1), `Grid` (`dx`, `x_centers` en (i+1/2)dx), `SolverConfig` (0<CFL<=1, T>0), `ExperimentConfig`; funciones puras `primitive_to_conservative`, `conservative_to_primitive`, `sound_speed`, `is_physical`, `validate_state_shape`.
  - `tests/test_state.py`: 26 tests (estado de Sod analítico E=2.5 y c=sqrt(1.4); estado en movimiento a mano; fluido en reposo E=p/(gamma-1); ida y vuelta W->U->W y U->W->U en lotes 1D/2D/3D; invariancia galileana de la energía interna; escalas extremas rho~1e-8 y 1e8; rechazo de rho<=0, p<=0, NaN, inf; formas inválidas; parámetros no físicos; inmutabilidad).
  - Eliminado `tests/.gitkeep`.
- **Verificación / Errores detectados:** `pytest`: 26 passed en 0.40 s. Criterio de cierre de la Fase 0 cumplido. Durante la revisión se detectó una aserción vacía en `test_grid_geometry` (`x_centers.sum()*0 + dx*nx == L`, trivialmente cierta y sin valor de test); se sustituyó por la comprobación de que las celdas cubren exactamente `[0, L)`.

---

### [2026-12-07] - Fase 1.0: estructura de subpaquetes y reglas de versionado de resultados
- **Prompt / Objetivo:** Adaptar la estructura del repositorio al nuevo `CLAUDE.md` antes de la Fase 1. Decisiones fijadas por el investigador para la Fase 1: (1) versionar `results/figures/`; (2) `muscl_hllc.py` admitirá contornos `periodic` y `transmissive`; (3) orden de convergencia de E1 medido con una onda de entropía suave periódica (Toro solo para comparación cualitativa y error L1); (4) reconstrucción MUSCL en variables primitivas; (5) limitador minmod; (6) velocidades de onda de HLLC con la estimación basada en presión de Toro (PVRS).
- **Cambios producidos:**
  - `src/{solvers,data,models,training,evaluation}/__init__.py`: subpaquetes creados (solo docstring).
  - `.gitignore`: eliminada la regla `results/*` (ahora se versionan `metrics.json` y `results/figures/`; `predictions.npz` sigue excluido por `*.npz`); `data/` pasa a `/data/` (anclada a la raíz).
- **Verificación / Errores detectados:**
  - **Error 2 (`.gitignore`):** la regla `data/` sin anclar también ignoraba `src/data/`, de modo que el subpaquete de generación de datos nunca se habría versionado. Se detectó al revisar el `.gitignore` tras crear `src/data/` y se confirmó con `git check-ignore -v src/data/__init__.py`. Resolución: anclar la regla como `/data/`.
  - `git check-ignore`: `src/data/__init__.py`, `results/E1_*/metrics.json` y `results/figures/*.pdf` se versionan; `data/*.npz`, `data/ood/*.npz` y `results/E*/predictions.npz` quedan ignorados.
  - `pytest`: 26 passed. Se importan los cinco subpaquetes sin errores.

### [2026-12-07] - Fase 1.1a: solver exacto del problema de Riemann
- **Prompt / Objetivo:** Implementar el solver exacto de Toro (cap. 4) para gas ideal en `src/solvers/exact_riemann.py`, que servirá de referencia para E1. Los tests se dejan para la sub-tarea 1.1b.
- **Cambios producidos:** `src/solvers/exact_riemann.py` (numpy puro, reutiliza `GasParams`):
  - `_pressure_function`: `f_K(p)` y su derivada, con rama de choque (Rankine-Hugoniot) y de rarefacción (isentrópica).
  - `_guess_pressure`: estimación PVRS con valor mínimo de 1e-6.
  - `star_state`: Newton-Raphson con criterio relativo de Toro (ec. 4.44); `ValueError` si hay vacío o estados no físicos y `RuntimeError` si no converge.
  - `_side_solution` y `sample`: muestreo vectorizado en `xi=(x-x0)/t` (choque / rarefacción con cabeza, abanico y cola) que devuelve `W (3, Nx)`.
  - `exact_riemann_solution`: función pública; con `t=0` devuelve el dato inicial. La solución es puntual, no promediada en celda.
- **Verificación / Errores detectados:**
  - **Error 3 (signo en el abanico de rarefacción):** la velocidad del abanico se escribió como `2/(g+1)(s c_K + ...)`, pero Toro (ec. 4.56) da `+c_L` en la rama izquierda (`s=-1`) y `-c_R` en la derecha (`s=+1`), es decir, `-s c_K`. Se detectó al releer el código contra las ecuaciones antes de ejecutarlo y se corrigió. La continuidad en la cabeza y la cola del abanico de Sod (abajo) confirma la corrección.
  - Comprobación manual en el intérprete, sin tests todavía: `(p*, u*)` de los tests 1–5 de Toro (tabla 4.3) coinciden con las 5–6 cifras tabuladas. En Sod con `t=0.25`, los únicos saltos aparecen en `x≈0.732` (contacto, `0.5 + u* t`) y `x≈0.938` (choque); el abanico es continuo. Con `-W error` no aparece ningún aviso numérico.
