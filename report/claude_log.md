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
