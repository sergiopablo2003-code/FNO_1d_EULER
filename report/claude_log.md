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

### [2026-12-07] - Fase 1.1b: tests físicos del solver exacto de Riemann
- **Prompt / Objetivo:** Validar `src/solvers/exact_riemann.py` frente a referencias independientes de la implementación.
- **Cambios producidos:** `tests/test_exact_riemann.py` (39 tests, datos en memoria):
  - `(p*, u*)` frente a la tabla 4.3 de Toro, tests 1–5. La tolerancia es media unidad de la última cifra tabulada; en el test 5 es relativa de 1e-5 porque sus datos son salidas redondeadas de los tests 3–4.
  - Relaciones de cada onda en los 5 tests: en los choques, Rankine-Hugoniot completo con la velocidad S deducida de la masa y el choque localizado exactamente en S; en las rarefacciones, igualdad de entropía `p/rho^gamma` y del invariante de Riemann.
  - Interior del abanico de Sod: entropía y `J+` constantes, característica `u - c = xi`.
  - Contacto: `p` y `u` continuas, `rho` discontinua.
  - Casos límite: estados iguales, rarefacciones simétricas (`u*=0`, `0<p*<p`), vacío, `rho=0`, `p<0`, NaN, `t<0`, `t=0`.
  - Invariancias: autosemejanza, reflexión `(x,u)->(-x,-u)` y Galileo.
  - Positividad y finitud en una malla fina.
- **Desviación del micro-plan aprobado:** el punto 2 (residuo `f_L+f_R+Δu ≈ 0`) se sustituyó por la verificación de Rankine-Hugoniot y de las relaciones isentrópicas onda a onda. Evaluar el residuo exigía reutilizar `_pressure_function` de la propia implementación, y eso viola la regla de no copiar la lógica que se está probando. Las relaciones de onda verifican lo mismo (que `p*` conecta ambos estados) desde la física.
- **Verificación / Errores detectados:** `pytest`: 65 passed (26 de estado + 39 nuevos). Prueba de mutación para confirmar que los tests no son triviales:
  - (a) reintroducir el Error 3 (signo de `c_K` en el abanico) → 1 fallo (`test_sod_rarefaction_fan...`);
  - (b) perturbar la densidad tras el choque un 0.1 % → 4 fallos (Rankine-Hugoniot).
  - Tras las mutaciones, el solver se restauró con `git checkout`.
  - Limitación observada: la mutación (a) solo la detecta un test, porque las invariancias de reflexión y autosemejanza no distinguen errores aplicados de forma simétrica en ambos lados.

### [2026-12-07] - Fase 1.2a: piezas del esquema MUSCL-Hancock + HLLC
- **Prompt / Objetivo:** Implementar las piezas puntuales del esquema FV en `src/solvers/muscl_hllc.py`: flujo físico, limitador minmod sobre primitivas, HLLC con velocidades PVRS y paso CFL. Decisión 7 del investigador: la evolución de medio paso de Hancock (sub-tarea 1.2b) usará la forma híbrida de Toro §14.4 (caras reconstruidas en primitivas → conservativas → `Ū = U ± ½(dt/dx)[F(U^L) − F(U^R)]`).
- **Cambios producidos:** `src/solvers/muscl_hllc.py` (parte 1), funciones puras vectorizadas sobre `(3, M)`:
  - `physical_flux`.
  - `minmod`.
  - `limited_slopes` (entrada con 1 celda fantasma por lado).
  - `_pvrs_wave_speeds` (Toro §10.5.2).
  - `hllc_flux` (Toro, ecs. 10.37–10.39, selección por región con `np.select`).
  - `cfl_time_step` (`ValueError` si `dt` no es finito o no es positivo).
- **Verificación / Errores detectados:** en la revisión se detectó que la función interna `star_flux` no tenía anotaciones de tipo, lo que incumple `CLAUDE.md`; se añadieron. Comprobación manual en el intérprete con `-W error`, a la espera de los tests de la 1.2c:
  - consistencia `|HLLC(W,W) − F(W)| = 1.1e-16` en 50 estados aleatorios;
  - contacto estacionario de Sod resuelto exactamente (`F = [0, 1, 0]`);
  - casos de signo de `minmod` correctos;
  - Godunov de primer orden con HLLC en Sod (N=400, contornos transmisivos): `L1(rho) = 5.9e-3` frente al solver exacto;
  - `cfl_time_step` lanza `ValueError` con un estado que contiene NaN.
  - `pytest`: 65 passed (sin regresiones).

### [2026-12-07] - Fase 1.2b: integrador MUSCL-Hancock + HLLC
- **Prompt / Objetivo:** Completar `src/solvers/muscl_hllc.py` con el paso MUSCL-Hancock (medio paso híbrido, decisión 7), contornos periódicos y transmisivos, integración hasta `T` exacto y trayectorias para E5.
- **Cambios producidos:** `src/solvers/muscl_hllc.py` (parte 2):
  - `_add_ghost_cells`: 2 celdas fantasma, periódicas o transmisivas.
  - `muscl_hancock_step`: minmod en primitivas → caras → medio paso conservativo con diferencias de `F` → HLLC en las N+1 caras → actualización conservativa.
  - `_advance`: el último paso se recorta para caer exactamente en `t1`; comprueba `is_physical` tras cada paso y lanza `RuntimeError` si falla; tope de `MAX_STEPS`.
  - `_check_initial`.
  - `solve` y `solve_trajectory` (devuelve `(n_steps+1, 3, Nx)`).
  - Ampliado el docstring del módulo.
- **Verificación / Errores detectados:** comprobación manual en el intérprete, a la espera de los tests de la 1.2c:
  - Sod transmisivo frente al solver exacto, `L1(rho)`: 5.8e-3, 3.2e-3, 1.8e-3 y 1.06e-3 con N=100, 200, 400 y 800 (orden ≈0.8, el esperado con discontinuidades). Con N=400 baja de 5.9e-3 (Godunov de primer orden, 1.2a) a 1.8e-3.
  - Onda de entropía suave periódica (`u=1`, `p=1`, `T=1`, comparando medias de celda exactas): `L1(rho)` de 8.4e-3 a 5.2e-5 entre N=32 y 512, con órdenes observados 1.76, 1.83, 1.86 y 1.90, que tienden a 2. Es el comportamiento esperado de minmod, que recorta a primer orden en los extremos suaves.
  - Conservación periódica (N=256, `T=0.5`, con choques): `|Δ∫U| / ∫|U|` ≤ 1.6e-16 en `rho`, `rho u` y `E`.
  - **Error 4 (métrica de conservación mal planteada):** la primera comprobación normalizaba por `|∫U0|` y dio un error "relativo" de 1.29 en el momento. No era un fallo del solver: `∫rho u` inicial era ≈ −2e-17, así que el cociente no tenía sentido. Se detectó al ver que masa y energía salían bien y solo fallaba la variable de integral nula. Se resolvió normalizando por `∫|U|`, y así se hará en los tests de la 1.2c.
  - Se corrigió la afirmación del docstring de que `solve_trajectory(...)[-1]` "coincide" con `solve`: difieren hasta 1.5e-2 cerca de los choques, porque los recortes en cada `t_k` cambian la secuencia de pasos. Son iguales solo dentro del error de truncamiento.
  - `pytest`: 65 passed (sin regresiones).

### [2026-12-07] - Fase 1.2c: tests físicos del esquema MUSCL-Hancock + HLLC
- **Prompt / Objetivo:** Validar `src/solvers/muscl_hllc.py` con referencias independientes de la implementación, incluidas las exigencias de `CLAUDE.md` (positividad y conservación periódica a precisión de máquina).
- **Cambios producidos:** `tests/test_muscl_hllc.py` (22 tests, N ≤ 128, datos en memoria):
  1. Conservación de `∫rho`, `∫rho u`, `∫E` (< 1e-14) y positividad en tres datos periódicos: onda suave que forma choque, dos discontinuidades y flujo hipersónico con `p = 1e-3`.
  2. Consistencia de HLLC; contacto estacionario aislado preservado exactamente hasta `T=1`; propiedades TVD de minmod; `limited_slopes` exacto con datos lineales.
  3. Estado constante estacionario (ambos `bc`); invariancia por traslación periódica bit a bit; simetría especular `(x,u)->(-x,-u)` a 1e-13.
  4. Sod frente al solver exacto (L1 < 5e-3 y decreciente de N=100 a 200); orden ≥ 1.7 en la onda de entropía suave con medias de celda analíticas; Toro test 2 casi en vacío con positividad.
  5. `T` alcanzado exactamente (espía sobre `muscl_hancock_step` vía `monkeypatch`); forma y conservación de `solve_trajectory`; `ValueError` con `bc`, `U0`, forma o `n_steps` inválidos; `RuntimeError` con `cfl=5` llamando a `_advance` directamente.
- **Verificación / Errores detectados:**
  - **Error 5 (normalización de la conservación, segunda vez):** la métrica `|Δ∫U| / ∫|U0|`, adoptada tras el Error 4, dio `0/0 = NaN` en los datos con fluido en reposo (`rho u ≡ 0`), y fallaron 2 tests. Se detectó por el `RuntimeWarning: invalid value encountered in divide` de pytest. Resolución: escalas siempre positivas con sentido físico, `∫rho`, `∫rho c` (momento acústico) y `∫E`.
  - `pytest`: 87 passed en 1.7 s.
  - Prueba de mutación del solver, restaurado después con `git checkout`:
    - (a) celdas fantasma transmisivas en modo periódico → 6 fallos;
    - (b) signo invertido en el medio paso de Hancock → 7;
    - (c) minmod cambiado por maxmod → 4;
    - (d) flujo `F*_R` suprimido → 9.
  - Criterio de cierre de los solvers (Fase 1, tareas 1–2) cumplido; queda pendiente E1.

### [2026-12-07] - Fase 1.3a: métricas del experimento E1 (verificación del solver)
- **Prompt / Objetivo:** Calcular los errores L1 y los órdenes de convergencia de MUSCL-HLLC frente a soluciones exactas (tests 1–5 de Toro y onda de entropía suave) y escribir `results/E1_solver_verification/metrics.json`. Decisión 8 del investigador: la referencia de Toro son **medias de celda exactas** (32 subpuntos por celda, promedio en conservativas y conversión a primitivas), no valores puntuales.
- **Cambios producidos:**
  - `src/evaluation/solver_verification.py`: `TORO_PROBLEMS` (tiempos de la tabla 4.1; `x0 = 0.5` en los tests 1–3 y `0.4` en los tests 4–5, elegidos calculando con el solver exacto el rango de velocidades de onda para que ninguna onda llegue al contorno), `l1_errors`, `observed_orders`, `exact_cell_averages`, `toro_errors`, `smooth_convergence` y `run_e1`.
  - `results/E1_solver_verification/metrics.json` (determinista, versionado).
- **Verificación / Errores detectados:** `run_e1` se ejecuta en 12.8 s con `-W error`, sin avisos.
  - Toro, `L1(rho)` con N=100→1600: test 1, 5.2e-3→6.2e-4; test 2, 5.3e-3→1.2e-3; test 3, 1.2e-1→1.7e-2; test 4, 1.2e-1→1.7e-2; test 5, 4.0e-1→6.8e-2.
  - Órdenes observados en `rho`: entre 0.44 y 0.89. Es lo esperado con un limitador TVD: orden ~1 en los choques y ~2/3 en los contactos, que se esparcen. El test 2, casi en vacío, da ~0.55.
  - Onda suave, `L1(rho)` con N=32→1024: 8.4e-3→1.4e-5, con órdenes 1.76, 1.83, 1.86, 1.90 y 1.93, que tienden a 2.
  - Las verificaciones de la lógica de E1 (tests) se escribirán en la sub-tarea 1.5.

### [2026-12-08] - Fase 1.3b: figuras de E1
- **Prompt / Objetivo:** Crear el módulo común de figuras del informe y generar las figuras de E1 en `results/figures/` (PDF vectorial, versionadas).
- **Cambios producidos:**
  - `src/evaluation/figures.py`: `apply_style` (estilo común, paleta categórica fija con marcador distinto por serie, tinta neutra, rejilla tenue), `plot_toro_profiles` (`rho, u, p`, exacta frente a MUSCL-HLLC), `plot_e1_convergence` (log-log del error L1 en `rho`, con rectas de orden 1 y 2) y `make_e1_figures`.
  - `results/figures/e1_sod_profiles.pdf`, `e1_test3_profiles.pdf` y `e1_convergence.pdf`.
- **Verificación / Errores detectados:**
  - Se revisaron visualmente las figuras (PNG de revisión fuera del repositorio). **Defecto de composición:** con `legend(loc="best")` la leyenda tapaba el contacto en Sod y el pico de densidad en el test 3, y se salía del panel. Resolución: leyenda común en una banda sobre los paneles (`fig.legend` + `tight_layout(rect=...)`).
  - El validador de paleta de la guía de visualización no pudo ejecutarse porque Node.js no está instalado. Se usó la paleta de referencia documentada como validada para pares adyacentes (gráficas de líneas). Los avisos de contraste de los colores claros se compensan con marcador distinto por serie y leyenda, y los valores numéricos están en `metrics.json`.
  - Las figuras muestran el comportamiento físico esperado: el contacto de Sod se resuelve en ~4–5 celdas y el choque en ~2. En el test 3, la capa de densidad (`rho≈6`, anchura ~0.02) no se alcanza con N=200 por la difusión numérica, lo que explica su mayor error L1.
  - `pytest`: 87 passed.

### [2026-12-08] - Fase 1.4: integración de E1 en `run_all.py`
- **Prompt / Objetivo:** Añadir la etapa E1 al script maestro. Por defecto lee el `metrics.json` versionado (y lo calcula solo si falta) y siempre regenera las figuras; con `--rerun` recalcula las métricas.
- **Cambios producidos:**
  - `run_all.py`: `argparse` con `--rerun`, `_load_or_run` y `stage_e1`, que solo llama a `src/`.
  - `src/evaluation/figures.py` (fuera del micro-plan, una línea en dos llamadas): `savefig(..., metadata={"CreationDate": None})`.
  - Las tres figuras de E1 se regeneran sin fecha.
- **Verificación / Errores detectados:**
  - `pytest`: 87 passed. `python run_all.py` (lectura y figuras) y `python run_all.py --rerun` (16.6 s) se ejecutan sin errores. `metrics.json` sale idéntico byte a byte tras `--rerun` (`cmp`), así que es determinista.
  - **Error 6 (PDF no reproducibles):** tras ejecutar `run_all.py`, Git marcaba los tres PDF como modificados aunque su contenido era el mismo. `cmp -l` frente a la versión de HEAD mostró que la única diferencia era el campo `CreationDate` que matplotlib incrusta. Cada ejecución del pipeline habría generado cambios espurios en Git. Resolución: suprimir esa fecha de los metadatos. Comprobado que dos ejecuciones consecutivas dan PDF idénticos (`md5sum -c`).
  - Detectado en la revisión: la anotación `run: callable` no era un tipo válido; se sustituyó por `Callable[[], dict]`.

### [2026-12-08] - Fase 1.5: tests de la lógica de medición de E1
- **Prompt / Objetivo:** Verificar las herramientas de medida de E1 (orden observado, norma L1, medias de celda exactas, configuración de Toro y contrato de `metrics.json`) sin volver a probar el solver.
- **Cambios producidos:** `tests/test_solver_verification.py` (20 tests):
  - `observed_orders` recupera `q ∈ {1, 2, 2/3}` en mallas no diádicas y en arrays `(K, 3)`.
  - Propiedades de norma de `l1_errors` (identidad, simetría, desigualdad triangular) e independencia de la resolución con un desfase constante.
  - Medias de celda con `t=0`: mezcla 1/4–3/4 exacta en la celda cortada.
  - **Ley integral de conservación** `∫U(t) = ∫U(0) − t[F(U_R) − F(U_L)]` en los 5 tests de Toro, con tolerancia igual a la cota del punto medio en las discontinuidades.
  - Convergencia de la cuadratura con `n_sub`.
  - Ninguna onda llega al contorno.
  - `run_e1` en miniatura: estructura, determinismo byte a byte y monotonía.
- **Verificación / Errores detectados:**
  - **Error 7 (dos tests mal diseñados):**
    - (a) Exigí `max|Δ| < 1e-2` a la cuadratura con `n_sub=128`. Con una discontinuidad dentro de la celda, el punto medio converge solo como O(1/n_sub) (0.059 → 0.029 → 0.0037). Se sustituyó por decrecimiento monótono en L1.
    - (b) Exigí que el error decreciera de N=50 a 100 en las tres variables. En el test 5 de Toro el error en `u` sube (0.147 → 0.155) porque su choque izquierdo es casi estacionario y genera oscilaciones post-choque, un fenómeno conocido de los choques lentos; `rho` y `p` sí decrecen. La monotonía se exige solo a `rho` y `p`, con el motivo documentado en el test.
    - Ambos se detectaron al ejecutar pytest y diagnosticar los valores en el intérprete.
  - **Hallazgo:** la referencia con `n_sub=32` tiene un sesgo de cuadratura O(dx/n_sub) en las celdas con discontinuidad. Se cuantificó frente a `n_sub=2048` con N=1600: < 1 % del error medido en todos los casos salvo `u` en el test 5 (3.4 %). No altera las conclusiones de E1 y se mantiene `n_sub=32`.
  - `pytest`: 107 passed en 2.4 s.
  - Prueba de mutación de `solver_verification.py`, restaurado después con `git checkout`:
    - (a) L1 sin valor absoluto → 6 fallos;
    - (b) promedio en primitivas en lugar de conservativas → 5;
    - (c) cuadratura de extremo izquierdo en lugar de punto medio → 1.

### [2026-12-08] - Fase 1.6: notebook 01 (solvers de referencia paso a paso)
- **Prompt / Objetivo:** Explicar celda a celda, sobre Sod, el solver exacto y MUSCL-Hancock + HLLC. Decisión 9 del investigador: guardar el notebook con las salidas ejecutadas.
- **Cambios producidos:**
  - `notebooks/01_solvers_fv_juguete.ipynb` (468 KB, 5 figuras): (1) ecuaciones de Euler y conversiones de `state.py`; (2) `p*` y `u*` de Sod frente a la tabla de Toro, diagrama x–t de las ondas y perfiles exactos; (3) minmod sobre un escalón y flujo HLLC en una cara; (4) Sod con N = 100, 200 y 400 frente a la solución exacta (zoom en contacto y choque); (5) deriva de las integrales conservadas con `solve_trajectory`; (6) tabla de convergencia leída de `metrics.json` y test 3.
  - Generado con un script de `nbformat` fuera del repositorio y ejecutado con `nbconvert --execute`.
  - Eliminado `notebooks/.gitkeep`.
- **Verificación / Errores detectados:**
  - **Error 8 (figuras invisibles en el notebook):** la primera ejecución no mostraba ninguna figura (21 KB, sin salidas `image/png`). Causa: `src/evaluation/figures.py` llama a `matplotlib.use("Agg")` al importarse y desactiva el backend inline. Se detectó al inspeccionar las salidas con `nbformat`. Resolución local: `%matplotlib inline` tras los imports. **Pendiente de decisión:** mover `matplotlib.use("Agg")` de `figures.py` a `run_all.py` para que no afecte a futuros notebooks.
  - En la revisión visual se corrigió la figura de conservación: las derivas exactamente nulas, recortadas a 1e-18 y unidas con líneas, parecían una oscilación. Ahora se dibujan solo marcadores, con una nota en el título.
  - Se añadió una explicación de que la estimación PVRS da `S_R = 2.33` frente a 1.75 del choque exacto: es una cota superior, como necesita HLLC, no un error.
  - Resultados del notebook: `p*` y `u*` coinciden con Toro con 5 cifras; deriva conservativa máxima de 2.2e-16 con choques formados; ninguna celda con error.
  - `pytest`: 107 passed.

### [2026-12-08] - Fase 1.6b: backend de matplotlib fijado solo en `run_all.py`
- **Prompt / Objetivo:** Arreglo de raíz del Error 8: que importar `src/evaluation/figures.py` no cambie el backend de matplotlib (rompía las figuras inline de los notebooks).
- **Cambios producidos:** se elimina `matplotlib.use("Agg")` de `src/evaluation/figures.py` y se pasa a `run_all.py`, antes de importar las figuras.
- **Verificación / Errores detectados:** `pytest`: 107 passed. `python run_all.py` regenera PDF idénticos byte a byte (Git no detecta cambios). Tras `import src.evaluation.figures` el backend sigue siendo el de partida (`tkagg`).

### [2026-12-08] - Fase 1.7a: plantilla del informe, introducción y ecuaciones de Euler
- **Prompt / Objetivo:** Crear `report/informe.tex` con portada (UPM, Máster en Ciencia y Tecnología Nuclear, Métodos Numéricos Avanzados, Sergio Pablo Acuña), índice navegable, introducción y sección del modelo físico, más el esqueleto del resto. Título aprobado por el investigador: *"Operadores Neuronales de Fourier para las ecuaciones de Euler 1D: aprendizaje de soluciones con choques"*.
- **Cambios producidos:**
  - `report/informe.tex`:
    - Preámbulo: `babel` en español, `hyperref`, `booktabs`, `siunitx`; las figuras se leen de `results/figures/`.
    - Portada; índice con numeración romana; el cuerpo empieza en la página arábiga 1 para que el límite de 10 páginas se lea directamente.
    - §1 Introducción (motivación nuclear, operadores neuronales, FNO, dificultades con choques, objetivo y tabla de experimentos E1–E7, tomada del enunciado).
    - §2 Ecuaciones de Euler 1D (forma conservativa y cierre, adimensionalización, hiperbolicidad y familias de ondas, soluciones débiles y Rankine-Hugoniot, problema de Riemann, dominio periódico y `ε_cons`).
    - §3, E1–E7 y conclusiones como esqueleto; Apéndice A (FNO) como esqueleto; bibliografía con `thebibliography` (Toro, Sod, Li et al., Kovachki et al.).
  - `report/informe.pdf` (7 páginas, versionado).
  - `.gitignore`: auxiliares de LaTeX.
- **Verificación / Errores detectados:**
  - Compila con `pdflatex` (MiKTeX) en dos pasadas, sin referencias sin resolver. Se revisaron visualmente las páginas renderizadas.
  - Detectado en el log: la tabla de experimentos se salía 30.8 pt del margen (`Overfull \hbox`); se redujo la columna de 6.2 a 5.0 cm y quedaron 0 avisos.
  - **Error 9 (PDF de LaTeX no reproducible, análogo al Error 6):** dos compilaciones del mismo `.tex` daban PDF con distinto MD5, porque pdfTeX incrusta la fecha y un ID aleatorio. Resolución: `\pdfinfoomitdate=1`, `\pdftrailerid{}` y `\pdfsuppressptexinfo=-1`. Verificado: MD5 idéntico entre compilaciones. Un primer intento con `sed` no llegó a aplicarse; se detectó porque el PDF seguía cambiando y se rehízo con el editor.
  - **Notas para fases posteriores:**
    - §1–2 ocupan ≈ 2.2 páginas frente a las ≈ 1.5 previstas; habrá que condensarlas en la Fase 5 si E2–E7 lo requieren.
    - La definición de `ε_cons` del enunciado (ec. 5 del informe) divide por `|∫q(x,0)|`, que puede ser ≈ 0 para `q = rho u` con datos periódicos (Errores 4–5). Hay que decidir la normalización antes de la Fase 4.

### [2026-12-08] - Fase 1.7b: secciones de solvers (§3) y E1 (§4) del informe
- **Prompt / Objetivo:** Redactar en `report/informe.tex` la descripción de los solvers de referencia y la sección completa de E1 (objetivo, montaje, resultados, discusión y conclusión).
- **Cambios producidos:**
  - `report/informe.tex`:
    - §3.1 solver exacto (Newton + PVRS, muestreo, vacío).
    - §3.2 MUSCL-Hancock + HLLC (forma conservativa, minmod en primitivas, medio paso híbrido, HLLC-PVRS, CFL, contornos).
    - §3.3 verificación por tests y mutación.
    - §4 E1: tabla de los problemas de Toro con el error L1 en N=1600 y el orden medio por variable; figuras `e1_sod_profiles` y `e1_convergence`; discusión y consecuencia para el FNO.
  - `report/informe.pdf` (cuerpo: páginas 1–5, E1 termina en la página 5).
- **Verificación / Errores detectados:**
  - Los números de la tabla y del texto se extrajeron por script de `metrics.json`, no se copiaron de la conversación.
  - Hallazgo para la discusión: el orden observado en `u` y `p` es ≈ 1 y en `rho` es 0.55–0.77. Se explica porque `u` y `p` son continuas a través del contacto y `rho` no.
  - La tabla de Toro desbordaba el margen 160 pt; se compactó (`\footnotesize`, `\tabcolsep` de 2.5 pt, estados del test 5 redondeados en la tabla con nota) hasta 0 avisos. Dos intentos de edición por script (Python con escapes `\b` y `sed` con `\setlength`) no se aplicaron. Se detectó porque el aviso `Overfull` persistía, y se rehicieron con el editor.
  - **Error 10 (explicación física incorrecta en el borrador):** la primera redacción atribuía el bajo orden del test 2 a que "la baja densidad amplifica el error relativo", pero E1 mide error L1 absoluto. Se detectó al releer el texto contra la métrica definida en el propio montaje. Se corrigió con el argumento correcto: en la región casi vacía, `u = rho u / rho` está mal condicionada, lo que cuadra con que el peor orden sea el de `u` (0.62). También se unificó la anchura del contacto (4–6 celdas).
  - Compila sin avisos (`Overfull`/referencias); PDF reproducible (MD5 idéntico entre compilaciones); páginas revisadas visualmente.

### [2026-12-08] - Fase 1.8: cierre de la Fase 1 y pull request
- **Prompt / Objetivo:** Cerrar formalmente la Fase 1 en el ROADMAP y abrir la pull request de `feat/solver_riemann` hacia `main` (sin fusionarla).
- **Cambios producidos:**
  - `ROADMAP.md`: Fase 1 marcada `[COMPLETADA]`; el criterio de cierre nombra los tres archivos de tests reales en lugar de `tests/test_solvers.py`; añadida a la Fase 4 la decisión pendiente sobre la normalización de `ε_cons(rho u)`.
- **Verificación / Errores detectados:**
  - `pytest`: 107 passed.
  - Criterios de cierre de la Fase 1 cumplidos: tests de los solvers en verde, conservación periódica ≤ 2.2e-16 y sección E1 redactada.
  - Errores documentados en la bitácora hasta ahora: 10.

### [2026-12-08] - Fase 2.1a: generador analítico de difusión 1D periódica
- **Prompt / Objetivo:** Implementar el generador de datos exactos para el problema de juguete del FNO (ecuación del calor periódica), antes de los tests (2.1b). Decisiones aprobadas: el generador va en `src/data/` y no en `fno1d.py`; `nu = 0.01`, `T = 0.1`, `k_max = 16`, `decay = 1.5`; pérdida L² relativa en la 2.2b.
- **Cambios producidos:**
  - `src/data/diffusion.py` (nuevo), funciones puras en NumPy:
    - `sample_fourier_coefficients`: condiciones iniciales reales de banda limitada, con `|c_k| ~ (1+k)^(-decay)` y `c_0` real.
    - `evaluate_on_grid`: evaluación exacta en `x_j = j/nx`; rechaza `nx <= 2 k_max` (aliasing).
    - `heat_propagator`: aplica `exp(-nu (2 pi k)^2 t)` a cada modo.
    - `make_diffusion_dataset`: devuelve las claves `U0`, `UT` `(N, 1, nx)`, `x` y `meta` (JSON).
  - La verdad terreno se guarda como coeficientes, así que es exacta en cualquier malla y está alineada por semilla entre resoluciones.
- **Verificación / Errores detectados:**
  - Comprobación rápida, sin tests formales (van en la 2.1b):
    - Los datasets con `nx = 128` y `nx = 512` submuestreado coinciden con un error de 1.8e-15.
    - `rfft/nx` recupera `c_k` con un error de 1.1e-16.
    - La media se conserva con un error de 8.9e-16.
  - `pytest`: 107 passed (sin regresiones).
  - Observación para la 2.3: el modo medio `c_0` (varianza 1) domina la norma. La razón `||u(T)||/||u(0)||` es 0.92 con el modo medio y 0.84 sin él. Una parte del error L² relativo la explica la identidad sobre `c_0`; conviene tenerlo en cuenta al interpretar los errores del notebook 02.

### [2026-12-08] - Fase 2.1b: tests físicos del generador de difusión
- **Prompt / Objetivo:** Escribir los tests del generador `src/data/diffusion.py` a partir de la especificación de la ecuación del calor periódica. El usuario pide además que el `fno1d` de la 2.2a se diseñe para reutilizarlo en Euler (E2–E7). Se hará configurable en canales y modos, y la normalización por canal se propondrá en el micro-plan de la 2.2a.
- **Cambios producidos:**
  - `tests/test_diffusion.py` (nuevo, 15 tests), todos con datos en memoria:
    - solución analítica de un solo modo (`m = 0, 1, 5, 16`);
    - validación cruzada frente a una integración RK4 pseudoespectral independiente (1000 pasos);
    - conservación de la media a 1e-14;
    - norma L² y energía modal no crecientes;
    - semigrupo `S(t2)S(t1) = S(t1+t2)` y límites identidad (`nu = 0`, `t = 0`);
    - límite `t → ∞` igual a `c_0`;
    - alineación por semilla entre 128, 256 y 512;
    - espectro de banda limitada y `c_0` real;
    - errores por aliasing y parámetros inválidos;
    - contrato del dataset.
- **Verificación / Errores detectados:**
  - `pytest`: 122 passed (107 anteriores + 15 nuevos).
  - Test de mutación: se metieron 5 fallos en el generador, uno cada vez, y todos los detectó al menos un test:
    - `(pi k)^2` en lugar de `(2 pi k)^2`: 5 tests fallan;
    - sin el factor 2 de la serie real: 4 fallan;
    - `nu/2`: 4 fallan;
    - `c_0` complejo: 1 falla;
    - condición de aliasing `<` en lugar de `<=`: 1 falla.

    El archivo original se restauró después de cada mutación.

### [2026-12-08] - Fase 2.2a: FNO 1D normalizado, común a todo el proyecto
- **Prompt / Objetivo:** Crear el envoltorio del FNO 1D, reutilizable para la difusión (`C = 1`) y para Euler (E2–E7, `C = 3`). La normalización va dentro del módulo (opción A, aprobada).
- **Cambios producidos:**
  - `src/models/fno1d.py` (nuevo):
    - `FNO1dConfig` (inmutable): canales, `n_modes`, anchura y número de capas.
    - `build_fno1d`: `neuralop.models.FNO` con embedding `grid` en `[0,1)` y sin relleno de dominio (el problema es periódico).
    - `ChannelNormalizer`: `mean` y `std` de forma `(1, C, 1)` como `buffers`. No se entrenan, pero se guardan en el `state_dict` y siguen a `.to(device)`. Tiene un `std` mínimo `eps = 1e-6` y lanza excepción si se usa sin `fit`.
    - `NormalizedFNO1d`: hace encode, FNO y decode, con normalizadores separados para la entrada y la salida. Entrada y salida en unidades físicas, para cualquier `Nx`. `forward_normalized` expone la salida normalizada, para la pérdida.
- **Verificación / Errores detectados:**
  - Se comprobó que el `grid` de `neuraloperator` 2.0 genera `x_j = j/Nx`, la misma malla que el generador de la 2.1a.
  - Comprobación rápida:
    - normalización: media 2e-9 y desviación 1.0 tras `encode`; el recorrido `encode`/`decode` tiene un error de 2.4e-7 (float32);
    - formas correctas con `Nx` de 128, 512 y 1024, y con `C` de 1 y 3;
    - las estadísticas están en el `state_dict` y no figuran entre los parámetros entrenables;
    - el modelo de difusión tiene 198 209 parámetros.
  - `pytest`: 122 passed. Los tests del modelo se escriben en la 2.2c, después del entrenador (2.2b).

### [2026-12-08] - Fase 2.2b: entrenador y evaluador del FNO normalizado
- **Prompt / Objetivo:** Crear un entrenador mínimo y reutilizable para la difusión y para E2–E7. La pérdida se calcula en el espacio normalizado (opción A, aprobada) y la evaluación en unidades físicas.
- **Cambios producidos:**
  - `src/training/trainer.py` (nuevo):
    - `TrainConfig`: Adam, `CosineAnnealingLR`, semilla y dispositivo.
    - `relative_l2`: error L² relativo por muestra, sobre canales y malla, escrito a mano para que sea auditable.
    - `train_model`: ajusta los normalizadores sólo con los datos de entrenamiento y entrena con la pérdida en el espacio normalizado. Devuelve el historial por época, `train_time_s` (para E7) y `n_params`.
    - `evaluate_model`: inferencia muestra a muestra en unidades físicas. Devuelve `U_pred`, `rel_l2` por muestra con su media y desviación, e `inference_times`, como en `predictions.npz`. Sincroniza CUDA antes de medir tiempos en GPU.
- **Verificación / Errores detectados:**
  - Entrenamiento de prueba en CPU: 200 muestras, `Nx = 128`, 30 épocas, `hidden = 32`, `n_modes = 16`, unos 11 s.
    - La pérdida baja de 1.00 a 0.052.
    - Error L² relativo físico en test: 0.0625 con `Nx` = 128, 256 y 512. Hay superresolución estable sin reentrenar, pero sin ajustar el modelo.
    - Inferencia: unos 5 ms por muestra.
  - `pytest`: 122 passed. Los tests del modelo y del entrenador se escriben en la 2.2c.

### [2026-12-08] - Fase 2.2c: tests del FNO normalizado y del entrenador
- **Prompt / Objetivo:** Escribir los tests de `src/models/fno1d.py` y de `src/training/trainer.py`, y corregir el fallo de los checkpoints que detectaron (arreglo aprobado por el usuario).
- **Cambios producidos:**
  - `tests/test_fno1d.py` (nuevo, 9 tests):
    - el normalizador estandariza canales de escalas muy distintas y es invertible;
    - un canal constante usa el `σ` mínimo sin producir `NaN`;
    - errores si se usa sin ajustar o con formas incorrectas;
    - las estadísticas son `buffers` y el checkpoint se recupera bit a bit con `weights_only=True`;
    - invarianza de discretización exacta de la `SpectralConv` con entrada de banda limitada (128 frente a 512, error < 1e-6);
    - invarianza aproximada del modelo completo (medida 4e-5, cota 1e-3), que no es exacta por el aliasing de la GELU;
    - formas correctas con `C` de 1 y 3 y `Nx` de 64, 256 y 1024.
  - `tests/test_trainer.py` (nuevo, 6 tests):
    - casos analíticos de `relative_l2` y su promedio por muestra;
    - sobreajuste de 8 muestras (la pérdida cae más de 10 veces);
    - reproducibilidad exacta con la misma semilla;
    - sin fuga de información (estadísticas iguales a las del entrenamiento y sin cambios tras evaluar);
    - formato de `evaluate_model` y `rel_l2` comparado con un cálculo independiente en NumPy.
  - `src/models/fno1d.py`: `NormalizedFNO1d.state_dict` descarta `_metadata`.
- **Verificación / Errores detectados:**
  - **Error 11 (checkpoints del modelo imposibles de recargar):**
    - **Síntoma:** el test de persistencia falló dos veces. Primero, `torch.load` con `weights_only=True` rechazaba el checkpoint. Después, `load_state_dict` daba `Unexpected key(s): "_metadata"`.
    - **Causa:** `neuralop/models/base_model.py:103-108` sobrescribe `state_dict` y escribe `_metadata` en la raíz del diccionario compartido aunque el `FNO` sea un submódulo. Esa entrada es un dict con los kwargs del constructor, incluida la función GELU.
    - **Consecuencia evitada:** sin el arreglo, ningún checkpoint de `NormalizedFNO1d` se podría recargar, lo que habría afectado a E4–E7.
    - **Resolución:** `NormalizedFNO1d.state_dict` elimina `_metadata`, que es redundante con `FNO1dConfig`. Los checkpoints contienen sólo tensores y se cargan en el modo seguro `weights_only=True`. Antes, por error, se intentó parchear sólo el test (cargando con `weights_only=False`); eso ocultaba el fallo y se descartó.
    - **Comprobación:** al quitar el arreglo, vuelven a fallar 2 tests.
  - `pytest`: 137 passed (122 anteriores + 15 nuevos), unos 15 s.

### [2026-12-09] - Fase 2.3: Notebook 02, FNO explicado sobre la ecuación del calor
- **Prompt / Objetivo:** Crear el notebook 02 explicado paso a paso para un lector sin conocimientos previos de FNO, con la teoría necesaria. Entrenar en `Nx = 128` y evaluar la superresolución en 256 y 512. Incluir el estudio de truncamiento de modos y guardar la figura de superresolución para el apéndice.
- **Cambios producidos:**
  - `notebooks/02_fno_juguete_difusion.ipynb` (nuevo, 9 secciones, ejecutado con salidas):
    - qué es aprender un operador;
    - la ecuación del calor y su solución espectral;
    - el multiplicador de Fourier `m(k)` y el espectro de los datos;
    - la arquitectura (elevación, capas de Fourier, proyección, embedding, normalización, convención de `n_modes`) y una demostración de la invarianza exacta de la capa espectral (5.96e-7);
    - entrenamiento, superresolución, espectro del error y truncamiento;
    - conclusiones y relación con Euler.

    Se genera con un script de `nbformat` fuera del repositorio y se ejecuta con `nbconvert --execute`.
  - `results/figures/fno_toy_superres.pdf`: (a) la misma red en tres mallas; (b) error de test frente a `Nx`.
- **Verificación / Errores detectados:**
  - **Resultados:**
    - 1000 muestras de entrenamiento y 200 de test, 100 épocas, unos 5–7 min por modelo en CPU.
    - Error L² relativo: 2.0873e-3 en 128, 2.0879e-3 en 256 y 2.0885e-3 en 512. La razón máxima es 1.0006, así que cumple el criterio de cierre (≤ 1.05).
    - Error sin la media: unos 4.07e-3 en las tres mallas.
  - **Truncamiento** (`n_modes` = 4, 8, 16, es decir `k_c` = 2, 4, 8): error de test 5.2e-2, 2.4e-2 y 2.1e-3. La pérdida se estanca en el mismo valor que el error de test, así que hay un suelo de error que impone la arquitectura.
  - **Reproducibilidad:** dos ejecuciones completas dan métricas idénticas. Sólo cambian los tiempos.
  - **Hallazgo 1 (convención de `neuraloperator`):** `n_modes = M` conserva `k = 0..M/2` (`M/2+1` pesos complejos, `spectral_convolution.py:399`), no `M` números de onda. Con `n_modes=16` se ve `k ≤ 8`. Hay que fijar cómo se interpretan los "8, 16, 32 modos" de E3 antes de la Fase 4.
  - **Error 12 (interpretación física incorrecta en el notebook):** la primera versión decía que, por encima de `k_c`, el error era pequeño "porque la señal verdadera es casi nula". Al revisar la figura del espectro del error se vio una meseta de unos 1e-4 que llega a `k > 16`, donde la solución es exactamente cero. Ese error lo fabrica la red: armónicos de la GELU que ninguna capa espectral corrige. Se reescribió la interpretación, se ajustó el eje vertical (que bajaba a 1e-17 por el cero de máquina) y se volvió a ejecutar. También se corrigió una cifra del texto ("1.5–3 órdenes" pasó a "entre 1 orden en k=8 y más de 3 en k=0") tras leer la figura.
  - `pytest`: 137 passed.
  - Nota para la Fase 5: la figura del apéndice se genera desde el notebook. `run_all.py` deberá poder regenerarla.

### [2026-12-09] - Fase 2.4: apéndice teórico del FNO en el informe
- **Prompt / Objetivo:** Redactar el apéndice teórico del FNO en `report/informe.tex`, de 1.5 a 2 páginas, que no cuentan para el límite de 10.
- **Cambios producidos:**
  - `report/informe.tex`, Apéndice A, con 5 subsecciones:
    - aprendizaje de operadores e invarianza de discretización;
    - arquitectura: elevación `P`, capas de Fourier, el operador integral reducido a `R_k` por el teorema de convolución, la convención `n_modes = M → k_c = M/2` de `neuraloperator`, el papel de la no linealidad y la aproximación universal;
    - por qué la invarianza es exacta en la capa espectral (DFT de funciones de banda limitada) y aproximada en la red (aliasing de la GELU, meseta de error de unos 1e-4);
    - la ilustración con la ecuación del calor: la figura `fno_toy_superres.pdf` con la tabla de truncamiento al lado, y las cifras de superresolución;
    - consecuencias para Euler (espectro `1/k`, Gibbs, motivación de E3 y E4).
  - Usa las referencias `li2021` y `kovachki2023`, que ya estaban en la bibliografía.
  - `report/informe.pdf` recompilado.
- **Verificación / Errores detectados:**
  - Las cifras del apéndice se copiaron de las salidas del notebook 02 ya ejecutado, no de memoria.
  - La primera redacción ocupaba unas 2.3 páginas, por encima del máximo de 2 del ROADMAP. Se detectó revisando las páginas renderizadas. Se recortó en dos pasos:
    1. Se quitaron dos frases accesorias y se redujo la figura: quedaban unas 2.2 páginas.
    2. La tabla de truncamiento pasó a estar junto a la figura, en un solo flotante, y las cifras de superresolución al texto: quedan exactamente 2 páginas (7 y 8).
  - Un intento de edición por script falló por un escape `\c` y no se aplicó. Se detectó por el `ValueError` y se rehízo con el editor.
  - Compila sin `Overfull`, `Underfull` ni referencias sin resolver. Los 2 avisos `h → ht` que quedan son de las figuras de E1 y ya existían (se comprobó compilando la versión anterior). El PDF es reproducible (MD5 idéntico entre compilaciones) y el cuerpo (páginas 1–6) no cambia.

### [2026-12-09] - Fase 2.5: cierre de la Fase 2 y pull request
- **Prompt / Objetivo:** Cerrar formalmente la Fase 2 en el ROADMAP y abrir la pull request de `feat/FNO_prot` hacia `main` (sin fusionarla).
- **Cambios producidos:**
  - `ROADMAP.md`:
    - Fase 2 marcada `[COMPLETADA]`. La tarea 1 refleja los archivos reales: `src/data/diffusion.py`, `src/models/fno1d.py` y `src/training/trainer.py`.
    - El criterio de cierre incluye el valor medido y los tres archivos de tests.
    - En la Fase 4 se añade la decisión pendiente sobre cómo interpretar "8, 16 y 32 modos" en E3, por la convención `n_modes → k_c = M/2`.
    - En la Fase 5 se añade que `run_all.py` debe regenerar `fno_toy_superres.pdf`.
- **Verificación / Errores detectados:**
  - `pytest`: 137 passed.
  - Criterios de cierre de la Fase 2 cumplidos:
    - superresolución estable: el error en 512 es 1.0006 veces el de 128;
    - apéndice redactado, de 2 páginas;
    - tests del generador, del modelo y del entrenador en verde.
  - Un intento de editar el ROADMAP con un script de Python falló por escapes (`\a`, `\r` dentro de una cadena no cruda) y no se aplicó. Se detectó por el `AssertionError` y se rehízo con el editor. Es el mismo patrón que en la 2.4: las ediciones de texto con LaTeX se hacen con el editor, no con scripts.
  - Errores documentados en la bitácora hasta ahora: 12.

### [2026-12-09] - Fase 3.1a: condiciones iniciales aleatorias de Euler (dos familias)
- **Prompt / Objetivo:** Implementar el generador de condiciones iniciales periódicas de la familia A (Riemann múltiple) y de la familia B (perturbaciones suaves que forman choques), alineado por semilla entre resoluciones. Decisiones aprobadas para la Fase 3:
  - `T = 0.2`;
  - rangos de la familia A: `rho` y `p` log-uniformes en `[0.1, 2]`, `u` uniforme en `[-1, 1]`, de 2 a 4 saltos;
  - B1: garantizar el choque con un detector y rechazo en el pipeline;
  - casos fuera de distribución con incrustación periódica simétrica;
  - generación lanzada desde `run_all.py`, con la clave `solver_times`.

  Rama `feat/euler_dataset`.
- **Cambios producidos:**
  - `src/data/initial_conditions.py` (nuevo):
    - `RiemannParams` y `SmoothParams`: parámetros continuos, independientes de la malla.
    - `sample_riemann_params`: de 2 a 4 saltos con separación mínima de 0.1 (por rechazo).
    - `sample_smooth_params`:
      - fondo `rho0, p0` log-uniformes en `[0.5, 2]`, `u0` en `[-0.5, 0.5]`;
      - modos `k = 1..4` con pesos de norma 1, de modo que `max|s| <= A`;
      - amplitudes relativas de `rho` y `p` en `[0.1, 0.5]`, y de `u` en `[0.2, 0.8] c0`.
    - `riemann_cell_averages`: medias de celda exactas mediante la primitiva lineal a trozos `F(x) = ∫U`.
    - `smooth_cell_averages`: cuadratura de Gauss-Legendre de 4 puntos sobre las conservativas.
    - `sample_initial_condition(seed, family, nx)`: comprueba `is_physical`.
  - La positividad de la familia B está garantizada por construcción: `rho, p >= 0.5 W0`.
- **Verificación / Errores detectados:**
  - Comprobación rápida con 200 semillas por familia (sin tests formales, que van en la 3.1b):
    - la media en bloques de 4 celdas de 1024 reproduce la malla de 256: exacta en la familia A y con error 2.7e-15 en la B;
    - las integrales coinciden con un error de 8.9e-16;
    - mínimos: `rho` 0.101 y `p` 0.100 en la familia A; 0.333 y 0.315 en la B;
    - una celda cortada por un salto en `x = 0.35` da `0.5625 = (1 + 0.125)/2`.
  - `pytest`: 137 passed.

### [2026-12-09] - Fase 3.1b: tests de las condiciones iniciales de Euler
- **Prompt / Objetivo:** Escribir los tests de `src/data/initial_conditions.py` a partir de la especificación.
- **Cambios producidos:**
  - `tests/test_initial_conditions.py` (nuevo, 14 tests), todos con datos en memoria:
    - celda cortada `theta U_L + (1-theta) U_R` y continuación periódica del último tramo;
    - un salto en una arista no produce celdas mezcladas;
    - la integral total es `Σ U_s · longitud_s`, también con `nx = 37`;
    - las medias de la familia B coinciden con `scipy.integrate.quad` a 1e-12;
    - la masa de un modo único es exactamente `rho0`;
    - alineación 1024 → 512 → 256 en ambas familias;
    - rangos, número de saltos `{2, 3, 4}`, separación mínima y media de `log rho` frente a la teórica (4 errores estándar);
    - cotas `rho, p >= 0.5 W0` en la familia B;
    - positividad en 300 semillas por familia;
    - reproducibilidad y error con una familia desconocida.
- **Verificación / Errores detectados:**
  - `pytest`: 151 passed (137 anteriores + 14 nuevos).
  - Test de mutación: se metieron 7 fallos, uno cada vez, y todos los detectó al menos un test:
    - tramo periódico con el primer estado en lugar del último: 2 tests fallan;
    - factor `nx` erróneo: 3;
    - nodos de cuadratura mal escalados: 2;
    - orden de celdas invertido: 1;
    - sin separación mínima: 1;
    - pesos sin normalizar: 3;
    - `rho` uniforme en lugar de log-uniforme: 1.

    El archivo original se restauró tras cada mutación (se comprobó con `git status`).

### [2026-12-09] - Fase 3.2a: pipeline de generación del dataset de Euler
- **Prompt / Objetivo:** Implementar las funciones del pipeline de generación: detector de choques, selección de semillas con rechazo en la familia B (umbral de 0.8, aprobado), resolución, trayectorias para E5, tiempos para E7 y guardado en `.npz`.
- **Cambios producidos:**
  - `src/data/generate.py` (nuevo):
    - `shock_sensor`: mayor salto relativo de presión entre dos celdas, donde hay compresión.
    - `has_shock`: criterio de refinamiento; hay choque si `sensor(512)/sensor(256) >= 0.8` y `sensor(256) >= 0.1`.
    - `select_seeds`: familias alternadas 50/50, rechazo en la familia B y estadísticas de rechazo. Semillas de entrenamiento desde 0 y de test desde 1 000 000.
    - `generate_split`: claves estándar más `seeds` (alineación para E4) y `solver_times` (sólo `solve`, sin la trayectoria, para E7); `meta` en JSON con los parámetros del detector y del solver.
    - `save_npz`: guarda comprimido.
  - Decisión de diseño previa, tomada con datos: en una exploración de 40 semillas de la familia B, la razón `sensor(512)/sensor(256)` es bimodal, ≈ 0.50 en las suaves y 0.95–1.1 en las que tienen choque. La producción de entropía no separaba los dos grupos y se descartó como detector.
- **Verificación / Errores detectados:**
  - Comprobación rápida:
    - rechazo del 44 % en la familia B (16 de 36 semillas), con 40 muestras seleccionadas en 7 s;
    - claves, formas y tipos correctos;
    - el `.npz` se lee sin `allow_pickle`;
    - conservación de los totales a 1.1e-16.
  - **Hallazgo para E5:** la última instantánea de `U_traj` no coincide con `UT` bit a bit, porque `solve_trajectory` recorta el paso en cada instante. La diferencia es un L² relativo de entre 8e-5 y 5.5e-4, localizada en las celdas de choques y contactos (un desfase de una fracción de celda). Es un orden de magnitud menor que el error esperable del FNO. En E5 conviene comparar ambos esquemas contra el mismo `UT`.
  - `pytest`: 151 passed. Los tests del pipeline van en la 3.2b.

### [2026-12-09] - Fase 3.2b: tests del pipeline de generación
- **Prompt / Objetivo:** Escribir los tests de `src/data/generate.py`.
- **Cambios producidos:**
  - `tests/test_generate.py` (nuevo, 15 tests, unos 3 s):
    - sensor en saltos de presión compresivos (vale 1) y expansivos (vale 0); sin compresión vale 0;
    - en un perfil suave, el sensor se reduce a la mitad al refinar;
    - detector con condiciones iniciales sustituidas mediante `monkeypatch`: una onda con `t_b ≈ 0.08` da choque; una onda débil con `t_b ≈ 13` no; un perfil suave pero empinado (sensor 0.18 y razón 0.5) se rechaza;
    - `select_seeds`: alternancia de familias, rechazos iguales a los huecos entre semillas, cada semilla aceptada de la familia B cumple `has_shock`, rangos de entrenamiento y test disjuntos;
    - en el conjunto generado: conservación de `∫rho`, `∫rho u` y `∫E` a 1e-13 en `UT` y en toda `U_traj`, y positividad;
    - formato del conjunto, alineación 64 → 32 y errores por longitudes distintas;
    - guardado y lectura de `.npz` sin `allow_pickle`.
- **Verificación / Errores detectados:**
  - `pytest`: 166 passed.
  - Test de mutación con 7 fallos:
    - compresión invertida, sin filtro de compresión, sin alternar familias, rechazos no contados, `x` en nodos y `T` equivocado: todos detectados;
    - umbral de 0.3: **sobrevivió** en la primera versión de los tests. Se añadió el test del perfil suave pero empinado y ahora se detecta;
    - un umbral de 0.6 sigue sin detectarse. Se acepta: los tests fijan la separación física (razón ≈ 0.5 frente a ≈ 1), y el valor 0.8 dentro de ese hueco es una calibración que un test sólo podría copiar de la implementación.
  - **Error 13 (bucle infinito en `select_seeds`):** con la mutación "compresión invertida", el detector no aceptaba nunca y `select_seeds` buscaba semillas sin fin. La ejecución de las mutaciones se colgó más de 600 s con `generate.py` mutado en disco. Se detuvo la tarea, se restauró el archivo con `git checkout` (verificado con `git status`) y se repitieron las mutaciones con `timeout 90` y `pytest -x`. La causa de fondo es que `select_seeds` no tiene un límite de intentos. Se propone añadir un `max_tries` (cambio en `src/`, pendiente de aprobación).

### [2026-12-09] - Fase 3.2c: límite de intentos en `select_seeds`
- **Prompt / Objetivo:** Corregir la causa de fondo del Error 13. `select_seeds` podía quedarse en un bucle infinito si el detector no aceptaba ninguna semilla de la familia B.
- **Cambios producidos:**
  - `src/data/generate.py`: `select_seeds` tiene un nuevo parámetro `max_tries_per_sample = 100`. Si se agota, lanza un `RuntimeError` con la semilla, la muestra y la sugerencia de revisar los rangos o el detector. Con un rechazo de ~44 %, la probabilidad de agotarlo es de ~1e-36.
  - `tests/test_generate.py`: nuevo test `test_select_seeds_fails_loudly_instead_of_hanging`, con `has_shock` sustituido por una función que siempre devuelve `False` y un límite de 5. Exige el error y exactamente 5 llamadas.
- **Verificación / Errores detectados:**
  - `pytest`: 167 passed.
  - La mutación "compresión invertida", que antes colgaba la suite más de 600 s, ahora termina sin `-x` en unos 30 s con 4 tests fallando.
  - Decisión del usuario para la 3.3: se acepta que los casos fuera de distribución sean configuraciones periódicas de tipo Sod, Lax y Shu-Osher, con interacción de ondas en `T = 0.2`. En un dominio periódico de longitud 1 es inevitable, porque dos problemas de Riemann necesitan unas 1.2 unidades sin interacción.

### [2026-12-09] - Fase 3.3a: casos fuera de distribución (Sod, Lax, Shu-Osher periódicos)
- **Prompt / Objetivo:** Implementar los casos OOD de E6 en el dominio periódico con `T = 0.2`, aceptando la interacción de ondas (decisión del usuario).
- **Cambios producidos:**
  - `src/data/ood.py` (nuevo):
    - `OOD_NAMES`, `RIEMANN_OOD` y `SLAB`: Sod y Lax con el estado izquierdo clásico en `[0.25, 0.75)`.
    - Shu-Osher reescalado `x_orig = 10x - 5`; `T = 0.2` equivale a `t = 2` (el canónico es 1.8).
    - `ood_initial_condition`: medias de celda exactas. Sod y Lax reutilizan `riemann_cell_averages`; Shu-Osher usa la primitiva analítica a ambos lados del salto en `x = 0.1`.
    - `generate_ood_case`: las mismas claves que el resto de conjuntos con `N = 1`, más `solver_times`, y un `meta` con la descripción y el aviso de interacción.
- **Verificación / Errores detectados:**
  - Medias de Shu-Osher frente a `scipy.integrate.quad`: coinciden a ~2e-14, incluida la celda cortada (j = 25).
  - Solución en `Nx = 256`:
    - conservación a ≤ 2.2e-16 en los tres casos;
    - positividad: mínimos de `rho` 0.34, 0.19 y 0.70, y de `p` 0.30, 1.09 y 0.95 (Sod, Lax, Shu-Osher);
    - `p_max` de 0.98, 3.8 y 7.4, frente a un máximo de 2 en los datos de entrenamiento.
  - Corregida una fórmula del docstring de Shu-Osher que estaba mal escrita.
  - `pytest`: 167 passed. Los tests van en la 3.3b.

### [2026-12-09] - Fase 3.3c: apéndice B del informe (familias de condiciones iniciales y casos OOD)
- **Prompt / Objetivo:** Añadir al apéndice del informe un apartado claro y conciso que explique las familias de condiciones iniciales de entrenamiento y los casos OOD, y por qué se eligieron (petición del usuario junto con la 3.3a).
- **Cambios producidos:**
  - `report/informe.tex`, nuevo Apéndice B, de unas 1.5 páginas (páginas 9–10):
    - los cinco requisitos del diseño: choques en `T`, los tres tipos de onda, periodicidad, positividad por construcción y definición en el continuo para E4;
    - aspectos comunes: medias exactas, alternancia 50/50, semillas disjuntas, `T = 0.2` y `CFL = 0.9`;
    - B.1, familia A, con su justificación: el problema de Riemann como solución elemental, la interacción entre ondas, y el reparto log-uniforme de escalas con `c ∈ [0.26, 5.3]`;
    - B.2, familia B: la formación dinámica del choque y su tiempo de rotura, el caso difícil para un método espectral (espectro `1/k`), la complementariedad con la familia A y el detector por refinamiento;
    - B.3, casos OOD: Sod como caso de control dentro de los rangos, Lax como extrapolación en amplitud y Shu-Osher fuera de distribución en estados y en estructura; la incrustación periódica, la interacción inevitable y la equivalencia de tiempos; tabla `tab:ood`.
  - Bibliografía: `lax1954` y `shu1989`.
  - `report/informe.pdf` recompilado (12 páginas en total; el cuerpo, en las páginas 1–6, no cambia).
- **Verificación / Errores detectados:**
  - Al releer el texto renderizado se corrigieron dos afirmaciones:
    - "varios saltos *obligan* a que las ondas interaccionen" no está garantizado (depende de posiciones y velocidades) y pasó a "favorecen";
    - en Shu-Osher se añadió que `u = 2.63` también se sale del rango de entrenamiento (`|u| <= 1`).
  - La cifra "se descarta cerca de la mitad" procede de la exploración de la 3.2a (44 %). La tasa definitiva se medirá al generar los datos en la 3.5.
  - Compila sin `Overfull`, `Underfull` ni referencias sin resolver (sólo quedan los 2 avisos `h → ht` de E1, que ya existían). El PDF es reproducible (MD5 idéntico).

### [2026-12-09] - Fase 3.3b: tests de los casos OOD; apéndice B excluido del límite de páginas
- **Prompt / Objetivo:** Escribir los tests de `src/data/ood.py`. Además, por decisión del usuario, el Apéndice B tampoco cuenta para el límite de 10 páginas y hay que reflejarlo en `CLAUDE.md`.
- **Cambios producidos:**
  - `tests/test_ood.py` (nuevo, 16 tests):
    - medias de Shu-Osher frente a `scipy.integrate.quad` (incluida la celda cortada) y totales frente a la integral analítica, con `nx` de 256 y 1000;
    - mesetas de Sod y Lax y celda cortada con `nx = 250`;
    - **validación cruzada de la incrustación:** a `t = 0.1`, antes de la interacción, Sod en `[0.5, 1)` coincide con el problema de Riemann exacto en `x0 = 0.75` (L1 < 5e-3 por variable, con `Nx = 512`);
    - simetría especular de Sod a 1e-10;
    - conservación a 1e-13 y positividad en los tres casos;
    - alineación 1024 → 256, formato del conjunto y error con un caso desconocido.
  - `CLAUDE.md` §5: el límite de 10 páginas excluye los apéndices A y B, y se añade la descripción del Apéndice B.
- **Verificación / Errores detectados:**
  - `pytest`: 183 passed (167 anteriores + 16 nuevos).
  - **Tolerancia demasiado estricta en un test:** la meseta de Sod falló en 1 de 384 elementos, con un error relativo de 1.1e-14 frente a una tolerancia de 1e-14. No es un fallo del código. La media `nx·(F(x_{j+1}) - F(x_j))` amplifica el redondeo en un factor ~`nx` (unos 1e-13). Se cambió la tolerancia a 1e-12 y se dejó la justificación en un comentario.
  - **Error 14 (tests que copiaban la implementación):** en el test de mutación, la mutación "Lax con `u = 0`" sobrevivió. Los tests importaban `RIEMANN_OOD` y `SHU_OSHER_POST` del propio módulo, así que comparaban la implementación consigo misma. Se reescribieron con los valores de la literatura (Toro 2009; Shu y Osher 1989) escritos de forma independiente en el test. Ahora detectan la velocidad de Lax y una `p` de Shu-Osher errónea.
  - Las otras 5 mutaciones se detectaron todas: estados intercambiados, franja asimétrica, fase de Shu-Osher, momento postchoque perdido y posición del choque.

### [2026-12-09] - Fase 3.4a: funciones de auditoría del dataset
- **Prompt / Objetivo:** Implementar la auditoría del dataset: integridad, rangos, intensidad de choques y consistencia entre conjuntos. Decisiones aprobadas:
  - `tests/test_audit.py` con datos sintéticos y `tests/test_dataset.py` sobre `data/*.npz`, omitido si los archivos no existen;
  - criterios fijados antes de ver los datos: cero `NaN`, 100 % de positividad, deriva de conservación ≤ 1e-12, familias 50/50, semillas disjuntas, tests alineados, todas las muestras de la familia B con choque, y al menos un 5 % de choques iniciales de la familia A con `M < 1.5` y otro 5 % con `M > 2.5`.
- **Cambios producidos:**
  - `src/data/audit.py` (nuevo):
    - `mach_from_pressure_ratio`: Rankine-Hugoniot.
    - `integrity_report`: valores no finitos, fracción de celdas con `rho` o `p` ≤ 0 en `U0`, `UT` y `U_traj`, y deriva de conservación normalizada con `∫|q(0)|` (no con `|∫q(0)|`, por los Errores 4–5).
    - `range_report`: `rho`, `u`, `p` y `|u|/c` por familia, en `t0` y en `T`.
    - `initial_jump_mach`: Mach exacto de los choques que nacen en `t = 0` en la familia A, reconstruyendo los parámetros desde la semilla y usando `star_state`.
    - `final_shock_mach`: estimación numérica en `T` (máximos locales del sensor y `max p / min p` en ±3 celdas).
    - `split_consistency`: semillas disjuntas e iguales entre resoluciones, alineación por bloques y balance de familias.
- **Verificación / Errores detectados:**
  - Comprobación rápida con 20 muestras de entrenamiento y 6 de test en 128 y 256:
    - sin valores no finitos, positividad del 100 % y deriva de 3e-16;
    - semillas disjuntas, alineación con error de 3.2e-14 y familias 50/50.
  - **Validación de `final_shock_mach` frente a un valor exacto:** Sod periódico a `t = 0.1` con `Nx = 512` da `M = 1.6575` en los dos choques especulares, frente al exacto `M = 1.6556` (`p*/p_R = 3.031`, Toro). La diferencia es del 0.1 %.
  - **Aviso sobre el criterio de choques fuertes:** en la muestra de prueba sólo 2 de 34 choques iniciales de la familia A tienen `M > 2.5` (6 %), muy cerca del umbral del 5 %. Se comprobará con el dataset completo en la 3.5. Si no se cumple, se informará al usuario; el criterio no se ajusta a posteriori.
  - `pytest`: 183 passed.

### [2026-12-09] - Fase 3.4b: tests de la auditoría y del dataset; doble conteo de choques
- **Prompt / Objetivo:** Escribir `tests/test_audit.py` (con datos sintéticos) y `tests/test_dataset.py` (sobre `data/*.npz`, omitido si no existen), y corregir el doble conteo de choques que detectaron los tests (arreglo aprobado por el usuario).
- **Cambios producidos:**
  - `tests/test_audit.py` (nuevo, 12 tests):
    - Rankine-Hugoniot invertido en un barrido de Mach entre 1 y 5;
    - Mach de Sod a partir del `p*` de Toro (1.6556);
    - integridad con defectos introducidos a mano (2 `NaN`, `rho` negativa, energía nula) y deriva conocida con `∫rho u = 0`;
    - `initial_jump_mach`: Sod especular (2 choques), flujos que chocan (2 choques simétricos) y una configuración asimétrica de 3 tramos (4 choques iguales, que comprueba la orientación de los saltos);
    - `final_shock_mach`: dos escalones compresivos nítidos (exactamente 2 choques con `M(3)`); estado uniforme y expansiones sin choques;
    - `split_consistency` con inconsistencias introducidas a mano.
  - `tests/test_dataset.py` (nuevo, 12 tests, omitidos hasta la 3.5) con los criterios fijados en la 3.4a.
  - `src/data/audit.py`: `final_shock_mach` desempata los picos con `argmax` (primera posición del máximo en la ventana).
- **Verificación / Errores detectados:**
  - **Error 15 (doble conteo de choques):** el test de escalones nítidos encontró 4 choques donde hay 2. En un escalón de una sola celda, las dos celdas vecinas tienen exactamente el mismo sensor, y el criterio `sensor == max(ventana)` las marcaba a ambas como pico. En la salida del solver (choques de unas 2 celdas) los empates exactos son raros, por eso Sod daba la cuenta correcta. En salidas del FNO o en mallas finas habría inflado la cuenta. Se corrigió desempatando con `argmax`. Sod sigue dando `M = 1.6575` en sus 2 choques.
  - Un error propio en el test de integridad: el `NaN` se metió en el canal de energía, no en la densidad, y la cuenta esperada de `rho` no positiva estaba mal. Se corrigió la expectativa.
  - Test de mutación con 6 fallos:
    - sin desempate, Rankine-Hugoniot erróneo, rarefacciones contadas como choques, normalización por `|∫q|` y disyunción de semillas invertida: todos detectados;
    - **la orientación invertida de los saltos sobrevivió** con las configuraciones simétricas (Sod especular y flujos que chocan). Se añadió la configuración asimétrica de 3 tramos y ahora se detecta.
  - `pytest`: 195 passed y 12 omitidos (`test_dataset.py`, sin datos todavía).

### [2026-12-09] - Fase 3.5: generación del dataset desde `run_all.py` (criterio de choques fuertes NO cumplido)
- **Prompt / Objetivo:** Añadir la etapa `data` a `run_all.py`, generar el dataset completo y aplicar `tests/test_dataset.py`.
- **Cambios producidos:**
  - `run_all.py`:
    - opción `--stage {all, e1, data}`;
    - `stage_data`: se omite si los archivos ya existen (salvo con `--rerun`); genera `train_256` (1000 muestras, `U_traj` con 10 pasos), `test_{256,512,1024}` (200 muestras con las mismas semillas; `U_traj` sólo en 256) y `ood/{sod,lax,shu_osher}` en 256 celdas.
  - `data/` (fuera de Git): `train_256` ocupa 63 MB, `test_256` 13 MB, `test_512` 3.4 MB, `test_1024` 6.6 MB, y los casos OOD menos de 12 KB cada uno.
- **Verificación / Errores detectados:**
  - Generación en 635 s.
  - Rechazo de la familia B: 42.7 % en entrenamiento (372 de 872) y 40.5 % en test (68 de 168).
  - Tiempo medio del solver por muestra: 0.095 s en 256 celdas, 0.201 s en 512 y 0.545 s en 1024.
  - `tests/test_dataset.py`: **11 passed y 1 failed**. Cumplen los criterios de integridad (`NaN`, positividad, conservación), consistencia (semillas, alineación, familias 50/50), choque en todas las muestras de la familia B y casos OOD.
  - **Criterio no cumplido (fijado antes de ver los datos):** sólo el **4.54 %** de los choques iniciales de la familia A tiene `M > 2.5`, frente al 5 % exigido (1586 choques; mediana 1.34; `M > 2` en el 13.5 %; máximo 4.54). Los choques débiles sí se cumplen: el 63.9 % tiene `M < 1.5`. Siguiendo lo acordado, el criterio no se ajusta y se consulta al usuario.
  - Datos complementarios:
    - la familia B sólo produce choques débiles en `T` (mediana 1.22, máximo 1.61);
    - los choques fuertes vienen sólo de la familia A (`M > 2.5` en el 4 % en `T`);
    - el choque de Shu-Osher (`M = 3`) está por encima del percentil 98.5 de los datos de entrenamiento;
    - Lax tiene `M = 1.96`.
  - Simulación de rangos alternativos (4000 saltos, sólo análisis, sin tocar `src/`), con la fracción de `M > 2.5`:
    - rangos actuales: 4.3 %;
    - `p` en `[0.05, 2]`: 11.4 %;
    - `p` en `[0.1, 5]`: 10.5 %;
    - `u` en `[-1.5, 1.5]`: 7.3 %.

### [2026-12-09] - Fase 3.5b: rango de presión de la familia A ampliado y dataset regenerado
- **Prompt / Objetivo:** Resolver el incumplimiento del criterio `M > 2.5` (≥ 5 %) con la opción 1 aprobada por el usuario: ampliar el rango de `p` de la familia A a `[0.05, 2]` y regenerar el dataset.
- **Cambios producidos:**
  - `src/data/initial_conditions.py`: `P_RANGE` pasa de `(0.1, 2.0)` a `(0.05, 2.0)`, y el docstring explica el motivo. El máximo sigue en `p <= 2`, así que Lax (`p = 3.5`) y Shu-Osher (`p = 10.3`) siguen fuera de distribución en presión.
  - `report/informe.tex`, Apéndice B.1: el rango de `p`, los cocientes de hasta 40 en `p`, `c ∈ [0.19, 5.3]` y la justificación de la ampliación. El PDF se recompiló.
  - `data/` regenerado con `python run_all.py --stage data --rerun` en 756 s.
- **Verificación / Errores detectados:**
  - **`pytest`: 207 passed**, incluidos los 12 tests de `test_dataset.py`. Todos los criterios fijados en la 3.4a se cumplen.
  - Choques iniciales de la familia A (1607 choques):
    - `M > 2.5` en el **12.2 %** (antes, 4.54 %), coherente con la simulación previa (11.4 %);
    - `M < 1.5` en el 53.3 %;
    - mediana 1.44 y máximo 6.19.
  - En `T`, el 9.2 % de los choques de la familia A tiene `M > 2.5`. El choque de Shu-Osher (`M = 3`) queda en el percentil 93.9 del entrenamiento (antes, por encima del 98.5).
  - Integridad: sin valores no finitos, positividad del 100 % y deriva de conservación de 1.1e-15. Tiempo medio del solver: 0.080 s en 256 celdas.
  - La familia B no cambia (mismas semillas y rechazo: 372 de 872), porque sus rangos no dependen de `P_RANGE`.
  - El informe compila sin `Overfull`, `Underfull` ni referencias rotas; el PDF es reproducible.

### [2026-12-09] - Fase 3.6: notebook 03 (auditoría del dataset), figura del apéndice B y escala de conservación
- **Prompt / Objetivo:** Crear el notebook 03, explicado paso a paso, con la auditoría del dataset; guardar `dataset_overview.pdf` e incluirla en el Apéndice B. Además, corregir la normalización de la deriva de conservación que el notebook reveló rota, con la opción 1 aprobada (escala física para el momento).
- **Cambios producidos:**
  - `notebooks/03_dataset_euler_diagnostico.ipynb` (nuevo, 29 celdas, ejecutado). Secciones:
    - contenido y formato del dataset; ejemplos de las dos familias;
    - integridad, rangos (con los casos OOD superpuestos) e intensidad de los choques (Rankine-Hugoniot explicado);
    - validación del detector de la familia B, con un ejemplo aceptado y otro rechazado;
    - multirresolución (E4), espectro frente a `k^-2` con los `k_c` de E3, y trayectorias (E5);
    - casos OOD y conclusiones.

    Se genera con un script de `nbformat` fuera del repositorio.
  - `results/figures/dataset_overview.pdf`: (a) y (b) ejemplos de presión de cada familia; (c) histograma de Mach con Lax y Shu-Osher marcados.
  - `report/informe.tex`, Apéndice B: un párrafo de resumen de la auditoría y la figura `fig:dataset`.
  - `src/data/audit.py`: nueva función `conservation_scale`, con `S = ∫|q(0)|` para `rho` y `E`, y `S = ∫rho0(|u0| + c0)` para `rho u`. `integrity_report` la usa.
  - `tests/test_audit.py`: 2 tests nuevos (momento inicial nulo con deriva no nula, y propiedades de la escala). `tests/test_dataset.py`: comprueba también la deriva y `rho > 0` en los casos OOD.
  - `ROADMAP.md`: la decisión pendiente sobre `ε_cons` recoge esta escala como propuesta.
- **Verificación / Errores detectados:**
  - **Error 16 (deriva de conservación divergente):** la tabla de integridad del notebook daba una deriva de **1.2e+291** para `ood/sod`. En Sod `rho u ≡ 0` en `t = 0`, así que la escala `∫|q(0)|` quedaba en `tiny ≈ 2e-308`, y un redondeo de ~1e-17 en el numerador explotaba. Los tests no lo vieron por dos motivos: el test sintético de momento nulo usaba `UT = U0` exacto (numerador 0), y `test_dataset.py` no comprobaba la deriva de los casos OOD. Con la escala física, la deriva de Sod es 1.6e-16. Si se quita la escala física, fallan 3 tests.
  - **Texto del notebook corregido tras leer las figuras:**
    - la muestra rechazada no reduce el sensor a la mitad, sino de 0.12 a 0.08 (cociente 0.67);
    - en el espectro, sólo la familia A sigue `k^-2` en casi todo el rango, y la B cae más rápido a partir de `k ~ 100`;
    - en multirresolución, la diferencia es de ~4 % en la familia A y ~1 % en la B, no "~1 %".

    Además, se separaron las etiquetas de Lax y Shu-Osher de la leyenda en el panel (c).
  - Resultados de la auditoría:
    - Mach inicial de la familia A: 12.2 % con `M > 2.5`, 53.3 % con `M < 1.5`;
    - Mach en `T` de la familia B: máximo 1.61;
    - detector en test: cociente mínimo 0.800 y mediana 0.975;
    - `UT(1024)` promediado frente a `UT(256)`: L2 relativo de 3.7e-2 (mediana, familia A) y 9.6e-3 (familia B);
    - última instantánea de la trayectoria frente a `UT`: hasta 2e-3.
  - `pytest`: 209 passed.
  - Informe: un `Overfull` de 6.7 pt por una ruta larga en `\texttt` se corrigió con `\nolinkurl`. Ahora compila sin avisos y el PDF es reproducible (13 páginas: cuerpo 1–6, apéndice A 7–8, apéndice B 9–11).

### [2026-12-09] - Fase 3.7: cierre de la Fase 3 y pull request
- **Prompt / Objetivo:** Cerrar la Fase 3 en el ROADMAP y abrir la pull request de `feat/euler_dataset` hacia `main` (sin fusionarla). El usuario ya había fusionado `feat/FNO_prot` (PR #2) en `main`.
- **Cambios producidos:**
  - `ROADMAP.md`, Fase 3 marcada `[COMPLETADA]`:
    - tareas actualizadas a los módulos reales (`initial_conditions`, `generate`, `ood`, `audit`), los rangos definitivos, el detector y `run_all.py --stage data`;
    - criterio de cierre cumplido, incluida la historia del criterio de choques fuertes (4.5 % → 12.2 %);
    - notas para E4, E5 y E6.
- **Verificación / Errores detectados:**
  - `pytest`: 209 passed (incluidos los 12 criterios de `test_dataset.py` con los datos reales).
  - Se comprobó con `git merge-base` que `feat/FNO_prot` está contenido en `origin/main`. La PR sólo lleva los 13 commits de la Fase 3.
  - **Error 17 (corrupción de LaTeX por escapes, reincidente):** la edición del ROADMAP con un script de Python escribió `$\rho` dentro de una cadena no cruda. `\r` se interpretó como retorno de carro y el texto quedó `$` + CR + `ho`. Se detectó por un `SyntaxWarning` de un escape vecino y al revisar los bytes con `od -c`. Un primer intento de reparación no encontró el CR, porque Python traduce los saltos de línea al leer, y lo reescribió como `\n`. Se reparó con el editor y se verificó con `sed` y `git diff`. Es la cuarta vez que pasa algo así (Fases 2.4, 2.5, 3.3c y esta). **Regla adoptada:** el texto con LaTeX se edita sólo con el editor, nunca con scripts de Python.
  - Errores documentados en la bitácora hasta ahora: 17.

### [2026-12-09] - Fase 4.1: métricas físicas de las predicciones (implementación y tests)
- **Prompt / Objetivo:** Empezar la Fase 4 (rama `feat/euler_fno`). El usuario aprobó el desglose en 8 sub-tareas (4.1 métricas, 4.2 ejecutor y E2, 4.3 E3, 4.4 E4, 4.5 E5, 4.6 E6, 4.7 E7, 4.8 notebook 04). Decisiones:
  - `ε_cons` se normaliza con `src/data/audit.py::conservation_scale`;
  - E3 fija `k_c` = 8, 16, 32 (`n_modes` = 16, 32, 64), para resolver mejor los choques; el modelo base usa `n_modes = 32`;
  - E7 se mide sólo en CPU (no hay GPU con CUDA).
- **Cambios producidos:**
  - `src/evaluation/metrics.py` (nuevo), con funciones puras por muestra:
    - `relative_l2_by_variable`: `(N, 4)` con el error global (misma definición que `trainer.relative_l2`) y el de `rho`, `rho u` y `E`;
    - `conservation_error`: `|∫q_pred − ∫q_0| / S_q`, con referencia en `U0` (en periódico el total exacto en `T` es el inicial);
    - `positivity_report`: `rho_min`, `p_min` y `physical` (finito, `rho > 0` y `p > 0` en todas las celdas);
    - `summarize`: media, mediana, p95 y máximo (o fracción, si es booleana), global y por familia, para `metrics.json`.
  - `tests/test_metrics.py` (nuevo, 16 tests con datos en memoria):
    - L2: escalado `(1+ε)` da `|ε|` en todas las columnas; un error en `E` no se filtra a los otros canales; invariancia ante cambio de unidades y traslación periódica conjunta; sin `NaN` con `rho u ≡ 0`;
    - conservación: el solver MUSCL-Hancock + HLLC da < 1e-14 (Sod en reposo y un caso suave); traslación periódica da 0; una constante `δ` da `δ / S` con `S` calculada a mano en Sod en reposo; independencia de la resolución al refinar una función constante a trozos;
    - positividad: `rho < 0`, `p < 0` con `rho > 0`, `NaN` e `inf`;
    - `summarize`: grupos, estadísticos, fracciones y error de forma.
  - `ROADMAP.md`: las dos decisiones pendientes de la Fase 4 quedan resueltas, y E7 pasa a sólo CPU.
- **Verificación / Errores detectados:**
  - Comprobación sobre `test_256.npz`: el solver da `ε_cons` ≤ 3.6e-16 y positividad del 100 %. **Referencia para E2–E7:** la predicción trivial `UT ≈ U0` tiene un L2 relativo medio de 0.50 (0.71 en la familia A).
  - Coste medido antes de planificar: ~5 s por época con 1000 muestras en CPU, prácticamente igual para `n_modes` de 16 a 64.
  - Test de mutación con 4 fallos: escala `|∫q(0)|` (3 tests fallan), deriva escalada con `Nx` (1) y L2 por canal normalizado con la norma global (4), detectados. **Sobrevivió** quitar la comprobación de finitud en `positivity_report`: un `NaN` ya da `p_min = NaN` y la comparación falla igual, así que el test no la distinguía. El caso que sí escapa es `E = inf`, que da `p = +inf > 0`. Se añadió al test y ahora se detecta.
  - `pytest`: 225 passed (209 anteriores + 16 nuevos).

### [2026-12-09] - Fase 4.2: ejecutor de experimentos y E2 (tamaño del conjunto de entrenamiento)
- **Prompt / Objetivo:** Ejecutor común de los experimentos y E2 con `N` = 100, 300 y 1000. Decisiones del usuario:
  - (a) una subcarpeta por entrenamiento, con `predictions.npz` y `model.pt` estándar, y un único `metrics.json` en la raíz del experimento;
  - (a) el mismo número de pasos del optimizador (6400) para todos los tamaños.
- **Cambios producidos:**
  - `src/training/experiments.py` (nuevo):
    - `BASE_MODEL` (`n_modes = 32`, 64 canales, 4 capas) y `BASE_TRAIN` (Adam, lr 1e-3, coseno, lotes de 32, semilla 0);
    - `load_split`, `epochs_for_steps` (1600, 640 y 200 épocas = 6400 pasos) y `evaluate_predictions` (métricas de la 4.1);
    - `run_training`: entrena, evalúa y guarda `model.pt` y `predictions.npz`;
    - `run_e2`: subconjuntos con las N primeras muestras (50/50) y la referencia de persistencia `U_pred = U0`.
  - `run_all.py`: etapa `--stage e2`, que lee `metrics.json` si existe (salvo con `--rerun`).
  - `tests/test_experiments.py` (nuevo, 18 tests con `Nx = 32`): presupuesto de pasos mínimo, persistencia que conserva exactamente con su L2 calculado a mano, checkpoint que reproduce `U_pred` bit a bit, reproducibilidad con semilla, aprendizaje de una traslación periódica, subconjuntos y presupuesto de `run_e2` (con `monkeypatch`).
  - `results/E2_dataset_size/metrics.json` (versionado). Los `model.pt` y `predictions.npz` quedan fuera de Git.
- **Verificación / Errores detectados:**
  - **Tests ajustados durante la verificación (no eran fallos del código):**
    - el checkpoint recargado difería en 2e-7 porque el test evaluaba por lotes y `evaluate_model` lo hace muestra a muestra; en float32 la FFT por lotes redondea distinto. Ahora se compara muestra a muestra;
    - la traslación periódica no se aprendía en 120 pasos con lr 1e-3 (pérdida 0.87). Se midieron tres configuraciones y se fijó lr 1e-2 (pérdida 0.09).
  - Test de mutación con 5 fallos: épocas mal calculadas, últimas N muestras en lugar de las primeras, `ε_cons` frente a `UT` y sin semilla, detectados. **Sobrevivió** usar `UT` como predicción de persistencia: con `UT = roll(U0)` ambas conservan los totales. Se añadió la comprobación de su L2 calculado a mano y ahora se detecta.
  - `pytest`: 243 passed.
  - **Resultados de E2** (`test_256`, 200 muestras; L2 relativo medio global / familia A / familia B):
    - persistencia: 0.501 / 0.712 / 0.291;
    - `N = 100`: 0.247 / 0.361 / 0.132;
    - `N = 300`: 0.183 / 0.295 / 0.071;
    - `N = 1000`: **0.111 / 0.188 / 0.033**.

    El error cae aproximadamente como `N^-0.35` y no se satura en `N = 1000`. La familia A (choques fuertes y discontinuidades) es unas 6 veces más difícil que la B.
  - Conservación: `ε_cons` medio de 1.7e-2 (`rho`), 8.3e-3 (`rho u`) y 1.4e-2 (`E`) con `N = 1000`, y baja con `N` (5.4e-2 con `N = 100`). El FNO no conserva por construcción.
  - **Hallazgo (positividad):** con `N = 1000`, 11 de 200 predicciones (5.5 %) son no físicas, todas de la familia A: 11 con `p < 0` y 2 también con `rho < 0`. Son muestras cuya verdad tiene presiones muy bajas (`p_min` entre 0.01 y 0.15). La fracción baja con `N` (13 % con `N = 100`, 9 % con `N = 300`). Es relevante para E6 (Lax y Shu-Osher) y para el informe.
  - Sobreajuste: la pérdida final de entrenamiento (en el espacio normalizado) es 0.012 con `N = 100` frente a 0.055 con `N = 1000`, mientras que el error de test es el contrario. Con pocos datos, el modelo memoriza.
  - Tiempos en CPU: entre 958 y 1184 s de entrenamiento por modelo y entre 8 y 12 ms de inferencia por muestra, frente a 0.08 s del solver en 256 celdas (datos para E7).

### [2026-12-09] - Fase 4.3: E3 (modos de Fourier), métricas de Gibbs y nitidez
- **Prompt / Objetivo:** E3 con `k_c` = 8, 16 y 32 (`n_modes` = 16, 32, 64), `N = 1000`. Decisiones del usuario:
  - métricas 1 + 2: cociente de variación total y sobreoscilación local junto a los choques;
  - reutilizar el modelo `n1000` de E2 para `n_modes = 32`;
  - los 3 archivos en un solo turno;
  - tras la validación, la ventana de la sobreoscilación se define como **longitud física** `δ = 0.078`.
- **Cambios producidos:**
  - `src/evaluation/metrics.py`:
    - `total_variation_ratio`: `TV(pred)/TV(true)` periódica de `rho` y `p`;
    - `shock_centers`: choques de la verdad con el criterio de `audit.py`, incluido el desempate del Error 15;
    - `shock_overshoot`: el peor choque de cada muestra, con ventana `round(δ·Nx)` y `NaN` si no hay choques;
    - `_stats` ignora los `NaN` y añade `n_valid`.
  - `src/training/experiments.py`: `gibbs_report` y `run_e3`. `run_e3` reutiliza un run sólo si coinciden modelo, entrenamiento y `N`; si no, lanza `ValueError`. Guarda también la verdad frente a sí misma como control.
  - `run_all.py`: etapa `--stage e3`.
  - Tests: `tests/test_metrics.py` (+14) y `tests/test_experiments.py` (+5). Cubren:
    - la constante de Wilbraham-Gibbs (≈ 0.0895) en un escalón truncado con `k_c` = 8, 16 y 32;
    - la independencia de la resolución (256 frente a 1024);
    - sobrepicos y picos colocados a mano con su valor exacto, y el peor de dos choques;
    - la media móvil, que no aumenta la variación total (cociente ≤ 1);
    - `NaN` sin choques y ventana degenerada;
    - en `run_e3`: reutilización, rechazo de configuraciones distintas y que las métricas salen de las predicciones del run reutilizado.
  - `results/E3_fourier_modes/metrics.json` (versionado).
- **Verificación / Errores detectados:**
  - **Error 18 (ventana de Gibbs ciega para `k_c` bajo):** la primera versión usaba una ventana fija de ±8 celdas, elegida sin justificar. La validación con un escalón truncado dio sobreoscilación **0** con `k_c = 8`, frente al 0.09 teórico. El primer lóbulo de Gibbs está a `Nx/(2 k_c)` = 16 celdas del salto, fuera de la ventana: E3 no habría visto el fenómeno justo donde es más ancho. Además, una ventana en celdas se encoge físicamente al refinar, lo que habría falseado E4. Se barrieron ventanas de 8 a 32 celdas: desde 16, los tres `k_c` dan el valor teórico. El usuario aprobó `δ = 0.078`, es decir 1.25 · 1/16, o ±20 celdas en 256. Si se vuelve a la ventana fija de 8 celdas, fallan 7 tests.
  - Tres errores propios en los tests, ninguno en el código:
    - el pico de densidad no actualizaba `rho u`;
    - el helper de truncado indexaba el eje del lote;
    - se esperaba sobreoscilación en una traslación pura, que nunca se sale del rango local.
  - Test de mutación con 8 fallos: ventana fija, variación total no periódica, sensor sin compresión, `NaN` no filtrados, reutilización sin comprobar y `k_c` mal calculado, detectados. **Sobrevivió** cambiar "peor choque" por "media de los choques", porque todas las muestras de los tests tenían un solo choque. Se añadió un caso con dos choques y ahora se detecta.
  - `pytest`: 262 passed.
  - **Resultados de E3** (`test_256`, 200 muestras, todas con al menos un choque; `k_c` = 8 / 16 / 32):
    - L2 medio: 0.1108 / 0.1105 / 0.1118. **El error no depende de `k_c`** (las diferencias, ~1 %, están por debajo de la variabilidad esperable entre semillas, que no se ha medido);
    - pérdida final de entrenamiento: 0.063 / 0.055 / 0.047. Más modos ajustan mejor el entrenamiento pero no el test (sobreajuste leve);
    - sobreoscilación mediana de `p`: 0.092 / 0.080 / 0.089. Es del orden de la constante de Gibbs (0.0895) y no baja con `k_c`, como predice la teoría: truncar más alto estrecha las oscilaciones pero no reduce su amplitud;
    - TV mediana de `p`: 1.041 / 1.040 / 1.032 (familia A: 1.16–1.20; familia B: 1.005–1.018);
    - fracción física: 93.0 / 94.5 / 93.5 %. Conservación de `rho`: 1.8e-2 / 1.7e-2 / 1.3e-2;
    - coste: 198 723 / 329 795 / 591 939 parámetros, 881 / 1184 / 1380 s de entrenamiento y 6.5 / 11.8 / 18.0 ms de inferencia por muestra.
  - Interpretación: en el FNO, `k_c` sólo trunca la parte espectral de cada capa. El camino local (`W`) y las no linealidades generan frecuencias por encima de `k_c`, así que la resolución de salida no queda limitada a `k_c`. Esto explica que `k_c = 8` ya resuelva los choques igual de bien.
  - En la familia A, la sobreoscilación de `rho` tiene mediana 0.24 y p95 de hasta 1.8. Valores mayores que 1 aparecen cuando el salto local de la verdad es pequeño (choques débiles) y el error de la predicción es grande, por ejemplo una discontinuidad de contacto desplazada dentro de la ventana. Por eso conviene reportar la mediana.

### [2026-12-09] - Fase 4.4: E4 (superresolución sin reentrenar)
- **Prompt / Objetivo:** Evaluar en `test_512` y `test_1024` los modelos entrenados en 256, sin reentrenar. Decisión del usuario: opción (a), evaluar los tres modelos de E3 (`k_c` = 8, 16, 32).
- **Cambios producidos:**
  - `src/training/experiments.py`:
    - `load_trained_model`: configuración más `model.pt`, en modo de evaluación;
    - `upsample_repeat`: repite cada celda en la malla fina, conservando las medias;
    - `run_e4`: comprueba que las semillas están alineadas y que las mallas son múltiplos; evalúa cada modelo en cada malla y guarda `<run>/nx<Nx>/predictions.npz`; calcula las métricas físicas y las de Gibbs; añade dos referencias:
      - **solver repetido:** la verdad en 256 repetida, que es el suelo debido a que la verdad cambia al refinar;
      - **FNO repetido:** la predicción en 256 repetida, frente a la que se mide si la evaluación directa aporta algo.
  - `run_all.py`: etapa `--stage e4`, que localiza el modelo de `k_c = 16` en `E2/n1000` mediante `reused_from`.
  - `tests/test_experiments.py` (+6):
    - `upsample_repeat`: conserva los totales y la media por bloques lo invierte;
    - suelo 0 si la verdad fina es la gruesa repetida, y valor a mano con una oscilación de rejilla añadida;
    - el checkpoint recargado reproduce las predicciones bit a bit;
    - salidas de `run_e4` y coincidencia con la evaluación original en la malla de entrenamiento;
    - `fno_repeat` frente a un valor calculado a mano;
    - rechazo de semillas no alineadas, mallas no múltiplos o malla de entrenamiento ausente;
    - un operador de salida constante (pesos a 0) predice lo mismo en 32, 64 y 128 celdas.
  - `results/E4_superresolution/metrics.json` (versionado).
- **Verificación / Errores detectados:**
  - Dos ajustes en los tests, ninguno en el código:
    - comparar los totales de la malla repetida con igualdad exacta falla por un redondeo de 1e-17 en la media; se pasó a tolerancia 1e-14;
    - la comparación del JSON releído fallaba porque las funciones suaves de prueba no tienen choques: la sobreoscilación es `NaN` y `NaN != NaN`. Se compara el JSON serializado.
  - Test de mutación con 6 fallos: `tile` en lugar de `repeat`, semillas sin comprobar, suelo con `U0`, sin cargar pesos y sin modo de evaluación, detectados. **Sobrevivió** calcular `fno_repeat` con la predicción fina directa: en el operador constante ambas coinciden. Se añadió la comprobación con un valor a mano en el modelo entrenado y ahora se detecta.
  - `pytest`: 268 passed. E4 completo en unos 2 min (sólo inferencia).
  - **Resultados de E4** (200 muestras; L2 relativo medio en 256 / 512 / 1024):
    - suelo del solver repetido: — / 0.026 / 0.038 (familia A: 0.039 / 0.057; familia B: 0.013 / 0.019);
    - `k_c = 8`: 0.1108 / 0.1178 / 0.1228 (FNO repetido: 0.1186 / 0.1237);
    - `k_c = 16`: 0.1105 / 0.1180 / 0.1231 (FNO repetido: 0.1186 / 0.1238);
    - `k_c = 32`: 0.1118 / 0.1191 / 0.1241 (FNO repetido: 0.1198 / 0.1249).
  - Conclusiones:
    - **El FNO generaliza a mallas más finas sin reentrenar:** de 256 a 1024 el error crece un 11 % (0.111 → 0.123), del orden del suelo debido a que la propia verdad cambia al refinar;
    - **la evaluación directa es mejor que repetir la predicción gruesa en los 3 modelos, en las 2 mallas y en las 2 familias, pero por poco:** un 0.5 % relativo global y un 3 % en la familia B (0.0394 frente a 0.0407 con `k_c = 16` en 1024). El FNO en la malla fina se comporta como una interpolación suave de su predicción gruesa; no añade estructura de escala fina que no haya aprendido;
    - un `k_c` más alto no mejora la superresolución;
    - la fracción física (93–94.5 %) y `ε_cons` no cambian con la malla. La sobreoscilación mediana de `p` baja ligeramente (0.080 → 0.074 con `k_c = 16`), igual que en la referencia repetida;
    - inferencia por muestra en CPU: 7.2 / 10.7 / 15.7 ms con `k_c = 16`, frente a 0.08 / 0.20 / 0.55 s del solver (dato para E7).

### [2026-12-09] - Fase 4.5a: código y tests de E5 (directo frente a autorregresivo)
- **Prompt / Objetivo:** Implementar E5. Decisiones del usuario, todas en la opción (a):
  - `n` ∈ {2, 5, 10}, con el directo (`n1000` de E2) como `n = 1`;
  - el mismo presupuesto de 6400 pasos del optimizador;
  - entrenamiento de un paso, con cada par independiente.

  Los resultados irán en la 4.5b, cuando termine el entrenamiento.
- **Cambios producidos:**
  - `src/training/experiments.py`:
    - `trajectory_pairs`: pares con `Δt = T/n` a partir de las instantáneas de `U_traj`;
    - `rollout`: aplica el modelo `n` veces, muestra a muestra, sin cortar los estados no físicos, y mide el tiempo total;
    - `_growth`: L2 frente a `U_traj`, `ε_cons(E)` y fracción física en cada paso;
    - `run_e5`: guarda `predictions.npz` con las claves estándar más `U_rollout`.
  - `run_all.py`: etapa `--stage e5`.
  - `tests/test_experiments.py` (+6):
    - índices de `trajectory_pairs` con `n` = 1, 5 y 10, y rechazo de `n` que no divide a 10;
    - despliegue con un paso exacto (traslación de una celda): el estado `k` es exactamente `roll(U0, k)`;
    - despliegue igual a llamadas sucesivas;
    - crecimiento nulo para el despliegue exacto y valor a mano para la persistencia;
    - presupuesto, formas y consistencia de `run_e5`; inclusión del directo y rechazo si sus predicciones no cuadran.
- **Verificación / Errores detectados:**
  - Prueba rápida: en la primera ejecución el test estaba recortado a 20 muestras y las predicciones del directo eran de 200. `run_e5` lanzó el error de forma, que es el comportamiento correcto; el fallo era de la prueba.
  - Test de mutación con 6 fallos (objetivo igual a la entrada, índices equivocados, reiniciar desde `U0`, instantánea de referencia equivocada, presupuesto con `N` en lugar de pares y penúltimo estado como predicción): todos detectados.
  - `pytest`: 274 passed.

### [2026-12-09] - Fase R1a: figura conjunta de E2–E4 para el informe
- **Prompt / Objetivo:** El usuario pidió ir redactando los resultados de E2–E4 en el informe mientras E5 entrena. Se aprobó dividirlo en R1a (figura) y R1b (texto).
- **Cambios producidos:**
  - `src/evaluation/figures.py`:
    - `select_shock_zoom`: regla fijada antes de ver la figura; la muestra de la familia A con el error mediano del modelo base y su choque de mayor salto de presión;
    - `plot_fno_e2_e4` y `make_fno_e2_e4_figure`: (a) L2 frente a `N` con la persistencia; (b) detalle de `p` junto al choque con `k_c` = 8, 16 y 32; (c) L2 frente a `N_x` con la evaluación directa, el FNO repetido y el suelo del solver.
  - `run_all.py`: la etapa `e4` dibuja la figura. Si faltan los datos o los `predictions.npz` (fuera de Git), el panel (b) queda vacío con un aviso.
  - `results/figures/fno_e2_e4.pdf`.
  - `tests/test_figures.py` (nuevo, 3 tests): la regla de selección con errores conocidos; la figura sin predicciones; la figura determinista byte a byte.
- **Verificación / Errores detectados:**
  - **Revisión visual:** la primera versión tenía la leyenda encima de los datos en (b) y (c), las líneas de persistencia sin etiqueta y ejes logarítmicos con una sola marca. Se corrigió con una leyenda común (color = familia, estilo = tipo de curva), marcas `0.03, 0.1, 0.3` y la distancia al choque en (b), porque la ventana cruzaba el borde periódico.
  - El validador de paleta de la guía de visualización no se pudo ejecutar (no hay `node`). Se mantiene la paleta de E1 con codificación redundante: marcador, estilo de línea y color.
  - Test de mutación con 3 fallos: muestra de mayor error en lugar de la mediana y primer choque en lugar del mayor, detectados. **Sobrevivió** ignorar la familia: con los errores sintéticos iniciales, la mediana global coincidía con la de la familia A. Se cambiaron los errores de la familia B para que no coincidan y ahora se detecta.
  - **Hallazgo para el texto:** en la muestra elegida (test 2, choque en la celda 234), el error del FNO lo domina el **desplazamiento del choque** (~3 celdas), más que la sobreoscilación de Gibbs.
  - `pytest`: 277 passed.

### [2026-12-09] - Fase R1b: redacción de E2, E3 y E4 en el informe
- **Prompt / Objetivo:** Redactar las secciones E2–E4 de `report/informe.tex` con el formato de E1 (Objetivo, Montaje, Resultados y Conclusión) y la figura `fno_e2_e4.pdf`, mientras E5 entrena.
- **Cambios producidos:** `report/informe.tex` (editado sólo con el editor, por la regla del Error 17) y `report/informe.pdf`:
  - tabla de la introducción: E3 pasa a "`k_c` = 8, 16 y 32" y E7 a "Tiempos en CPU";
  - **incoherencias corregidas, heredadas de decisiones de la Fase 4:**
    - la ecuación de `ε_cons` (sección 2.5) normalizaba con `|∫q(0)|`; ahora usa `S_q` (`∫|q(0)|` para `rho` y `E`, `∫rho0(|u0| + c0)` para `rho u`) y explica por qué;
    - el apéndice A decía que E3 usa `k_c` = 4, 8, 16; ahora dice `k_c` = 8, 16, 32 (`n_modes` = 16, 32, 64);
  - E2: párrafo de configuración común para E2–E7 (modelo, entrenamiento, métricas y persistencia), tabla `tab:e2` y la figura `fig:fno`;
  - E3: definición de las métricas de Gibbs (TV y sobreoscilación con `δ = 0.078`, calibrada con la constante de Wilbraham-Gibbs) y tabla `tab:e3`. No se citan los tiempos de inferencia de E3, que se midieron con la máquina cargada por los entrenamientos: E3 dio 6.5 / 11.8 / 18.0 ms y E4, en reposo, 6.2 / 7.2 / 8.8 ms para los mismos modelos. Se dejan para E7;
  - E4: el suelo del solver repetido, la referencia del FNO repetido y la tabla `tab:e4`.
- **Verificación / Errores detectados:**
  - Todas las cifras del texto se tomaron de los `metrics.json` de E2–E4 con un script de lectura, sin transcribirlas a mano desde el chat.
  - **Hallazgo para E7:** los tiempos de inferencia de E3 y E4 para los mismos modelos difieren casi un factor 2. Hay que medirlos con la máquina en reposo, varias repeticiones y calentamiento.
  - Compilación con `pdflatex` (3 pasadas): sin avisos, `Overfull` ni referencias sin resolver. El PDF tiene 16 páginas. El cuerpo llega a la página 8 (E2 en la 6, E3 en la 6–7 y E4 en la 8), así que quedan unas 2 páginas para E5–E7 y las conclusiones.

### [2026-12-09] - Fase R1c: introducción recortada; E2–E4 con el "qué" y el "por qué" de cada experimento
- **Prompt / Objetivo:** El usuario pidió que quede muy claro qué se hace en cada experimento y, sobre todo, por qué, recortando la introducción si hacía falta espacio (él completará lo que falte).
- **Cambios producidos:** `report/informe.tex` (sólo con el editor) y `report/informe.pdf`:
  - introducción:
    - se quitan el párrafo de motivación nuclear (queda una frase de contexto) y el de organización del documento;
    - el párrafo de operadores neuronales y FNO queda en 4 líneas, con remisión al apéndice A;
    - se mantiene el párrafo de por qué Euler es difícil;
    - la tabla de experimentos pierde la columna "Variable barrida" y cada pregunta se reformula de forma explícita;
  - E2–E4: el Objetivo se divide en "Qué se mide" y "Por qué", y el Montaje se reescribe paso a paso:
    - E2: el `N` es la inversión inicial que entra en `N*` (E7); la forma de la curva dice si faltan datos o falta modelo; por qué se fija el número de pasos y no las épocas;
    - E3: el conflicto entre el espectro `1/k`, la resolución, los parámetros y el sobreajuste; por qué el FNO no tiene por qué comportarse como una serie truncada; qué miden TV y la sobreoscilación, en lenguaje llano y en una lista;
    - E4: por qué la invarianza de discretización distingue al FNO de una CNN, y su utilidad práctica; para qué sirven el suelo y la referencia "repetida", en una lista;
  - figuras de E1 con `[htb]` en lugar de `[h]`.
- **Verificación / Errores detectados:**
  - Al releer el texto se corrigió una imprecisión propia: el suelo de E4 se describía como "la solución exacta en 256", cuando es la solución **del solver** en 256 repetida.
  - Al subir el texto tras el recorte, las dos figuras de E1 con `[h]` ya no cabían en su sitio y LaTeX avisaba `h → ht`. Se cambió a `[htb]` sin tocar el contenido.
  - Compila sin avisos, `Overfull` ni referencias rotas (16 páginas). El recorte de la introducción (~0.45 páginas) compensa lo añadido en E2–E4: E4 termina a mitad de la página 8, la bibliografía cae en la 9 y quedan unas 2 páginas para E5–E7 y las conclusiones. Se revisó la maquetación de las páginas 5–9 en imagen.

### [2026-12-09] - Fase 4.5b: resultados de E5 (directo frente a autorregresivo)
- **Prompt / Objetivo:** Entrenar los modelos autorregresivos de E5 (`n` = 2, 5, 10) con `python run_all.py --stage e5` y analizar los resultados.
- **Cambios producidos:** `results/E5_direct_vs_autoregressive/metrics.json` (versionado). Los `model.pt` y los `predictions.npz` (con `U_rollout`) quedan fuera de Git.
- **Verificación / Errores detectados:**
  - Entrenamiento: 975 / 922 / 911 s con 102 / 41 / 21 épocas sobre 2000 / 5000 / 10000 pares (6400 pasos en todos). Ningún despliegue llegó a `NaN` (no aparece `n_valid`).
  - **Resultados de E5** (`test_256`; L2 relativo medio en `T`, global / familia A / familia B; fracción física):
    - directo (`n = 1`): 0.1105 / 0.188 / 0.033; 94.5 %;
    - `n = 2`: 0.0751 / 0.128 / 0.022; 97.5 %;
    - `n = 5`: **0.0709 / 0.124 / 0.018**; 98.0 %;
    - `n = 10`: 0.0847 / 0.147 / 0.022; 97.5 %.
  - **El esquema autorregresivo es mejor que el directo** (−36 % con `n = 5`). La dependencia en `n` tiene forma de U: cada paso es un mapeo más corto y más fácil (error tras el primer paso: 0.053 / 0.029 / 0.026), pero el error se acumula de forma casi lineal a lo largo del despliegue (`n = 10`: de 0.026 a 0.085), así que con 10 pasos la acumulación ya pesa más que la ventaja.
  - La fracción física mejora (94.5 → 97.5–98 %) y la estabilidad es buena: no hay explosiones en 10 pasos. `ε_cons` crece con los pasos (`E`: de 2.8e-3 a 2.1e-2 con `n = 10`) y en `T` queda del orden del directo (1.2–2.1e-2 frente a 1.4e-2).
  - Sobreoscilación mediana de `p` en `T`: 0.058–0.069, frente a 0.080 del directo.
  - **Factor de confusión para el informe:** los modelos autorregresivos usan las instantáneas intermedias de `U_traj`, que salen gratis de las mismas 1000 simulaciones del solver, pero dan `n` veces más pares de entrenamiento distintos. Con el mismo coste de solver y de optimizador, ven más información que el directo, y eso puede explicar parte de la mejora.
  - Inferencia (tiempo total del despliegue): 11.8 / 20.1 / 36.4 / 75.1 ms, que crece con `n` (dato para E7; hay que volver a medirlo en reposo).

### [2026-12-09] - Fase R2: redacción de E5 en el informe
- **Prompt / Objetivo:** Redactar la sección E5 mientras se entrena E6. Decisión del usuario: opción (a), sólo texto y tabla, sin figura, para ahorrar espacio para E6 y E7.
- **Cambios producidos:** `report/informe.tex` (sólo con el editor) y `report/informe.pdf`:
  - Objetivo dividido en qué se mide y por qué: dos efectos opuestos (pasos más fáciles frente a acumulación del error y entradas fuera de distribución a partir del segundo paso);
  - Montaje: pares a partir de las instantáneas intermedias, mismo presupuesto, entrenamiento de un paso y despliegue sin corregir estados no físicos;
  - tabla `tab:e5` (L2 global y por familia, fracción física y `ε_cons(E)`), sin tiempos, que van a E7;
  - Resultados con la forma de U en `n`, el crecimiento casi lineal del error, la estabilidad y la positividad, y la advertencia de que los modelos autorregresivos ven `n` veces más pares distintos.
- **Verificación / Errores detectados:**
  - Las cifras salen de `results/E5_direct_vs_autoregressive/metrics.json`.
  - Compila sin avisos ni referencias rotas (17 páginas) y se revisó la maquetación en imagen.
  - **Aviso de extensión:** E5 termina en la página 9 y la bibliografía pasa a la 10, así que **sólo queda ~1 página para E6, E7 y las conclusiones**. Casi seguro habrá que recortar E1–E5 para no pasar de 10 páginas.

### [2026-12-09] - Fase 4.6: E6 (variables de entrada y casos fuera de distribución)
- **Prompt / Objetivo:** E6 con las dos decisiones en la opción (a):
  - sólo cambia la entrada (`W(0) → U(T)` frente a `U(0) → U(T)`);
  - en los casos OOD se evalúan el directo conservativo, el directo primitivo y el autorregresivo con `n = 5`, con la persistencia como referencia.

  Además, la sobreoscilación se guarda en el JSON pero no se cita en el informe para los casos OOD.
- **Cambios producidos:**
  - `src/training/experiments.py`:
    - `ood_case_report`: métricas de una sola predicción, sin resumir;
    - `run_e6`: entrena el modelo primitivo, lo compara con el base en `test_256` y evalúa los cuatro modelos en Sod, Lax y Shu-Osher. Guarda `ood_predictions.npz`, con claves `<caso>__<modelo>`.
  - `run_all.py`: etapa `--stage e6`, que reutiliza `E2/n1000` y `E5/n5`.
  - `tests/test_experiments.py` (+2):
    - `ood_case_report` con la predicción exacta y con `p = −0.1` puesta a mano;
    - `run_e6` con `train_model` interceptado: el modelo primitivo se entrena con `W(0)`; sus predicciones de test y OOD coinciden bit a bit con el modelo guardado evaluado con `W`; `ε_cons` se refiere a `U(0)`; el autorregresivo coincide con un despliegue manual; las claves y el JSON son correctos.
  - `results/E6_ood_and_variables/metrics.json` (versionado).
- **Verificación / Errores detectados:**
  - Test de mutación con 6 fallos: entrenar con `U`, OOD primitivo con `U`, autorregresivo con 1 paso, `ε_cons` frente a `UT` y métricas del base sobre `UT`, detectados. **Sobrevivió** evaluar el test del primitivo con `U` en lugar de `W`: el test sólo comprobaba la conservación de las predicciones guardadas. Se añadió la comparación bit a bit con el modelo evaluado con `W(0)` y ahora se detecta.
  - **Limitación de la métrica:** en Shu-Osher, la sobreoscilación da valores absurdos (39 en la persistencia, 10 en el directo). La verdad tiene muchos choques débiles en la zona oscilante y la división por un salto local pequeño la dispara (ya se vio con los choques débiles en E3). No se usa para los casos OOD.
  - `pytest`: 279 passed. Entrenamiento del primitivo: 891 s.
  - **Resultados de E6 (entrada):** primitiva frente a conservativa en `test_256`:
    - L2 medio 0.1116 frente a 0.1105 (mediana 0.068 frente a 0.078);
    - familia A 0.191 frente a 0.188; familia B 0.032 frente a 0.033;
    - fracción física 94.5 % en ambos;
    - `ε_cons` del mismo orden.

    **La representación de entrada no cambia el resultado** dentro de la distribución.
  - **Resultados de E6 (OOD)**, L2 relativo (persistencia / directo `U` / directo `W` / autorregresivo `n = 5`):
    - Sod: 0.702 / 0.065 / 0.051 / **0.048**. Está dentro de los rangos de entrenamiento y sale mejor que la media del test;
    - Lax: 1.060 / **0.240** / 0.248 / 0.262. Extrapolación en amplitud (`p = 3.5 > 2`): el error se duplica respecto al test y el primitivo tiene un error del 48 % en `rho`;
    - Shu-Osher: 1.617 / 0.700 / 0.717 / **0.600**. Fuera de distribución en estados y en estructura: los tres fallan. El directo conservativo es **no físico** (`rho_min = −1.26`, `p_min = −0.21`, TV de `p` = 4.9, con oscilaciones espurias fuertes); el primitivo sigue siendo físico pero suavizado (TV = 0.81); el autorregresivo es el menos malo, pero pierde la conservación (`ε_cons(rho) = 0.46`).
  - Fuera de distribución, la conservación se degrada de forma marcada (hasta 0.2–0.46 en el autorregresivo), frente a ~1e-2 dentro de la distribución.

### [2026-12-09] - Fase 4.7: E7 (coste en CPU y punto de equilibrio N*)
- **Prompt / Objetivo:** Medir los costes del solver y del FNO en CPU (no hay GPU) y calcular `N*`. Decisiones del usuario, ambas en la opción (a):
  - coste de los datos **real** (incluye las ejecuciones del detector de choques) como valor principal, dando también el **literal** (`N_train · C_solver`);
  - inferencia del FNO **muestra a muestra** como valor principal, y por lote como dato adicional.
- **Cambios producidos:**
  - `src/evaluation/timing.py` (nuevo):
    - `time_callable`: calentamiento, repeticiones, y mediana con cuartiles;
    - `breakeven`: `N* = (C_datos + C_entrenamiento)/(C_solver − C_FNO)`, o `inf` si el FNO no ahorra tiempo.
  - `src/training/experiments.py`: `run_e7`. Mide en una sola sesión el solver en 256, 512 y 1024; el detector (10 semillas de la familia B); y cada modelo muestra a muestra y por lote, contando las `n` llamadas del autorregresivo. Calcula `N*` en las cuatro combinaciones.
  - `run_all.py`: etapa `--stage e7`, con 6 modelos en 256 y el directo con `k_c = 16` también en 512 y 1024.
  - Tests: `tests/test_timing.py` (nuevo, 8 tests) y `tests/test_experiments.py` (+1, `run_e7` con solver, detector y modelo de coste fijo).
  - `results/E7_cost_breakeven/metrics.json` (versionado).
- **Verificación / Errores detectados:**
  - Dos defectos propios corregidos antes de los tests:
    - `run_e7` desactivaba los gradientes de forma global y no los reactivaba si algo fallaba; ahora usa `torch.no_grad()` en cada paso;
    - `run_all.py` cargaba tres veces el conjunto de entrenamiento (63 MB); ahora una.
  - **Test inestable:** la primera versión del test de `run_e7` comparaba tiempos reales de un modelo pequeño (~1 ms) y falló 1 de cada 3 veces al ejecutar la suite completa. Se sustituyó el modelo por uno de 5 ms fijos por llamada. La suite pasó 3 veces seguidas.
  - Test de mutación con 7 fallos: sin calentamiento, sin la rama de `inf`, sin `C_datos`, detector contado una vez, autorregresivo con 1 llamada y `C_solver` de la malla equivocada, detectados. **Sobrevivió** usar la media en lugar de la mediana, porque el valor atípico del test era pequeño y la media quedaba justo bajo el umbral. Se subió de 0.2 a 0.5 s y ahora se detecta.
  - `pytest`: 288 passed.
  - **Medición** (máquina en reposo; 20 condiciones iniciales; mediana de 5 repeticiones; PyTorch con 2 hilos y el solver de NumPy con 1):
    - solver: 80.3 / 190.1 / 463.7 ms en 256 / 512 / 1024. La desviación entre muestras es del 41 %, por el distinto número de pasos CFL de cada condición inicial;
    - datos: literal 80 s; real **261 s** (872 ejecuciones del detector, a 0.21 s cada una);
    - entrenamiento: 881 / 1184 / 1380 s (`k_c` = 8 / 16 / 32) y 975 / 922 / 911 s (autorregresivo `n` = 2 / 5 / 10). **Domina `N*`**;
    - FNO muestra a muestra en 256: 6.65 / 7.52 / 9.16 ms (×12.1 / ×10.7 / ×8.8 frente al solver); autorregresivo 15.9 / 37.9 / 74.6 ms (×5.1 / ×2.1 / ×1.1);
    - **`N*` real, muestra a muestra:**
      - `k_c = 8`: 15 495;
      - `k_c = 16`: 19 847 en 256, **8 010 en 512 y 3 202 en 1024**;
      - `k_c = 32`: 23 051;
      - autorregresivo: 19 177 / 27 881 / 203 407 (por lote: 16 008 / 16 327 / 18 118).
  - Conclusiones: el FNO compensa a partir de decenas de miles de simulaciones en 256 celdas, porque el ahorro por simulación (~73 ms) es pequeño frente a ~20 min de entrenamiento. Usarlo en mallas finas con el modelo de 256 (E4) baja `N*` a ~3200, porque el solver crece con `N_x^2` (por la CFL) y el FNO casi no crece. El autorregresivo con `n = 10` casi no ahorra nada muestra a muestra (×1.1). El lote multiplica por 4–5 el ahorro, pero no cambia mucho `N*` en los directos.

### [2026-12-09] - Fase R3a: recorte de las secciones 2 y 3 del informe
- **Prompt / Objetivo:** Liberar espacio para E6, E7 y las conclusiones sin tocar las explicaciones de E2–E5. Aprobados los recortes 1 y 2; la figura de Sod de E1 se deja como reserva.
- **Cambios producidos:** `report/informe.tex` (sólo con el editor, regla del Error 17) y `report/informe.pdf`:
  - **Sección 2:**
    - los apartados 2.2 (hiperbolicidad), 2.3 (soluciones débiles) y 2.4 (problema de Riemann) se funden en «Ondas y discontinuidades»;
    - se mantienen los autovalores, la forma integral (`eq:integral`, que usa 2.3), Rankine–Hugoniot, la condición de entropía en una frase y la definición del problema de Riemann con su doble papel.
  - **Sección 3:**
    - el solver exacto queda condensado a 5 líneas;
    - el apartado 3.3 (pruebas automáticas) se elimina y su contenido pasa a una frase al final de 3.2.
  - Las tablas de E3 y E4 pasan a `[htb]`: tras el recorte, LaTeX las movía y avisaba.
- **Verificación / Errores detectados:**
  - Compila sin avisos, `Overfull` ni referencias rotas; 16 páginas (antes 17).
  - Índice: E5 en la p. 8; E6, E7, Conclusiones y la bibliografía en la p. 9, que queda medio vacía. El apéndice A empieza en la p. 10, así que hay **~1,5 páginas libres** para E6, E7 y las conclusiones sin pasar de 10.
  - Se revisó la maquetación de todas las páginas del cuerpo en imagen.

### [2026-12-09] - Fase R3b: redacción de E6 y E7 en el informe
- **Prompt / Objetivo:** Redactar E6 y E7 con el mismo formato que E2–E5 (qué se mide y por qué, montaje, tabla, resultados y conclusión). En E7 se usa la conclusión equilibrada aprobada: no compensa en 1D con un solver barato, el balance mejora con un solver más caro, y las extrapolaciones a 2D/3D y GPU se marcan como no medidas.
- **Cambios producidos:** `report/informe.tex` (sólo con el editor) y `report/informe.pdf`:
  - E6: tabla `tab:e6` con el error L2 de la prueba y de Sod, Lax y Shu-Osher para la persistencia, el directo con entrada `U`, el directo con entrada `W` y el autorregresivo con `n = 5`; la predicción no física va marcada.
  - E7: ecuación `eq:nstar` y tabla `tab:e7` con 8 filas (costes, aceleración, entrenamiento y `N*`).
- **Verificación / Errores detectados:**
  - Las cifras salen de los `metrics.json` de E6 y E7. Al repasarlas se corrigió el coste del detector, de 181 s a 180 s (872 × 0,207 s).
  - Al redactar se corrigió también una afirmación mía anterior: el solver **no** escala medido como `N_x^2`. De 256 a 1024 celdas crece ×5,8, no ×16, probablemente porque en mallas pequeñas pesa el coste fijo de Python. En el texto se dan los factores medidos (solver ×5,8 y FNO ×1,7).
  - Compila sin avisos; 18 páginas.
  - **Exceso de extensión:** el cuerpo ocupa ahora 10 páginas completas y la bibliografía cae sola en la 11, con las conclusiones todavía pendientes. Hay que recortar ~0,6 páginas (R3c).

### [2026-12-09] - Fase R3c: recortes para el límite de páginas y conclusiones
- **Prompt / Objetivo:** Aplicar los cuatro recortes aprobados y escribir las conclusiones.
- **Cambios producidos:** `report/informe.tex` (sólo con el editor) y `report/informe.pdf`:
  1. Se quita la figura de perfiles de Sod de E1. Su descripción (rarefacción limpia, choque de unas 2 celdas, contacto de 4–6) queda en una frase de Resultados.
  2. Se quitan las columnas de `ε_cons` de las tablas de E2 y E5; los valores pasan al texto.
  3. El Montaje de E1 queda condensado: los estados, `x0` y `t` ya están en la tabla de Toro.
  4. La tabla de E4 se integra en el texto de Resultados.
  - **Conclusiones** nuevas:
    - cuatro puntos (precisión, invarianza de discretización, garantías físicas y coste);
    - un párrafo de respuesta a si compensa el FNO, con la conclusión aprobada (no compensa en este montaje 1D en CPU; el balance mejora con el coste del solver; 2D/3D y GPU, sin medir; papel de cribado rápido);
    - las extensiones naturales.
- **Verificación / Errores detectados:**
  - Ninguna referencia queda colgando a `fig:sod` ni a `tab:e4`. Compila sin avisos; 18 páginas.
  - **Sigue habiendo exceso:** las Conclusiones terminan en la p. 10, pero cinco de las seis referencias de la bibliografía pasan a la p. 11 (~0,25 páginas). Queda pendiente decidir si la bibliografía cuenta para el límite de 10 páginas y, si cuenta, cómo recuperar ese espacio.

### [2026-12-09] - Fase 4.8: notebook 04 (resultados de E2–E7) y cierre de la Fase 4
- **Prompt / Objetivo:** Escribir el notebook 04 completo en una sola tarea (el usuario renunció a partirlo en 4.8a/4.8b), pensado para alguien que no conoce el trabajo. Para cada experimento explica qué se quiere hacer, por qué, y qué implica el resultado para la evaluación del FNO.
- **Cambios producidos:**
  - `notebooks/04_resultados_E2_E7.ipynb` (nuevo, 26 celdas, ejecutado con las salidas guardadas, ~10 s). No entrena nada: lee `results/E*/metrics.json` y los `predictions.npz` locales, y usa `src/` (`relative_l2_by_variable`, `select_shock_zoom`, `conservative_to_primitive` y el estilo de `figures.py`). Contenido:
    - **Introducción para no especialistas:** las ecuaciones de Euler, qué es un FNO, los datos, las métricas, la persistencia como referencia y el modelo base.
    - **Bloque 0:** una muestra típica de cada familia (la de error mediano).
    - **E2:** curva de error frente a N por familia, con su pendiente, y el peor caso no físico.
    - **E3:** espectro del error frente a k_c (la figura que quedó pendiente en la 4.3) y detalle de un choque.
    - **E4:** el mismo choque evaluado en 256 y 1024 celdas, con el suelo y la referencia repetida.
    - **E5:** curvas de acumulación del error y despliegue paso a paso.
    - **E6:** perfiles de ρ y p en Sod, Lax y Shu-Osher con los tres modelos.
    - **E7:** curvas de coste acumulado con los N* marcados.
    - **Balance final:** tabla pregunta/respuesta y conclusión.
  - `ROADMAP.md`: Fase 4 marcada **[COMPLETADA]**, con un resumen de los resultados.
- **Verificación / Errores detectados:**
  - Primera ejecución: `KeyError` en E4, porque las métricas por malla cuelgan de `runs[...]["nx"]` y no directamente del modelo. Corregido.
  - Todas las cifras impresas coinciden con las del informe.
  - Al revisar las figuras se corrigieron cuatro afirmaciones del texto que no describían bien lo que se ve:
    - el peor caso no físico de E2 es un pico espurio de gran amplitud (p = −1,87), no un error pequeño que cruza el cero;
    - en E3 los tres k_c **no** colocan el choque en el mismo sitio: lo desplazan 3–6 celdas;
    - en E3, a partir de k ≈ 10 el espectro del error es tan grande como el de la señal. Es una consecuencia nueva y coherente con el desplazamiento del choque, y se añadió;
    - en la familia A hay pequeñas oscilaciones además del desplazamiento.
  - Arreglos de las figuras:
    - el despliegue de E5 no tenía leyenda para las curvas del solver;
    - las etiquetas de N* se solapaban.

### [2026-12-09] - Fase 5.1: figura del apéndice B desde `run_all.py` y limpieza de las figuras de E1
- **Prompt / Objetivo:** Que `run_all.py` regenere `dataset_overview.pdf`, que hasta ahora sólo generaba el notebook 03. Decisión 2 (a): dejar de generar las figuras de E1 que el informe ya no usa.
- **Cambios producidos:**
  - `src/evaluation/figures.py`: `MACH_OOD`, `shock_mach_samples`, `plot_mach_hist`, `plot_dataset_overview` y `make_dataset_overview_figure`, trasladadas desde el notebook 03 sin cambios de dibujo. `make_e1_figures` genera ahora sólo `e1_convergence.pdf`; `plot_toro_profiles` se mantiene para los notebooks.
  - `run_all.py`: la etapa `data` dibuja la figura también si los datos ya existen. La generación pasa a `_generate_data()`.
  - `notebooks/03_dataset_euler_diagnostico.ipynb`: el cálculo de Mach, el histograma y la figura final llaman a las funciones de `src/`, así que hay una sola fuente. Se volvió a ejecutar completo (18 s).
  - `results/figures/e1_sod_profiles.pdf` y `e1_test3_profiles.pdf` se eliminan de Git; `results/figures/` contiene exactamente las 4 figuras del informe.
  - `tests/test_figures.py` (+3):
    - Sod resuelto con el solver: el Mach estimado coincide con el exacto (1,6556) con un error menor del 2 %; contacto y rarefacción no cuentan como choques; un estado uniforme no aporta ninguno; la semilla de la familia B no entra en `mach0`;
    - la figura es determinista byte a byte;
    - `make_e1_figures` sólo escribe la figura de convergencia.
- **Verificación / Errores detectados:**
  - `dataset_overview.pdf` generado desde el notebook y desde `run_all.py --stage data` es **idéntico byte a byte** al anterior.
  - Test de mutación: se detectan incluir semillas de B en `mach0`, contar choques de todas las familias, generar de nuevo los perfiles de E1 y guardar sin metadatos deterministas. Sobrevive cambiar el orden de las claves de `machT`, que es una mutación equivalente (diccionario indexado por familia).
  - `pytest`: 291 passed.

### [2026-12-09] - Fase 5.2: figura del FNO de juguete (apéndice A) desde `run_all.py`
- **Prompt / Objetivo:** Que `run_all.py` regenere `fno_toy_superres.pdf`, que sólo generaba el notebook 02. Decisión 1 (a): entrenar una vez, guardar el resultado y dibujar desde lo guardado.
- **Cambios producidos:**
  - `src/training/experiments.py`: constantes `TOY_*`, `toy_diffusion_datasets` (los mismos datos que el notebook 02) y `run_toy_diffusion`, que entrena, evalúa en 128, 256 y 512 y guarda `model.pt`, `nx*/predictions.npz` y `metrics.json` en `results/toy_diffusion/`.
  - `src/evaluation/figures.py`: `plot_toy_superres` (el dibujo del notebook, sin cambios) y `make_toy_figure`. `plot_toy_superres` y `plot_dataset_overview` aceptan `close=False` y devuelven la figura.
  - `run_all.py`: etapa `--stage toy`, la primera de `all`; sólo reentrena con `--rerun` (unos 7 min).
  - Notebooks 02 y 03: la celda de la figura llama a la función de `src/`. Se volvieron a ejecutar completos.
  - `ROADMAP.md`: se anota la carpeta `results/toy_diffusion/`, que no está en la lista de `CLAUDE.md`.
  - Tests (+5):
    - `tests/test_experiments.py`: los datos del juguete son la solución exacta (cada modo se amortigua por `exp(-ν(2πk)²T)` con error < 1e-12, y la media se conserva) y coinciden en las tres mallas; `metrics.json`, medias, `superres_ratio` y predicciones son coherentes con un recálculo a mano; el `model.pt` recargado reproduce las predicciones bit a bit; dos ejecuciones con la misma semilla son idénticas.
    - `tests/test_figures.py`: la figura muestra la muestra de error mediano; `close` funciona; la figura es determinista.
- **Verificación / Errores detectados:**
  - `run_all.py --stage toy` reproduce exactamente el notebook 02: error de 2,087 / 2,088 / 2,089·10⁻³ en 128 / 256 / 512 y cociente de superresolución 1,0006. `fno_toy_superres.pdf` sale **idéntico byte a byte** al anterior, porque el entrenamiento en CPU es reproducible bit a bit.
  - **Defecto propio detectado al integrar:** las funciones de dibujo cierran la figura tras guardarla, así que al llamarlas desde los notebooks 02 y 03 la figura dejaba de mostrarse en línea. Se añadió `close=False`. Tras volver a ejecutar ambos notebooks, la figura se muestra y los PDF no cambian.
  - Test de mutación con 7 fallos: semilla de test distinta por malla, incluir la malla de entrenamiento en el cociente, `min` en lugar de `max`, sin semilla de pesos, predicciones guardadas alteradas, muestra de error mínimo en lugar de la mediana, y no cerrar nunca la figura. **Los 7 se detectan.**
  - `pytest`: 296 passed.

### [2026-12-09] - Fase 5.3: verificación final de reproducibilidad y cierre de la Fase 5
- **Prompt / Objetivo:** Comprobar el criterio de cierre de la Fase 5: `pytest && python run_all.py` reproduce todas las figuras sin intervención manual, y el informe compila limpio dentro del límite de páginas.
- **Cambios producidos:**
  - `report/informe.tex`: se elimina la macro `\pendiente`, que ya no se usa.
  - `ROADMAP.md`: Fase 5 marcada **[COMPLETADA]** con su resultado; se corrige la tarea 1, que decía que la figura del juguete sólo salía del notebook 02.
- **Verificación / Errores detectados:**
  - Se copió `results/figures/` a una carpeta temporal y se vació. `pytest && python run_all.py` (296 passed; ~1 min, porque todos los `metrics.json` existen y no se reentrena) regeneró las 4 figuras del informe (`dataset_overview`, `e1_convergence`, `fno_e2_e4`, `fno_toy_superres`), **idénticas byte a byte** a las versionadas, y `git status` quedó limpio.
  - `informe.tex` compila sin avisos, `Overfull` ni referencias rotas; 18 páginas. Las 4 figuras que incluye existen. Las Conclusiones terminan en la p. 10 del cuerpo y las Referencias empiezan en esa misma página; el límite se cumple, porque la bibliografía no cuenta.
  - La bitácora tiene 57 entradas y 18 errores numerados (el mínimo exigido es 5), además de los defectos documentados en las entradas de las Fases 4 y 5.
