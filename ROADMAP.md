# ROADMAP — Tarea 14b: Operador Neuronal de Fourier (FNO) para Ecuaciones de Euler 1D

## 1. Arquitectura de Notebooks (Filosofía de Aprendizaje por Bloques)
En lugar de un único notebook monolítico, `notebooks/` se divide en cuadernos cortos y autocontenidos que importan la lógica desde `src/`:

* `notebooks/01_solvers_fv_juguete.ipynb`: Validación paso a paso del solver exacto de Riemann y de MUSCL-Hancock + HLLC sobre problemas clásicos de Toro (ej. tubo de choque de Sod), visualizando conservación de masa, momento y energía.
* `notebooks/02_fno_juguete_difusion.ipynb`: Prototipo de FNO 1D sobre la ecuación de difusión 1D ($\partial_t u = \nu \partial_{xx} u$) periódica para comprobar superresolución sin reentrenar y entender el truncamiento de modos de Fourier antes de pasar a choques.
* `notebooks/03_dataset_euler_diagnostico.ipynb`: Auditoría estadística de las dos familias de condiciones iniciales aleatorias para Euler 1D (Riemann aleatorios y perturbaciones suaves que desarrollan choques), positividad ($\rho > 0, p > 0$) y ausencia de `NaN`.
* `notebooks/04_euler_fno_resultados.ipynb`: Análisis visual de los experimentos E2–E7 (oscilaciones de Gibbs junto a choques, conservación $\epsilon_{\text{cons}}$, positividad, generalización OOD y punto de equilibrio $N^*$).

---

## 2. Fases de Desarrollo y Hitos (Checks)

### Fase 0: Preparación del Repositorio y Contratos [COMPLETADA]
* **Objetivo:** Estructura base, `.gitignore` y definiciones de datos inmutables en `src/state.py`.
* **Criterio de cierre:** `pytest tests/test_state.py` pasa al 100%.

### Fase 1: Solvers Numéricos de Referencia (`src/solvers/`) + Base del Informe [COMPLETADA]
* **Objetivo:** Disponer de un generador de verdad terreno verificado a precisión de máquina.
* **Tareas:**
  1. **Solver Exacto de Riemann (Tarea 4):** Implementar el solver exacto de Toro para gas ideal ($\gamma = 1.4$) en `src/solvers/exact_riemann.py` (implementación y tests en turnos separados).
  2. **Solver de Volúmenes Finitos (Tarea 5):** Implementar esquema de segundo orden MUSCL-Hancock con limitador de pendiente y flujo HLLC en dominio periódico en `src/solvers/muscl_hllc.py`.
  3. **Experimento E1 (Verificación):** Contrastar MUSCL-Hancock + HLLC frente al solver exacto en los problemas de Toro, medir orden de convergencia en malla y guardar métricas/figuras en `results/E1_solver_verification/`.
  4. **Notebook 01:** Explicar celda por celda los solvers con el problema de Sod.
  5. **Redacción inicial (`report/informe.tex`):** Crear plantilla LaTeX (portada, índice) y redactar la introducción al problema físico, las ecuaciones de Euler 1D, el funcionamiento de ambos solvers y la sección de resultados de **E1**.
* **Criterio de cierre:** Todos los tests de los solvers pasan (`tests/test_exact_riemann.py`, `tests/test_muscl_hllc.py`, `tests/test_solver_verification.py`); conservación periódica verificada a $\sim 10^{-14}$; sección E1 redactada.

### Fase 2: Prototipo FNO en Problema de Juguete (`src/models/` + Notebook 02 + Apéndice) [COMPLETADA]
* **Objetivo:** Validar `neuraloperator` y comprender el comportamiento espectral antes de atacar Euler.
* **Tareas:**
  1. Implementar el generador analítico/espectral de difusión 1D periódica en `src/data/diffusion.py`, el wrapper del FNO 1D normalizado en `src/models/fno1d.py` (reutilizable para Euler) y el entrenador/evaluador en `src/training/trainer.py`.
  2. **Notebook 02:** Entrenar en $N_x = 128$ y evaluar superresolución en $N_x = 256, 512$ verificando estabilidad del error $L^2$.
  3. **Redacción del Apéndice (`report/informe.tex`):** Redactar el apéndice teórico (máx. 1.5–2 páginas) sobre el operador neuronal de Fourier y su invarianza de discretización.
* **Criterio de cierre:** Error $L^2$ en superresolución estable sin reentrenar (cumplido: máx(error 256, 512)/error 128 = 1.0006); apéndice teórico redactado (2 páginas); `tests/test_diffusion.py`, `tests/test_fno1d.py` y `tests/test_trainer.py` pasan.

### Fase 3: Generación y Auditoría del Dataset de Euler 1D (`src/data/` + Notebook 03) [COMPLETADA]
* **Objetivo:** Generar en `data/` los conjuntos de entrenamiento (1000), prueba multirresolución (200 en $N_x = 256, 512, 1024$) y casos OOD.
* **Tareas:**
  1. Implementar generador de condiciones iniciales periódicas de dos familias en `src/data/initial_conditions.py` (medias de celda exactas, alineadas por semilla entre resoluciones):
     * *Familia A:* Problemas de Riemann múltiples (2–4 saltos) con $\rho \in [0.1, 2]$, $p \in [0.05, 2]$ (log-uniformes) y $u \in [-1, 1]$.
     * *Familia B:* Perturbaciones suaves (modos $k = 1..4$) que forman choques antes de $T = 0.2$, garantizado por un detector de choques por refinamiento (rechazo de ~43 %).
  2. Pipeline de generación en `src/data/generate.py`, lanzado con `python run_all.py --stage data`: MUSCL-Hancock + HLLC, `U_traj` (10 pasos) en `train_256.npz` / `test_256.npz` para E5, semillas alineadas entre $256, 512$ y $1024$ para E4, y `solver_times` para E7.
  3. Casos OOD en `src/data/ood.py` → `data/ood/`: configuraciones periódicas de Sod, Lax y Shu-Osher en $T = 0.2$ (con interacción de ondas).
  4. Auditoría en `src/data/audit.py` (integridad, rangos, Mach de choque exacto y numérico, consistencia) documentada en **Notebook 03** y en el Apéndice B del informe.
* **Criterio de cierre:** Cumplido. `tests/test_dataset.py` (12 criterios fijados antes de ver los datos) pasa con los datos reales; también pasan `tests/test_initial_conditions.py`, `test_generate.py`, `test_ood.py` y `test_audit.py`. El criterio de choques fuertes ($\ge 5\,\%$ con $M > 2.5$) falló con $p \in [0.1, 2]$ (4.5 %) y se resolvió ampliando el rango a $[0.05, 2]$ (12.2 %).
* **Notas para la Fase 4:**
  * E4: la verdad terreno cambia al refinar (L2 relativo de ~4 % en la familia A y ~1 % en la B entre 1024 promediado y 256), así que es un suelo para el error de superresolución.
  * E5: la última instantánea de `U_traj` difiere de `UT` en ≤ 2e-3, así que ambos esquemas se comparan contra el mismo `UT`.
  * E6: el choque de Shu-Osher ($M = 3$) está en el percentil 94 de intensidades del entrenamiento; Lax ($M = 1.96$), en el 76.

### Fase 4: Entrenamiento del FNO 1D en Euler y Experimentos E2–E7 (`src/training/` & `src/evaluation/`) [COMPLETADA]
* **Objetivo:** Ejecutar la matriz completa de experimentos guardando `metrics.json` y `predictions.npz` en `results/E*/`.
* **Tareas:**
  * **E2 (Tamaño del conjunto):** Entrenar con $100, 300$ y $1000$ muestras (`results/E2_dataset_size/`).
  * **E3 (Modos de Fourier):** Evaluar $8, 16$ y $32$ modos analizando nitidez del choque vs. oscilaciones de Gibbs (`results/E3_fourier_modes/`).
  * **E4 (Superresolución):** Evaluar el modelo entrenado en $256$ celdas sobre `test_512.npz` y `test_1024.npz` (`results/E4_superresolution/`).
  * **E5 (Directo vs. Autorregresivo):** Comparar $U(0) \to U(T)$ frente a $n$ pasos intermedios (`results/E5_direct_vs_autoregressive/`).
  * **E6 (OOD y variables):** Evaluar en Sod, Lax y Shu-Osher, y comparar entrada en variables conservativas vs. primitivas (`results/E6_ood_and_variables/`).
  * **E7 (Coste y punto de equilibrio $N^*$):** Medir tiempos en CPU (no hay GPU disponible) para calcular $N^* = \frac{N_{\text{train}} C_{\text{solver}} + C_{\text{entrenamiento}}}{C_{\text{solver}} - C_{\text{FNO}}}$ (`results/E7_cost_breakeven/`).
  * **Notebook 04:** Visualizar y contrastar los resultados de E2–E7.
* **Decisión pendiente (antes de empezar):** normalización de $\varepsilon_{\text{cons}}(q)$. La definición del enunciado divide por $\left|\int q(x,0)\,dx\right|$, que puede ser $\approx 0$ para $q = \rho u$ con datos periódicos (ver Errores 4–5 de `report/claude_log.md`). **Propuesta (Fase 3.6, Error 16):** usar la escala de `src/data/audit.py::conservation_scale`, es decir $\int|q(x,0)|\,dx$ para $\rho$ y $E$, y $\int\rho_0(|u_0|+c_0)\,dx$ para $\rho u$. **Decidido (Fase 4.1):** se usa esta escala; implementado en `src/evaluation/metrics.py::conservation_error`.
* **Decisión (antes de E3), resuelta en la Fase 4.1:** significado de "8, 16 y 32 modos". En `neuraloperator`, `n_modes = M` conserva $k = 0, \dots, M/2$. Las dos opciones eran usar `n_modes` = 8, 16, 32 ($k_c$ = 4, 8, 16) o fijar $k_c$ = 8, 16, 32 (`n_modes` = 16, 32, 64). Ver el Hallazgo 1 de la Fase 2.3 en `report/claude_log.md`. **Decidido:** $k_c$ = 8, 16, 32 (`n_modes` = 16, 32, 64), para resolver mejor los choques; el coste por época es prácticamente el mismo (~5 s en CPU). El modelo base de E2, E4, E5 y E6 usa `n_modes = 32` ($k_c = 16$).
* **Decisión (Fase 4.1):** E7 se mide sólo en CPU (el equipo no tiene GPU con CUDA); el informe lo indicará.
* **Criterio de cierre:** Todos los `metrics.json` generados; **Notebook 04** completado.
* **Resultado (2026-12-09):**
  * E2: error ∝ N^-0.35, sin saturar; 0.111 con N = 1000; un 5.5 % de predicciones no físicas.
  * E3: el error es el mismo con k_c = 8, 16 y 32; la sobreoscilación se queda en ≈ la constante de Gibbs.
  * E4: el modelo funciona en 512 y 1024 sin reentrenar (+11 %), pero no hay superresolución real.
  * E5: autorregresivo con n = 5, 0.071 (−36 %).
  * E6: entrada U ≈ W; Sod bien, Lax ×2, Shu-Osher falla.
  * E7: N* ≈ 2·10⁴ en 256 celdas y ≈ 3 200 en 1024.
  * Todo en `notebooks/04_resultados_E2_E7.ipynb`.

### Fase 5: Reproducibilidad Total (`run_all.py`) y Cierre del Informe (`report/`) [COMPLETADA]
* **Objetivo:** Automatización de figuras y cierre documental dentro del límite de 10 páginas.
* **Tareas:**
  1. Implementar `run_all.py` para regenerar todas las figuras finales en `results/figures/` a partir de los resultados guardados. Incluye `fno_toy_superres.pdf` (apéndice A, etapa `toy`) y `dataset_overview.pdf` (apéndice B, etapa `data`).
     * **Decisión (Fase 5):** el FNO de juguete se entrena una vez con `--stage toy` y se guarda en `results/toy_diffusion/` (`metrics.json` versionado; `model.pt` y `nx*/predictions.npz` ignorados). Esta carpeta no está en la lista de `CLAUDE.md`. Las figuras de perfiles de E1 sin uso dejan de generarse.
  2. Completar las secciones E2–E7 y conclusiones en `report/informe.tex`, ajustando extensión a $\le 10$ páginas (sin contar portada ni índice).
  3. Verificar que `report/claude_log.md` documenta todas las sesiones y **al menos 5 errores reales** detectados y resueltos.
* **Criterio de cierre:** `pytest && python run_all.py` reproduce todas las figuras sin intervención manual y `informe.tex` compila limpio dentro del límite de páginas.
* **Resultado (2026-12-09):**
  * Con `results/figures/` vacía, `pytest && python run_all.py` (296 tests; ~1 min con los resultados guardados) regenera las 4 figuras del informe **idénticas byte a byte** a las versionadas.
  * `informe.tex` compila sin avisos; el cuerpo termina en la p. 10 (la bibliografía no cuenta, decisión del usuario).
  * La bitácora documenta 18 errores reales numerados.