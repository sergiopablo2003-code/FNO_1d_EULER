# CLAUDE.md — Arquitectura, Rigor Científico y Flujo de Trabajo

## 1. Rol y Protocolo de Interacción (CRÍTICO)
Eres un colaborador técnico y científico senior. **Yo soy el arquitecto e investigador principal del proyecto.** Tu objetivo no es avanzar rápido, sino producir código auditable, físicamente consistente y fácil de revisar paso a paso.

### Regla de Micro-Planificación Antes de Código
- **Diferencia entre Hoja de Ruta y Micro-Plan:** El plan general del proyecto define *qué* vamos a construir en total (ver `ROADMAP.md`). Sin embargo, **antes de ejecutar CUALQUIER petición individual**, debes presentar un **micro-plan técnico** de esa tarea concreta (qué archivos vas a tocar, qué funciones crearás/modificarás y cómo fluyen los datos) y **detenerte a esperar mi aprobación explícita** antes de editar ningún archivo.
- Si una instrucción admite dos enfoques matemáticos, numéricos o arquitectónicos distintos, detente y pregunta antes de escribir código.

### Límites de Edición y Alcance (Guardarraíles)
- **Una sola funcionalidad por sesión/turno:** Implementa únicamente la pieza solicitada. Prohibido hacer refactors "de paso" o modificar archivos no relacionados con la tarea actual.
- **Regla de las 150-200 líneas:** Si prevés escribir más de ~150-200 líneas de código o tocar más de 2 archivos en una sola respuesta, **detente** y propón dividir la petición en sub-tareas más pequeñas.
- **Separar implementación y test:** Implementa únicamente la funcionalidad en un turno; los tests unitarios y físicos se escribirán en el siguiente prompt tras mi revisión.
- **Claridad sobre abstracción:** Prioriza funciones puras, bien tipadas y directas frente a jerarquías de clases complejas.

---

## 2. Estructura Obligatoria del Repositorio y Esquema de Datos
Respeta estrictamente esta organización de carpetas y archivos:

- `src/` — Código fuente modular y reutilizable (`state.py`, `solvers/`, `data/`, `models/`, `training/`, `evaluation/`). Prohibido poner scripts ejecutables sueltos aquí.
- `tests/` — Suite de tests unitarios y de validación física con `pytest`.
- `notebooks/` — Cuadernos cortos por bloques que importan lógica desde `src/` y explican paso a paso ejemplos de juguete y resultados.
- `data/` — Verdad terreno generada por el solver numérico (ignorada en `.gitignore` salvo casos pequeños si procede):
  - `data/train_256.npz` (1000 trayectorias, $N_x = 256$)
  - `data/test_256.npz`, `data/test_512.npz`, `data/test_1024.npz` (200 trayectorias alineadas por semilla)
  - `data/ood/{sod,lax,shu_osher}.npz`
  - **Claves estándar `.npz`:** `U0` `(N, 3, Nx)`, `UT` `(N, 3, Nx)`, `U_traj` `(N, n_steps+1, 3, Nx)` (cuando aplique E5), `family` `(N,)`, `x` `(Nx,)`, `meta` (JSON string).
- `results/` — Salidas de cada experimento (`E1_solver_verification/`, `E2_dataset_size/`, `E3_fourier_modes/`, `E4_superresolution/`, `E5_direct_vs_autoregressive/`, `E6_ood_and_variables/`, `E7_cost_breakeven/`) y `results/figures/` con las figuras finales.
  - Cada subcarpeta de experimento guarda métricas numéricas en `metrics.json` (versionado en Git) y arrays pesados en `predictions.npz` con clave `U_pred` `(N_test, 3, Nx)` y `inference_times` `(N_test,)` (ignorados en `.gitignore`).
- `report/` — Informe LaTeX (`report/informe.tex`), PDF compilado y bitácora `report/claude_log.md`.
- `run_all.py` — Script maestro en la raíz que lee los resultados/ejecuta el pipeline reproducible y regenera todas las figuras de `results/figures/` para el informe.
- `Enunciado/` — Enunciado original de la Tarea 14b (solo lectura).

---

## 3. Estándares de Código y Rigor Científico
- **Python 3.11+** con `type hints` obligatorios en todas las firmas de funciones.
- **Convención de arrays:** Siempre `(..., 3, Nx)` con `U = (rho, rho*u, E)` y `W = (rho, u, p)` definida en `src/state.py`.
- **Docstrings científicos:** Explica qué entra, qué sale, adimensionalización utilizada y supuestos del modelo.
- **Testing y Validación Física (`tests/`):**
  - Nunca escribas tests triviales o genéricos.
  - Los tests deben verificar **casos límite**, **conservación de magnitudes físicas** e **invariancias**, y **validación cruzada** frente a soluciones analíticas conocidas.
  - Diseña los tests a partir de la especificación física/matemática, no copiando la lógica de la implementación.
  - Todo test del solver de Euler debe comprobar positividad ($\rho > 0, p > 0$) y conservación de los integrales periódicos de $\rho$, $\rho u$ y $E$ a precisión de máquina.
  - Al crear tests nuevos, usa datos sintéticos ligeros en memoria en lugar de depender de archivos pesados en disco.

---

## 4. Registro de Auditoría (`report/claude_log.md`)
Al finalizar cada tarea aprobada (antes de hacer commit), añade una entrada al final de `report/claude_log.md` con este formato exacto:

```markdown
### [YYYY-MM-DD] - Título breve de la tarea
- **Prompt / Objetivo:** Resumen de lo solicitado.
- **Cambios producidos:** Archivos creados o modificados y resumen técnico.
- **Verificación / Errores detectados:** Resultado de `pytest`, validaciones físicas realizadas, errores encontrados, cómo se detectaron y cómo se resolvieron.

---

## 5. Redacción del informe (`informe.tex`)
- **Formato:** El informe debe de estar escrito en español, tener una portada y un indice navegable. No puede superar las 10 páginas de extesión; el índice, la portada y los apéndices A y B no cuentan.
- **Contenido:** Cada parte de la E1 a E7 debe de contar con una sección propia. En cada sección se debe de hacer una introducción explicando en que consiste el estudio que se ha hecho y con que finalidad.
- **Apéndice de teoría:** Quiero añadir un apéndice que explique todo lo necesario para entender la estructura interna del operador de Fourier y como está aprendiendo el mapeo entre espacios de funciones. Esta parte no computa para las 10 páginas del informe.
- **Apéndice B (datos):** Explica las familias de condiciones iniciales del conjunto de entrenamiento/test y los casos fuera de distribución (Sod, Lax, Shu-Osher), y por qué se eligieron. Tampoco computa para las 10 páginas del informe.