# ROADMAP — Tarea 14b: Operador Neuronal de Fourier (FNO) para Ecuaciones de Euler 1D

## 1. Arquitectura de Notebooks (Filosofía de Aprendizaje por Bloques)
En lugar de un único notebook monolítico, el directorio `notebooks/` se estructura en cuadernos cortos y autocontenidos que ilustran cada bloque del sistema mediante ejemplos de juguete importando la lógica desde `src/`:

* `notebooks/01_solvers_fv_juguete.ipynb`: Validación paso a paso del solver exacto de Riemann y del esquema MUSCL-Hancock + HLLC sobre problemas clásicos de Toro (ej. tubo de choque de Sod), visualizando conservación de masa, momento y energía.
* `notebooks/02_fno_juguete_difusion.ipynb`: Construcción y entrenamiento de un FNO 1D desde cero/con `neuraloperator` sobre la ecuación de difusión 1D ($\partial_t u = \nu \partial_{xx} u$) con condiciones periódicas para verificar independencia de malla (superresolución) y entender el filtrado en el espacio de Fourier antes de pasar a sistemas no lineales con choques.
* `notebooks/03_dataset_euler_diagnostico.ipynb`: Inspección estadística de las dos familias de condiciones iniciales aleatorias para Euler 1D (problemas de Riemann aleatorios y perturbaciones suaves que desarrollan choques), verificación de positividad ($\rho > 0, p > 0$) y ausencia de `NaN`.
* `notebooks/04_euler_fno_resultados.ipynb`: Evaluación comparativa del FNO frente a MUSCL-Hancock en los experimentos E2–E7 (oscilaciones de Gibbs junto a choques, conservación, positividad, generalización OOD y punto de equilibrio de coste $N^*$).

---

## 2. Fases de Desarrollo y Hitos (Checks)

### Fase 0: Preparación del Repositorio y Contratos
* **Objetivo:** Estructura base y definiciones de datos inmutables.
* **Tareas:**
  * Configurar estructura: `src/`, `tests/`, `notebooks/`, `results/`, `report/`, `run_all.py`, `CLAUDE.md` y `report/claude_log.md`.
  * Definir contratos de datos (`dataclasses` o estructuras tipadas) para estado conservativo $U = (\rho, \rho u, E)$, variables primitivas $(\rho, u, p)$, parámetros de malla $(N_x, L, \gamma=1.4, \text{CFL})$ y configuración de experimentos.
* **Criterio de cierre:** `pytest` corre sin errores sobre los tests de conversión conservativas $\leftrightarrow$ primitivas y positividad.

### Fase 1: Solvers Numéricos de Referencia (`src/solvers/`)
* **Objetivo:** Disponer de un generador de datos de verdad terreno fiable y verificado a precisión de máquina.
* **Tareas:**
  1. **Solver Exacto de Riemann (Tarea 4):** Implementar el solver exacto de Toro para gas ideal ($\gamma = 1.4$) como referencia analítica.
  2. **Solver de Volúmenes Finitos (Tarea 5):** Implementar esquema de segundo orden MUSCL-Hancock con limitador de pendiente (ej. Minmod/MC) y flujo numérico HLLC en dominio periódico.
  3. **Experimento E1 (Verificación):** Contrastar MUSCL-Hancock + HLLC frente al solver exacto en los problemas de prueba de Toro (Toro 1–5) y verificar orden de convergencia en malla y conservación exacta de $\int_0^L U \, dx$ en dominio periódico.
  4. **Notebook 01:** Documentar el funcionamiento celda por celda con el problema de Sod.
* **Criterio de cierre:** Todos los tests en `tests/test_solvers.py` pasan; conservación de masa, momento y energía verificada a orden de redondeo ($\sim 10^{-14}$).

### Fase 2: Prototipo FNO en Problema de Juguete (`src/models/` + Notebook 02)
* **Objetivo:** Validar el pipeline de `neuraloperator` y comprender el comportamiento espectral antes de atacar Euler.
* **Tareas:**
  1. Implementar un generador rápido analítico/espectral para la ecuación de difusión 1D periódica.
  2. Configurar la arquitectura FNO 1D (`neuraloperator`) y el bucle de entrenamiento en PyTorch.
  3. **Notebook 02:** Entrenar en $N_x = 128$ y evaluar superresolución en $N_x = 256, 512$ para confirmar la invariancia respecto a la discretización.
* **Criterio de cierre:** El error $L^2$ en superresolución se mantiene estable sin reentrenar.

### Fase 3: Generación y Auditoría del Dataset de Euler 1D (`src/data/`)
* **Objetivo:** Generar 1000 trayectorias de entrenamiento y 200 de prueba ($N_x = 256$) más casos OOD.
* **Tareas:**
  1. Implementar generador de condiciones iniciales periódicas de dos familias:
     * *Familia A:* Problemas de Riemann múltiples/aleatorios con estados y posiciones de salto aleatorios (garantizando periodicidad y $\rho, p > 0$).
     * *Familia B:* Perturbaciones suaves (superposición de modos de Fourier aleatorios) que evolucionan formando choques antes de $T$.
  2. Implementar pipeline de generación en disco (formato `.npz` o `.h5`) ejecutando MUSCL-Hancock + HLLC hasta $T$.
  3. Auditar el dataset (rangos, distribución de números de Mach de choque, positividad estricta, cero `NaN`) y documentar en **Notebook 03**.
  4. Generar conjuntos de evaluación adicionales: resoluciones $512$ y $1024$ (para E4) y casos fuera de distribución OOD: Sod, Lax y Shu-Osher (para E6).
* **Criterio de cierre:** Dataset generado, auditado y validado mediante tests estadísticos en `tests/test_dataset.py`.

### Fase 4: Entrenamiento del FNO 1D en Euler y Barrido de Experimentos (`src/training/` & `src/evaluation/`)
* **Objetivo:** Ejecutar la matriz completa de experimentos E2–E7.
* **Tareas:**
  * **E2 (Tamaño del conjunto):** Entrenar con $100, 300$ y $1000$ muestras y medir curva de aprendizaje ($L^2$ relativo).
  * **E3 (Modos de Fourier):** Evaluar $8, 16$ y $32$ modos analizando el compromiso entre nitidez del choque y oscilaciones de Gibbs.
  * **E4 (Superresolución):** Evaluar el modelo entrenado en $256$ celdas directamente sobre mallas de $512$ y $1024$ celdas.
  * **E5 (Directo vs. Autorregresivo):** Comparar predicción directa $U(0) \to U(T)$ frente a $n$ pasos intermedios $U(0) \to U(\Delta t) \to \dots \to U(T)$ (estabilidad y acumulación de error).
  * **E6 (Fuera de distribución):** Evaluar generalización en Sod, Lax y Shu-Osher, además de comparar entrada en variables conservativas vs. primitivas.
  * **E7 (Coste y punto de equilibrio $N^*$):** Medir tiempos de ejecución ($C_{\text{solver}}$, $C_{\text{entrenamiento}}$, $C_{\text{FNO}}$) en CPU y GPU para calcular $N^* = \frac{N_{\text{train}} C_{\text{solver}} + C_{\text{entrenamiento}}}{C_{\text{solver}} - C_{\text{FNO}}}$.
* **Criterio de cierre:** Métricas guardadas de forma reproducible; **Notebook 04** completado.

### Fase 5: Reproducibilidad Total, `run_all.py` e Informe (`report/`)
* **Objetivo:** Automatización de figuras y cierre documental.
* **Tareas:**
  1. Consolidar toda la generación de figuras en `results/` mediante el script único `python run_all.py`.
  2. Verificar que `report/claude_log.md` documenta cronológicamente las sesiones y **al menos 5 errores reales** detectados, cómo se descubrieron (tests/auditoría) y cómo se resolvieron.
  3. Redactar el informe final en `report/` respondiendo a todas las preguntas de la ficha (precisión, conservación $\epsilon_{\text{cons}}$, positividad, fenómeno de Gibbs y punto de corte $N^*$).
* **Criterio de cierre:** Clonar el repo en limpio y ejecutar `pytest && python run_all.py` reproduce todos los resultados y figuras sin intervención manual.