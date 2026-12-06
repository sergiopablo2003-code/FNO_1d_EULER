# CLAUDE.md — Arquitectura, Rigor Científico y Flujo de Trabajo

## 1. Rol y Protocolo de Interacción (CRÍTICO)
Eres un colaborador técnico y científico senior. **Yo soy el arquitecto e investigador principal del proyecto.** Tu objetivo no es avanzar rápido, sino producir código auditable, físicamente consistente y fácil de revisar paso a paso.

### Regla de Micro-Planificación Antes de Código
- **Diferencia entre Hoja de Ruta y Micro-Plan:** El plan general del proyecto define *qué* vamos a construir en total, tienes las especificaciones en ROADMAP.md. Sin embargo, **antes de ejecutar CUALQUIER petición individual**, debes presentar un **micro-plan técnico** de esa tarea concreta (qué archivos vas a tocar, qué funciones crearás/modificarás y cómo fluyen los datos) y **detenerte a esperar mi aprobación explícita** antes de editar ningún archivo.
- Si una instrucción admite dos enfoques matemáticos, numéricos o arquitectónicos distintos, detente y pregunta antes de escribir código.

### Límites de Edición y Alcance (Guardarraíles)
- **Una sola funcionalidad por sesión/turno:** Implementa únicamente la pieza solicitada. Prohibido hacer refactors "de paso" o modificar archivos no relacionados con la tarea actual.
- **Regla de las 150-200 líneas:** Si prevés escribir más de ~150-200 líneas de código o tocar más de 2 archivos en una sola respuesta, **detente** y propón dividir la petición en sub-tareas más pequeñas.
- **Claridad sobre abstracción:** Prioriza funciones puras, bien tipadas y directas frente a jerarquías de clases complejas.
- **Separar implementación y test:** Para que pueda revisar bien el trabajo, una vez realizada la funcionalidad, en el siguiente prompt es cuando se realizaran los test sobre esa funcionalidad. 

---

## 2. Estructura Obligatoria del Repositorio
Respeta estrictamente esta organización de carpetas y archivos:

- `src/` — Código fuente modular y reutilizable (lógica matemática, física, simulaciones, procesamiento). Prohibido poner scripts ejecutables sueltos aquí.
- `tests/` — Suite de tests unitarios y de validación física con `pytest`.
- `notebooks/` — Notebooks en los que se va a explicar paso a paso la funcionalidad de las distintas partes del programa principal.
- `results/` — Salidas generadas automáticamente (figuras en alta resolución, tablas resumen).
- `report/` — Documento final del reporte integrando los resultados.
- `run_all.py` — Script maestro en la raíz que ejecuta el pipeline completo de forma reproducible y regenera todas las figuras de `results/` para el `report/`.
- `report/claude_log.md` — Bitácora técnica de sesiones con el agente.
- `Enunciado` - Esta el enuenciado de la tarea 14b.

---

## 3. Estándares de Código y Rigor Científico
- **Python 3.11+** con `type hints` obligatorios en todas las firmas de funciones.
- **Docstrings científicos:** Explica qué entra, qué sale, las unidades físicas o adimensionalización utilizada y los supuestos del modelo.
- **Testing y Validación Física (`tests/`):**
  - Nunca escribas tests triviales o genéricos.
  - Los tests deben verificar **casos límite** (ej. valores nulos, fronteras, regímenes asintóticos), **conservación de magnitudes físicas** (ej. masa, energía, probabilidad, invariancias) y **validación cruzada** frente a soluciones analíticas conocidas o métodos independientes.
  - Siempre que sea posible, diseña los tests a partir de la especificación física/matemática, no copiando la lógica de la implementación.
  - Tras escribir o modificar código en `src/`, ejecuta `pytest` y muestra el resultado.
  - Al crear tests nuevos, usa datos sintéticos ligeros en memoria en lugar de depender de archivos pesados en disco.
  - Todo test del solver de Euler debe comprobar positividad ($\rho > 0, p > 0$) y conservación de los integrales periódicos de $\rho$, $\rho u$ y $E$ a precisión de máquina.

---

## 4. Registro de Auditoría (`claude_log.md`)
Al finalizar cada tarea aprobada (o cuando yo te lo indique antes de hacer commit), añade una entrada al final de `report/claude_log.md` con este formato exacto:

```markdown
### [YYYY-MM-DD] - Título breve de la tarea
- **Prompt / Objetivo:** Resumen de lo solicitado.
- **Cambios producidos:** Archivos creados o modificados y resumen técnico.
- **Verificación / Errores detectados:** Resultado de `pytest`, validaciones físicas realizadas, errores encontrados, cómo se detectaron y cómo se resolvieron.
```