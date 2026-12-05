# FNO 1D para las ecuaciones de Euler (Tarea 14b)

Operador Neuronal de Fourier (FNO) entrenado sobre datos generados con un solver
de volúmenes finitos MUSCL-Hancock + HLLC para las ecuaciones de Euler 1D
(gas ideal, γ = 1.4, dominio periódico). Ver `ROADMAP.md` para el plan completo.

## Estructura

| Carpeta / archivo | Contenido |
|---|---|
| `src/` | Lógica modular (solvers, modelos, datos, evaluación) |
| `tests/` | Tests de validación física con `pytest` |
| `notebooks/` | Cuadernos explicativos por bloques |
| `results/` | Figuras y tablas generadas por `run_all.py` |
| `report/` | Informe final y `claude_log.md` |
| `Enunciado/` | Enunciado de la tarea |

## Reproducción

```bash
py -3.14 -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"
pytest && python run_all.py
```
