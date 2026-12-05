"""Contratos de datos y conversiones de estado para las ecuaciones de Euler 1D.

Convención de arrays
--------------------
Los estados son ``numpy.ndarray`` de forma ``(..., 3, Nx)``: la penúltima
dimensión indexa la variable y la última la celda; ``...`` permite lotes.

* Conservativas ``U = (rho, rho*u, E)``.
* Primitivas    ``W = (rho, u, p)``.

Modelo físico: gas ideal politrópico con ``E = p/(gamma-1) + rho*u**2/2``.
Todas las magnitudes son adimensionales (sin unidades físicas fijadas).

Las funciones de conversión son puras y NO comprueban positividad; esa
comprobación se hace explícitamente con :func:`is_physical`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]

N_VARS: int = 3


@dataclass(frozen=True)
class GasParams:
    """Parámetros termodinámicos del gas ideal.

    Attributes:
        gamma: cociente de calores específicos (adimensional), ``gamma > 1``.
    """

    gamma: float = 1.4

    def __post_init__(self) -> None:
        if not (np.isfinite(self.gamma) and self.gamma > 1.0):
            raise ValueError(f"gamma debe ser finito y > 1, recibido {self.gamma}")


@dataclass(frozen=True)
class Grid:
    """Malla uniforme de volúmenes finitos en el dominio periódico ``[0, L)``.

    Attributes:
        nx: número de celdas, ``nx >= 1``.
        length: longitud del dominio ``L > 0`` (adimensional).
    """

    nx: int
    length: float = 1.0

    def __post_init__(self) -> None:
        if not (isinstance(self.nx, (int, np.integer)) and self.nx >= 1):
            raise ValueError(f"nx debe ser un entero >= 1, recibido {self.nx}")
        if not (np.isfinite(self.length) and self.length > 0.0):
            raise ValueError(f"length debe ser finito y > 0, recibido {self.length}")

    @property
    def dx(self) -> float:
        """Anchura de celda ``dx = L / nx``."""
        return self.length / self.nx

    @property
    def x_centers(self) -> FloatArray:
        """Centros de celda ``x_i = (i + 1/2) dx``, forma ``(nx,)``."""
        return (np.arange(self.nx) + 0.5) * self.dx


@dataclass(frozen=True)
class SolverConfig:
    """Configuración temporal del solver de volúmenes finitos.

    Attributes:
        cfl: número de Courant, ``0 < cfl <= 1``.
        t_final: tiempo final de integración ``T > 0`` (adimensional).
    """

    cfl: float = 0.9
    t_final: float = 0.2

    def __post_init__(self) -> None:
        if not (0.0 < self.cfl <= 1.0):
            raise ValueError(f"cfl debe estar en (0, 1], recibido {self.cfl}")
        if not (np.isfinite(self.t_final) and self.t_final > 0.0):
            raise ValueError(f"t_final debe ser finito y > 0, recibido {self.t_final}")


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuración mínima de un experimento (se ampliará en las Fases 3–4)."""

    name: str
    grid: Grid
    gas: GasParams = field(default_factory=GasParams)
    solver: SolverConfig = field(default_factory=SolverConfig)
    seed: int = 0


def validate_state_shape(arr: FloatArray) -> None:
    """Comprueba que ``arr`` tiene forma ``(..., 3, Nx)``; si no, lanza ``ValueError``."""
    if arr.ndim < 2 or arr.shape[-2] != N_VARS:
        raise ValueError(f"se esperaba forma (..., 3, Nx), recibido {arr.shape}")


def primitive_to_conservative(W: FloatArray, gas: GasParams) -> FloatArray:
    """Convierte primitivas ``(rho, u, p)`` a conservativas ``(rho, rho u, E)``.

    Args:
        W: array ``(..., 3, Nx)`` de variables primitivas.
        gas: parámetros del gas ideal.

    Returns:
        Array nuevo ``(..., 3, Nx)`` con ``E = p/(gamma-1) + rho u^2 / 2``.
    """
    validate_state_shape(W)
    rho, u, p = W[..., 0, :], W[..., 1, :], W[..., 2, :]
    U = np.empty_like(W, dtype=np.result_type(W, float))
    U[..., 0, :] = rho
    U[..., 1, :] = rho * u
    U[..., 2, :] = p / (gas.gamma - 1.0) + 0.5 * rho * u * u
    return U


def conservative_to_primitive(U: FloatArray, gas: GasParams) -> FloatArray:
    """Convierte conservativas ``(rho, rho u, E)`` a primitivas ``(rho, u, p)``.

    No comprueba positividad: con ``rho <= 0`` el resultado puede ser ``inf``/``NaN``
    o una presión negativa. Usar :func:`is_physical` para validar.

    Args:
        U: array ``(..., 3, Nx)`` de variables conservativas.
        gas: parámetros del gas ideal.

    Returns:
        Array nuevo ``(..., 3, Nx)`` con ``u = m/rho`` y
        ``p = (gamma-1) (E - m^2 / (2 rho))``.
    """
    validate_state_shape(U)
    rho, mom, E = U[..., 0, :], U[..., 1, :], U[..., 2, :]
    W = np.empty_like(U, dtype=np.result_type(U, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        u = mom / rho
        W[..., 0, :] = rho
        W[..., 1, :] = u
        W[..., 2, :] = (gas.gamma - 1.0) * (E - 0.5 * mom * u)
    return W


def sound_speed(W: FloatArray, gas: GasParams) -> FloatArray:
    """Velocidad del sonido ``c = sqrt(gamma p / rho)``, forma ``(..., Nx)``."""
    validate_state_shape(W)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(gas.gamma * W[..., 2, :] / W[..., 0, :])


def is_physical(U: FloatArray, gas: GasParams) -> bool:
    """``True`` si todo ``U`` es finito con ``rho > 0`` y ``p > 0`` en todas las celdas."""
    validate_state_shape(U)
    if not np.all(np.isfinite(U)):
        return False
    W = conservative_to_primitive(U, gas)
    return bool(np.all(W[..., 0, :] > 0.0) and np.all(W[..., 2, :] > 0.0))
