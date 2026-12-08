"""FNO 1D con normalización por canal, común a todo el proyecto.

El mismo modelo sirve para el problema de juguete (difusión, ``C = 1``) y
para Euler 1D (``C = 3``: ``U = (rho, rho*u, E)`` o ``W = (rho, u, p)``).

Estructura de una predicción::

    u_phys (B, C_in, Nx) --encode--> z_in --FNO--> z_out --decode--> u_phys (B, C_out, Nx)

* El FNO es ``neuralop.models.FNO`` con embedding posicional ``grid``. Ese
  embedding añade la coordenada ``x_j = j/Nx`` en ``[0, 1)`` como canal extra
  y se recalcula para cada ``Nx``. No se usa relleno de dominio, porque el
  problema es periódico y la FFT ya supone periodicidad.
* La normalización es afín y por canal. Sus estadísticas se ajustan sólo con
  el conjunto de entrenamiento y se guardan como ``buffers``: entran en el
  ``state_dict`` y siguen a ``.to(device)``, pero no se entrenan.
* La entrada y la salida están en unidades físicas adimensionales y valen
  para cualquier ``Nx``: superresolución (E4) y uso autorregresivo (E5).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from neuralop.models import FNO
from torch import nn


@dataclass(frozen=True)
class FNO1dConfig:
    """Hiperparámetros del FNO 1D.

    Attributes:
        in_channels: variables físicas de entrada (1 en difusión, 3 en Euler).
        out_channels: variables físicas de salida.
        n_modes: modos de Fourier conservados en cada capa espectral (E3).
        hidden_channels: anchura del espacio latente.
        n_layers: número de bloques de Fourier.
    """

    in_channels: int
    out_channels: int
    n_modes: int = 16
    hidden_channels: int = 64
    n_layers: int = 4


def build_fno1d(config: FNO1dConfig) -> FNO:
    """Construye el FNO 1D de ``neuraloperator`` (sin normalización).

    Args:
        config: hiperparámetros del modelo.

    Returns:
        Módulo que transforma ``(B, in_channels, Nx)`` en ``(B, out_channels, Nx)``.
    """
    return FNO(
        n_modes=(config.n_modes,),
        in_channels=config.in_channels,
        out_channels=config.out_channels,
        hidden_channels=config.hidden_channels,
        n_layers=config.n_layers,
        positional_embedding="grid",
        domain_padding=None,
    )


class ChannelNormalizer(nn.Module):
    """Normalización afín por canal: ``z = (u - mean) / std``.

    ``mean`` y ``std`` tienen forma ``(1, C, 1)``; se combinan con cualquier
    ``(B, C, Nx)``, así que no dependen de la resolución.
    """

    def __init__(self, n_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(1, n_channels, 1))
        self.register_buffer("std", torch.ones(1, n_channels, 1))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, data: torch.Tensor) -> ChannelNormalizer:
        """Ajusta las estadísticas por canal sobre lote y malla.

        Args:
            data: tensor ``(N, C, Nx)`` del conjunto de ENTRENAMIENTO.

        Returns:
            ``self``, para poder encadenar llamadas.
        """
        if data.ndim != 3 or data.shape[1] != self.mean.shape[1]:
            raise ValueError(f"se esperaba (N, {self.mean.shape[1]}, Nx), recibido {tuple(data.shape)}")
        data = data.to(self.mean.dtype)
        self.mean.copy_(data.mean(dim=(0, 2), keepdim=True))
        self.std.copy_(data.std(dim=(0, 2), keepdim=True).clamp_min(self.eps))
        self.fitted.fill_(True)
        return self

    def _check_fitted(self) -> None:
        if not bool(self.fitted):
            raise RuntimeError("ChannelNormalizer usado sin llamar antes a fit()")

    def encode(self, u: torch.Tensor) -> torch.Tensor:
        """Pasa de unidades físicas a variables normalizadas."""
        self._check_fitted()
        return (u - self.mean) / self.std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Pasa de variables normalizadas a unidades físicas."""
        self._check_fitted()
        return z * self.std + self.mean


class NormalizedFNO1d(nn.Module):
    """FNO 1D que recibe y devuelve campos en unidades físicas.

    Uso::

        model = NormalizedFNO1d(FNO1dConfig(in_channels=3, out_channels=3))
        model.fit_normalizers(U0_train, UT_train)   # sólo datos de entrenamiento
        UT_pred = model(U0)                          # (B, 3, Nx), cualquier Nx
    """

    def __init__(self, config: FNO1dConfig) -> None:
        super().__init__()
        self.config = config
        self.in_norm = ChannelNormalizer(config.in_channels)
        self.out_norm = ChannelNormalizer(config.out_channels)
        self.fno = build_fno1d(config)

    def fit_normalizers(self, inputs: torch.Tensor, targets: torch.Tensor) -> None:
        """Ajusta las normalizaciones de entrada y salida con el conjunto de entrenamiento.

        Args:
            inputs: ``(N, in_channels, Nx)``, por ejemplo ``U(0)``.
            targets: ``(N, out_channels, Nx)``, por ejemplo ``U(T)``.
        """
        self.in_norm.fit(inputs)
        self.out_norm.fit(targets)

    def state_dict(self, *args, **kwargs) -> dict[str, torch.Tensor]:  # type: ignore[override]
        """``state_dict`` con sólo tensores (pesos y estadísticas de normalización).

        El ``FNO`` de ``neuraloperator`` escribe una clave ``_metadata`` (dict con
        los argumentos del constructor, incluida la función GELU) en la RAÍZ del
        diccionario, aunque sea un submódulo. Así el ``load_state_dict`` de este
        módulo la rechaza como clave inesperada y el checkpoint exige
        ``weights_only=False``. La arquitectura ya queda en ``FNO1dConfig``, de
        modo que esa entrada se descarta. Resultado: checkpoints que se cargan
        con ``torch.load(..., weights_only=True)``.
        """
        state = super().state_dict(*args, **kwargs)
        state.pop("_metadata", None)
        return state

    def forward_normalized(self, u: torch.Tensor) -> torch.Tensor:
        """Predicción en el espacio normalizado de salida (útil para la pérdida)."""
        return self.fno(self.in_norm.encode(u))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """Predicción en unidades físicas.

        Args:
            u: ``(B, in_channels, Nx)``, en float32.

        Returns:
            ``(B, out_channels, Nx)`` en unidades físicas.
        """
        if u.ndim != 3 or u.shape[1] != self.config.in_channels:
            raise ValueError(f"se esperaba (B, {self.config.in_channels}, Nx), recibido {tuple(u.shape)}")
        return self.out_norm.decode(self.forward_normalized(u))
