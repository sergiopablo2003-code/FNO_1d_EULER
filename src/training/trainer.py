"""Entrenamiento y evaluación del FNO 1D normalizado, común a todo el proyecto.

* La pérdida de entrenamiento es el error L2 relativo en el espacio
  NORMALIZADO de salida: ``forward_normalized(U0)`` frente a
  ``out_norm.encode(UT)``. Así todos los canales pesan igual y la media
  espacial (por ejemplo el modo ``c_0`` de la difusión) no domina la pérdida.
* La evaluación se hace siempre en UNIDADES FÍSICAS, que es lo que se reporta.
* Los normalizadores se ajustan sólo con el conjunto de entrenamiento.
* Los arrays de entrada siguen la convención ``(N, C, Nx)`` de ``data/*.npz``.
  Pueden venir en NumPy (float64); internamente se trabaja en float32.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.fno1d import NormalizedFNO1d

ArrayLike = np.ndarray | torch.Tensor


@dataclass(frozen=True)
class TrainConfig:
    """Hiperparámetros del entrenamiento (Adam con ritmo de aprendizaje coseno)."""

    epochs: int = 200
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 0
    device: str = "cpu"


def _to_tensor(a: ArrayLike) -> torch.Tensor:
    """Convierte a tensor float32 en CPU sin modificar el original."""
    return torch.as_tensor(np.asarray(a) if not isinstance(a, torch.Tensor) else a,
                           dtype=torch.float32)


def relative_l2(pred: torch.Tensor, target: torch.Tensor, reduce: bool = True) -> torch.Tensor:
    """Error L2 relativo por muestra: ``||pred - target||_2 / ||target||_2``.

    La norma se toma sobre canales y malla (dimensiones 1 y 2). Como la malla
    es uniforme, el factor ``dx`` se cancela en el cociente.

    Args:
        pred, target: tensores ``(B, C, Nx)``.
        reduce: si es ``True``, devuelve la media del lote; si no, ``(B,)``.
    """
    err = torch.linalg.vector_norm(pred - target, dim=(1, 2))
    ref = torch.linalg.vector_norm(target, dim=(1, 2)).clamp_min(1e-12)
    rel = err / ref
    return rel.mean() if reduce else rel


def train_model(model: NormalizedFNO1d, U0_train: ArrayLike, UT_train: ArrayLike,
                config: TrainConfig) -> dict[str, list[float] | float | int]:
    """Ajusta los normalizadores y entrena el modelo.

    Args:
        model: FNO normalizado, sin entrenar.
        U0_train, UT_train: pares de entrenamiento ``(N, C, Nx)``.
        config: hiperparámetros.

    Returns:
        Historial con ``loss`` (pérdida media por época), ``train_time_s``
        (tiempo total, para E7) y ``n_params``.
    """
    torch.manual_seed(config.seed)
    x, y = _to_tensor(U0_train), _to_tensor(UT_train)
    model.fit_normalizers(x, y)
    model.to(config.device)

    loader = DataLoader(TensorDataset(x, y), batch_size=config.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(config.seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr,
                                 weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    history: list[float] = []
    t_start = time.perf_counter()
    model.train()
    for _ in range(config.epochs):
        epoch_loss, n_seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(config.device), yb.to(config.device)
            optimizer.zero_grad()
            loss = relative_l2(model.forward_normalized(xb), model.out_norm.encode(yb))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.shape[0]
            n_seen += xb.shape[0]
        scheduler.step()
        history.append(epoch_loss / n_seen)
    if config.device.startswith("cuda"):
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t_start
    model.eval()
    return {"loss": history, "train_time_s": train_time,
            "n_params": sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def evaluate_model(model: NormalizedFNO1d, U0: ArrayLike, UT: ArrayLike,
                   device: str = "cpu") -> dict[str, np.ndarray | float]:
    """Evalúa en unidades físicas, muestra a muestra (tiempos individuales para E7).

    Args:
        model: FNO normalizado y entrenado.
        U0, UT: pares de evaluación ``(N, C, Nx)``, con cualquier ``Nx``.
        device: dispositivo de inferencia.

    Returns:
        ``U_pred`` ``(N, C, Nx)``, ``rel_l2`` ``(N,)`` con su media y desviación
        (``rel_l2_mean`` y ``rel_l2_std``), e ``inference_times`` ``(N,)`` en
        segundos.
    """
    model.eval().to(device)
    x, y = _to_tensor(U0), _to_tensor(UT)
    preds, times = [], []
    for i in range(x.shape[0]):
        xi = x[i : i + 1].to(device)
        t0 = time.perf_counter()
        pi = model(xi)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        preds.append(pi.cpu())
    pred = torch.cat(preds)
    rel = relative_l2(pred, y, reduce=False).numpy()
    return {"U_pred": pred.numpy(), "rel_l2": rel, "rel_l2_mean": float(rel.mean()),
            "rel_l2_std": float(rel.std()), "inference_times": np.asarray(times)}
