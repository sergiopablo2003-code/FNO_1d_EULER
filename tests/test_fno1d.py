"""Tests del FNO 1D normalizado (``src/models/fno1d.py``).

Se verifican la normalización afín por canal y su persistencia, y la
invarianza de discretización. Esa invarianza es exacta en la capa espectral
para entradas de banda limitada (``n_modes`` > contenido espectral). En el
modelo completo es aproximada, porque la no linealidad GELU genera armónicos
que en la malla gruesa sufren aliasing.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import torch

from src.data.diffusion import evaluate_on_grid, sample_fourier_coefficients
from src.models.fno1d import ChannelNormalizer, FNO1dConfig, NormalizedFNO1d


def _band_limited(n: int, nx: int, k_max: int = 8, seed: int = 0) -> torch.Tensor:
    """Campos de banda limitada (N, 1, nx), alineados por semilla entre mallas."""
    c = sample_fourier_coefficients(np.random.default_rng(seed), n, k_max, 1.5)
    return torch.tensor(evaluate_on_grid(c, nx), dtype=torch.float32)


def _small_model(c_in: int = 1, c_out: int = 1) -> NormalizedFNO1d:
    torch.manual_seed(0)
    return NormalizedFNO1d(FNO1dConfig(c_in, c_out, n_modes=16, hidden_channels=16, n_layers=2))


# --- Normalizador -----------------------------------------------------------

def test_normalizer_standardizes_each_channel_and_is_invertible() -> None:
    """Escalas muy distintas por canal (como rho, rho*u y E) quedan con media 0 y std 1."""
    gen = torch.Generator().manual_seed(1)
    scales = torch.tensor([1.0, 1e-3, 250.0]).view(1, 3, 1)
    offsets = torch.tensor([1.0, 0.0, 2.5e3]).view(1, 3, 1)
    data = torch.randn(40, 3, 64, generator=gen) * scales + offsets
    norm = ChannelNormalizer(3).fit(data)
    z = norm.encode(data)
    torch.testing.assert_close(z.mean(dim=(0, 2)), torch.zeros(3), atol=1e-4, rtol=0)
    torch.testing.assert_close(z.std(dim=(0, 2)), torch.ones(3), atol=1e-4, rtol=0)
    torch.testing.assert_close(norm.decode(z), data, rtol=1e-5, atol=1e-4)


def test_constant_channel_uses_std_floor_without_nans() -> None:
    """Un canal constante (por ejemplo rho*u = 0 en reposo) no debe dividir por cero."""
    data = torch.randn(10, 2, 32)
    data[:, 1] = 0.0
    norm = ChannelNormalizer(2, eps=1e-6).fit(data)
    assert norm.std[0, 1, 0].item() == pytest.approx(1e-6)
    z = norm.encode(data)
    assert torch.isfinite(z).all()
    torch.testing.assert_close(norm.decode(z), data)


def test_unfitted_normalizer_and_wrong_shapes_raise() -> None:
    norm = ChannelNormalizer(1)
    with pytest.raises(RuntimeError):
        norm.encode(torch.zeros(1, 1, 8))
    with pytest.raises(ValueError):
        norm.fit(torch.zeros(4, 3, 8))
    model = _small_model()
    model.fit_normalizers(torch.randn(4, 1, 32), torch.randn(4, 1, 32))
    with pytest.raises(ValueError):
        model(torch.zeros(2, 3, 32))


# --- Persistencia -----------------------------------------------------------

def test_statistics_are_buffers_not_trainable_and_survive_checkpoint() -> None:
    model = _small_model()
    u = _band_limited(6, 128)
    model.fit_normalizers(u, 0.5 * u + 1.0)
    trainable = {name for name, _ in model.named_parameters()}
    assert not any("norm" in name for name in trainable)
    for key in ("in_norm.mean", "in_norm.std", "out_norm.mean", "out_norm.std"):
        assert key in model.state_dict()

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = _small_model()
    torch.manual_seed(123)  # pesos distintos antes de cargar
    # Carga segura: el checkpoint sólo debe contener tensores (sin '_metadata' de neuralop).
    state = torch.load(buffer, weights_only=True)
    assert all(torch.is_tensor(v) for v in state.values())
    restored.load_state_dict(state)
    model.eval()
    restored.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(u), model(u), rtol=0, atol=0)


# --- Invarianza de discretización ------------------------------------------

def test_spectral_layer_is_exactly_discretization_invariant() -> None:
    """La convolución espectral de una entrada de banda limitada no depende de Nx."""
    model = _small_model()
    conv = model.fno.fno_blocks.convs[0]
    hidden = model.config.hidden_channels
    coarse = _band_limited(3, 128).repeat(1, hidden, 1)
    fine = _band_limited(3, 512).repeat(1, hidden, 1)
    with torch.no_grad():
        out_c, out_f = conv(coarse), conv(fine)
    scale = out_c.abs().max().item()
    assert (out_f[..., ::4] - out_c).abs().max().item() < 1e-6 * max(scale, 1.0)


def test_full_model_is_approximately_discretization_invariant() -> None:
    """Modelo completo: discrepancia pequeña, no nula, por aliasing de la GELU.

    Valor medido con este modelo sin entrenar: unos 4e-5 relativo. La cota de
    1e-3 deja margen y detectaría una dependencia real de la resolución (por
    ejemplo, una normalización de la FFT que escale con Nx).
    """
    model = _small_model().eval()
    model.fit_normalizers(_band_limited(8, 128), _band_limited(8, 128))
    with torch.no_grad():
        out_c = model(_band_limited(3, 128, seed=5))
        out_f = model(_band_limited(3, 512, seed=5))
    rel = ((out_f[..., ::4] - out_c).norm() / out_c.norm()).item()
    assert rel < 1e-3


@pytest.mark.parametrize(("channels", "nx"), [(1, 64), (3, 256), (3, 1024)])
def test_output_shape_for_any_resolution_and_channels(channels: int, nx: int) -> None:
    model = _small_model(channels, channels).eval()
    model.fit_normalizers(torch.randn(4, channels, 64), torch.randn(4, channels, 64))
    with torch.no_grad():
        out = model(torch.randn(2, channels, nx))
    assert out.shape == (2, channels, nx)
    assert torch.isfinite(out).all()
