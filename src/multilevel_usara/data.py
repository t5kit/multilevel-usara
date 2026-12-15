"""Test images, u-v coverages and noise.

Demo data: the 3C353 image and VLA u-v coverage used in DeepInverse's radio-interferometry
example, downloaded from DeepInverse's HuggingFace datasets into ``data/`` (git-ignored,
not redistributed here).
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import numpy as np
import torch

DEMO_IMAGE_URL = "https://huggingface.co/datasets/deepinv/images/resolve/main/3c353_gdth.npy"
DEMO_UV_URL = "https://huggingface.co/datasets/deepinv/degradations/resolve/main/uv_coordinates.npy"


def _download(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def load_demo(data_dir: str | Path = "data") -> tuple[torch.Tensor, torch.Tensor]:
    """3C353 image (1, 1, 512, 512) and VLA u-v points (2, m), m = 208,171, in radians."""
    data_dir = Path(data_dir)
    img = np.load(_download(DEMO_IMAGE_URL, data_dir / "3c353_gdth.npy"), allow_pickle=False)
    uv = np.load(_download(DEMO_UV_URL, data_dir / "uv_coordinates.npy"), allow_pickle=False)
    x = torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32))[None, None]
    uv = torch.from_numpy(np.ascontiguousarray(uv.T, dtype=np.float32))
    return x, uv


def add_noise(y0: torch.Tensor, input_snr_db: float, seed: int = 0) -> tuple[torch.Tensor, float]:
    """Add white complex Gaussian noise so that 10 log10(‖y0‖² / E‖ε‖²) = input_snr_db.

    Returns y = y0 + ε and σ, the standard deviation of each complex entry of ε
    (σ²/2 on the real and on the imaginary part).
    """
    m = y0.numel()
    power = torch.sum(y0.real**2 + y0.imag**2).item()
    sigma = math.sqrt(power / m / 10 ** (input_snr_db / 10))
    gen = torch.Generator().manual_seed(seed)
    noise = torch.complex(
        torch.randn(y0.shape, generator=gen), torch.randn(y0.shape, generator=gen)
    ) * (sigma / math.sqrt(2))
    return y0 + noise.to(device=y0.device, dtype=y0.dtype), sigma
