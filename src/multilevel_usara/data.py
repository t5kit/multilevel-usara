"""Test images, u-v coverages and noise.

Demo data: the 3C353 image and VLA u-v coverage used in DeepInverse's radio-interferometry
example, downloaded from DeepInverse's HuggingFace datasets into ``data/`` (git-ignored,
not redistributed here).

MeerKAT: the 64 antenna positions (ITRF X, Y, Z in metres) are downloaded at run time
from the ``simms`` package's observatory table into ``data/``. They are not copied into
this repository (that repository is GPL-2.0). The u-v coverage is then simulated by Earth
rotation synthesis.
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import numpy as np
import torch

DEMO_IMAGE_URL = "https://huggingface.co/datasets/deepinv/images/resolve/main/3c353_gdth.npy"
DEMO_UV_URL = "https://huggingface.co/datasets/deepinv/degradations/resolve/main/uv_coordinates.npy"
MEERKAT_ANTENNAS_URL = (
    "https://raw.githubusercontent.com/ratt-ru/simms/master/simms/observatories/meerkat.itrf.txt"
)
# Array reference (SARAO, "MeerKAT specifications"): 30°42'39.8" S, 21°26'38.0" E
MEERKAT_LON_DEG = 21 + 26 / 60 + 38.0 / 3600
MEERKAT_LAT_DEG = -(30 + 42 / 60 + 39.8 / 3600)
SPEED_OF_LIGHT = 299_792_458.0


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


def load_meerkat_antennas(data_dir: str | Path = "data") -> np.ndarray:
    """ITRF positions of the 64 MeerKAT antennas, shape (64, 3), in metres."""
    path = _download(MEERKAT_ANTENNAS_URL, Path(data_dir) / "meerkat.itrf.txt")
    xyz = np.loadtxt(path, usecols=(0, 1, 2), dtype=np.float64)
    if xyz.shape != (64, 3):
        raise ValueError(f"expected 64 antennas, got array of shape {xyz.shape}")
    return xyz


def earth_rotation_uv(
    xyz: np.ndarray,
    n_time: int,
    dec_deg: float = -40.0,
    hour_angle_hours: tuple[float, float] = (-4.0, 4.0),
    freq_hz: float = 1.4e9,
    lon_deg: float = MEERKAT_LON_DEG,
) -> np.ndarray:
    """u-v points in wavelengths, shape (2, n_baselines × n_time), baseline-major.

    Every pair of antennas (i < j) gives a baseline b = X_j − X_i. b is rotated about the
    Earth axis so that X points to the array meridian, then, for each hour angle H
    (n_time values evenly spaced in ``hour_angle_hours``) and source declination δ:
        u = sin H · X + cos H · Y
        v = −sin δ cos H · X + sin δ sin H · Y + cos δ · Z
    (Thompson, Moran & Swenson, eq. 4.1). One frequency, no elevation limit, w ignored.
    """
    n_ant = xyz.shape[0]
    i, j = np.triu_indices(n_ant, k=1)
    b = (xyz[j] - xyz[i]) * (freq_hz / SPEED_OF_LIGHT)  # (n_bl, 3) in wavelengths
    lon = np.deg2rad(lon_deg)
    bx = b[:, 0] * np.cos(lon) + b[:, 1] * np.sin(lon)
    by = -b[:, 0] * np.sin(lon) + b[:, 1] * np.cos(lon)
    bz = b[:, 2]
    h = np.deg2rad(15.0 * np.linspace(*hour_angle_hours, n_time))  # 1 h = 15°
    dec = np.deg2rad(dec_deg)
    sh, ch = np.sin(h)[None, :], np.cos(h)[None, :]
    u = sh * bx[:, None] + ch * by[:, None]
    v = -np.sin(dec) * ch * bx[:, None] + np.sin(dec) * sh * by[:, None] + np.cos(dec) * bz[:, None]
    return np.stack([u.ravel(), v.ravel()])


def scale_uv(uv: np.ndarray, superresolution: float = 1.5) -> torch.Tensor:
    """Scale u-v points to radians so that the longest one has radius π / superresolution."""
    r_max = np.sqrt((uv**2).sum(axis=0)).max()
    return torch.from_numpy((uv * (np.pi / superresolution / r_max)).astype(np.float32))


def meerkat_uv(
    n_time: int,
    dec_deg: float = -40.0,
    superresolution: float = 1.5,
    data_dir: str | Path = "data",
) -> torch.Tensor:
    """Simulated MeerKAT coverage in radians, shape (2, 2016 × n_time).

    The paper uses 5,000 points per baseline (m = 10,080,000); declination, observation
    length, frequency and pixel size are not given there (choices documented above).
    """
    xyz = load_meerkat_antennas(data_dir)
    return scale_uv(earth_rotation_uv(xyz, n_time, dec_deg=dec_deg), superresolution)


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
