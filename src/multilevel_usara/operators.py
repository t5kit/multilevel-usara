"""Radio-interferometric measurement operators and the data-domain coarse levels.

Notation follows arXiv:2403.13385:
    y = Φx + ε,   Φ = GFZ   (zero-padding Z, 2D FFT F, interpolation G to the u-v points)
    Coarse level: L_H(x) = ½‖SΦx − Sy‖², where S keeps the shortest baselines.

Φ is built with ``deepinv.physics.RadioInterferometry``. Its adjoint keeps the real part,
so Φ is treated as a linear map from real images R^n to complex visibilities C^m, with the
real inner product Re⟨·,·⟩ on C^m. Φ* is then the adjoint of that map.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from deepinv.physics import RadioInterferometry

# NUFFT settings shared by every level, so that SΦ is exactly a row subset of Φ.
K_OVERSAMPLING = 2.0
INTERP_POINTS = 7


def make_operator(
    img_size: tuple[int, int],
    samples_loc: torch.Tensor,
    device: torch.device | str = "cpu",
) -> RadioInterferometry:
    """Build Φ = GFZ for the u-v points ``samples_loc`` (shape (2, m), radians in [-π, π))."""
    if samples_loc.ndim != 2 or samples_loc.shape[0] != 2:
        raise ValueError(f"samples_loc must have shape (2, m), got {tuple(samples_loc.shape)}")
    return RadioInterferometry(
        img_size=img_size,
        samples_loc=samples_loc,
        k_oversampling=K_OVERSAMPLING,
        interp_points=INTERP_POINTS,
        real_projection=True,
        device=device,
    )


def radius_order(samples_loc: torch.Tensor) -> torch.Tensor:
    """Indices of the u-v points sorted by radius |u-v|, shortest baselines first.

    A stable sort is used so that ties are broken by the original order, which makes the
    selection reproducible.
    """
    radius = torch.linalg.vector_norm(samples_loc, dim=0)
    return torch.sort(radius, stable=True).indices


@dataclass
class Level:
    """One level of the hierarchy: Φ_H = SΦ and the data Sy.

    ``indices`` are the positions of the kept visibilities in the full data (the rows of Φ
    kept by S). Level 0 is the fine level (S = I).
    """

    physics: RadioInterferometry
    y: torch.Tensor
    indices: torch.Tensor

    @property
    def n_vis(self) -> int:
        return int(self.indices.numel())


def build_levels(
    img_size: tuple[int, int],
    samples_loc: torch.Tensor,
    y: torch.Tensor,
    n_levels: int = 3,
    ratio: float = 0.5,
    device: torch.device | str = "cpu",
) -> list[Level]:
    """Build the fine level and ``n_levels - 1`` coarse levels in the data domain.

    Each coarse level keeps the ``ratio`` fraction of the visibilities of the level above,
    choosing the points with the smallest |u-v| radius (shortest baselines). The points are
    sorted once, so every coarse level is a subset of the level above (nested S).

    ``y`` holds the visibilities with the measurement index on the last axis, as returned
    by ``RadioInterferometry.A`` (shape (B, C, m)).
    """
    if n_levels < 1:
        raise ValueError("n_levels must be at least 1")
    if not 0.0 < ratio < 1.0:
        raise ValueError("ratio must be in (0, 1)")
    m = samples_loc.shape[1]
    if y.shape[-1] != m:
        raise ValueError(f"y has {y.shape[-1]} visibilities but samples_loc has {m}")

    samples_loc = samples_loc.to(device)
    y = y.to(device)
    order = radius_order(samples_loc)

    levels = [
        Level(
            physics=make_operator(img_size, samples_loc, device),
            y=y,
            indices=torch.arange(m, device=samples_loc.device),
        )
    ]
    n_keep = m
    for _ in range(1, n_levels):
        n_keep = max(1, int(round(n_keep * ratio)))
        # Keep the original order of the selected points: S only removes rows of Φ.
        idx = torch.sort(order[:n_keep]).values
        levels.append(
            Level(
                physics=make_operator(img_size, samples_loc[:, idx], device),
                y=y[..., idx],
                indices=idx,
            )
        )
    return levels


def operator_norm_sq(
    physics: RadioInterferometry,
    img_size: tuple[int, int],
    n_iter: int = 200,
    tol: float = 1e-6,
    seed: int = 0,
) -> float:
    """Estimate ‖Φ‖² (largest eigenvalue of Φ*Φ) by power iteration.

    Stops when the relative change of the estimate is below ``tol`` or after ``n_iter``
    iterations. Used for the step sizes τ < 1/β with β = ‖Φ‖² (and β_H = ‖SΦ‖²).
    """
    device = physics.samples_loc.device
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(1, 1, *img_size, generator=gen).to(device)
    x = x / torch.linalg.vector_norm(x)
    est = 0.0
    for _ in range(n_iter):
        z = physics.A_adjoint(physics.A(x))  # Φ*Φ x
        new_est = torch.sum(x * z).item()  # Rayleigh quotient, ‖x‖ = 1
        x = z / torch.linalg.vector_norm(z)
        if est > 0 and abs(new_est - est) <= tol * abs(new_est):
            return new_est
        est = new_est
    return est
