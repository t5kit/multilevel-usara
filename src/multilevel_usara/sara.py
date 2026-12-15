"""SARA dictionary Ψ, the weighted ℓ1 + positivity prox, and its Moreau–Yosida smoothing.

Notation follows arXiv:2403.13385:
    R(x, W) = ‖W Ψ* x‖₁ + ι₊(x)
    Ψ: concatenation of the Daubechies bases db1–db8 and the Dirac basis, each scaled by
       1/√9 = 1/3, so that Ψ Ψ* = I (Ψ* is an isometry, ‖Ψ‖ = 1).

Coefficients Ψ* x are stored as one tensor of shape (B, C, N), N = total number of
coefficients over all bases, so that the weights W are a tensor of the same shape (or a
scalar) applied elementwise.

Wavelets use ptwt with zero padding at the boundary ("zero" mode): with this mode the
analysis operator is an isometry and ``waverec2`` followed by cropping is its exact
adjoint (checked in tests/test_sara.py).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import ptwt
import torch

SARA_BASES = ("db1", "db2", "db3", "db4", "db5", "db6", "db7", "db8", "dirac")


class SARA:
    """SARA analysis Ψ* and synthesis Ψ for images of size ``img_size``.

    ``bases`` lists the Daubechies wavelets ("db1", ...) and/or "dirac". ``level`` is the
    number of wavelet decomposition levels (not given in the paper; 4 by default).
    """

    def __init__(
        self,
        img_size: tuple[int, int],
        bases: tuple[str, ...] = SARA_BASES,
        level: int = 4,
    ):
        self.img_size = tuple(img_size)
        self.bases = tuple(bases)
        self.level = level
        self.scale = 1.0 / math.sqrt(len(self.bases))
        # Coefficient shapes of each basis, found once with a dummy image.
        dummy = torch.zeros(1, *self.img_size, dtype=torch.float64)
        self._shapes: list[list] = []
        for b in self.bases:
            if b == "dirac":
                self._shapes.append([self.img_size])
            else:
                coeffs = ptwt.wavedec2(dummy, b, mode="zero", level=level)
                shapes = [tuple(coeffs[0].shape[-2:])]
                shapes += [tuple(tuple(d.shape[-2:]) for d in lv) for lv in coeffs[1:]]
                self._shapes.append(shapes)
        self._sizes = [self._basis_size(s) for s in self._shapes]
        self.n_coeffs = sum(self._sizes)

    @staticmethod
    def _basis_size(shapes) -> int:
        size = math.prod(shapes[0])
        for lv in shapes[1:]:
            size += sum(math.prod(s) for s in lv)
        return size

    def adjoint(self, x: torch.Tensor) -> torch.Tensor:
        """Ψ* x: image (B, C, H, W) → coefficients (B, C, N)."""
        lead = x.shape[:-2]
        xb = x.reshape(-1, *self.img_size)
        parts = []
        for b in self.bases:
            if b == "dirac":
                parts.append(xb.flatten(1))
            else:
                coeffs = ptwt.wavedec2(xb, b, mode="zero", level=self.level)
                parts.append(coeffs[0].flatten(1))
                parts += [d.flatten(1) for lv in coeffs[1:] for d in lv]
        return (torch.cat(parts, dim=1) * self.scale).reshape(*lead, self.n_coeffs)

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """Ψ c: coefficients (B, C, N) → image (B, C, H, W)."""
        lead = c.shape[:-1]
        cb = c.reshape(-1, self.n_coeffs)
        height, width = self.img_size
        out = torch.zeros(cb.shape[0], height, width, dtype=c.dtype, device=c.device)
        for b, shapes, part in zip(
            self.bases, self._shapes, torch.split(cb, self._sizes, dim=1), strict=True
        ):
            if b == "dirac":
                out = out + part.reshape(-1, height, width)
                continue
            sizes = [math.prod(shapes[0])] + [math.prod(s) for lv in shapes[1:] for s in lv]
            pieces = iter(torch.split(part, sizes, dim=1))
            coeffs = [next(pieces).reshape(-1, *shapes[0])]
            for lv in shapes[1:]:
                coeffs.append(tuple(next(pieces).reshape(-1, *s) for s in lv))
            out = out + ptwt.waverec2(coeffs, b)[..., :height, :width]
        return (out * self.scale).reshape(*lead, height, width)

    __call__ = forward


def weighted_l1(coeffs: torch.Tensor, weights: torch.Tensor | float) -> torch.Tensor:
    """‖W c‖₁ for coefficients c = Ψ* x and diagonal weights W (tensor or scalar)."""
    return torch.sum(weights * coeffs.abs())


class ProxResult(NamedTuple):
    x: torch.Tensor  # prox_{τR(·,W)}(z)
    u: torch.Tensor  # final dual variable (pass back as u0 for a warm start)
    n_iter: int


def prox_weighted_l1_pos(
    z: torch.Tensor,
    tau: float,
    weights: torch.Tensor | float,
    sara: SARA,
    u0: torch.Tensor | None = None,
    max_iter: int = 200,
    tol: float = 1e-4,
) -> ProxResult:
    """prox_{τR(·,W)}(z) = argmin_{x ≥ 0} ½‖x − z‖² + τ‖W Ψ* x‖₁, by dual forward-backward.

    Iterations (dual step μ = 1, valid since ‖Ψ‖² = 1 < 2):
        x_k     = P₊(z − Ψ u_k)
        u_{k+1} = clip(u_k + μ Ψ* x_k, −τW, τW)
    Every x_k is feasible (x_k ≥ 0). Stops when ‖x_{k+1} − x_k‖ ≤ tol ‖x_{k+1}‖ or after
    ``max_iter`` dual updates. Neither the stopping rule nor μ is given in the paper.
    """
    mu = 1.0
    thr = tau * weights
    u = torch.zeros(*z.shape[:-2], sara.n_coeffs, dtype=z.dtype, device=z.device)
    if u0 is not None:
        u = _clip(u0, thr)
    x = torch.clamp(z - sara.forward(u), min=0)
    n_iter = 0
    while n_iter < max_iter:
        n_iter += 1
        u = _clip(u + mu * sara.adjoint(x), thr)
        x_new = torch.clamp(z - sara.forward(u), min=0)
        converged = torch.linalg.vector_norm(x_new - x) <= tol * torch.linalg.vector_norm(x_new)
        x = x_new
        if converged:
            break
    return ProxResult(x=x, u=u, n_iter=n_iter)


def _clip(u: torch.Tensor, thr: torch.Tensor | float) -> torch.Tensor:
    if isinstance(thr, torch.Tensor):
        return torch.maximum(torch.minimum(u, thr), -thr)
    return u.clamp(-thr, thr)


def moreau_yosida_value(
    x: torch.Tensor, weights: torch.Tensor | float, gamma: float, sara: SARA
) -> torch.Tensor:
    """R_γ(x) = env_γ(‖W·‖₁)(Ψ* x): weighted Huber function of the coefficients.

    The paper only says R_γ is a Moreau–Yosida smoothing of the weighted ℓ1 term (not of
    the positivity constraint) with a closed-form gradient. We smooth in the coefficient
    domain, which gives that closed form:
        env_γ(w|·|)(c) = c²/(2γ)            if |c| ≤ γw
                       = w|c| − γw²/2       otherwise.
    """
    return _huber(sara.adjoint(x), weights, gamma)


def _huber(c: torch.Tensor, weights: torch.Tensor | float, gamma: float) -> torch.Tensor:
    w = torch.as_tensor(weights, dtype=c.dtype, device=c.device)
    a = c.abs()
    small = a <= gamma * w
    return torch.sum(torch.where(small, a**2 / (2 * gamma), w * a - gamma * w**2 / 2))


def moreau_yosida_grad(
    x: torch.Tensor, weights: torch.Tensor | float, gamma: float, sara: SARA
) -> torch.Tensor:
    """∇R_γ(x) = Ψ clip(Ψ* x / γ, −W, W). Lipschitz constant ≤ ‖Ψ‖²/γ = 1/γ."""
    return sara.forward(_clip(sara.adjoint(x) / gamma, weights))


def moreau_yosida_value_and_grad(
    x: torch.Tensor, weights: torch.Tensor | float, gamma: float, sara: SARA
) -> tuple[torch.Tensor, torch.Tensor]:
    """(R_γ(x), ∇R_γ(x)) with one Ψ* and one Ψ."""
    c = sara.adjoint(x)
    return _huber(c, weights, gamma), sara.forward(_clip(c / gamma, weights))
