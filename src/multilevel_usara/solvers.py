"""FB, FISTA and IML-FISTA for one weighted uSARA problem.

    minimize  F(x) = L(x) + R(x, W),
    L(x) = ½‖Φx − y‖²,   R(x, W) = ‖W Ψ* x‖₁ + ι₊(x)          (arXiv:2403.13385)

The prox of R has no closed form and is computed with dual forward-backward
sub-iterations (``sara.prox_weighted_l1_pos``), warm-started from the previous dual variable.

IML-FISTA adds, before some FISTA iterations, a multilevel (ML) step on the extrapolated
point z_k, with coarse models in the data domain:
    F_H(x) = L_H(x) + ⟨v_H, x⟩,   L_H(x) = ½‖SΦx − Sy‖²,   R_H = 0,
    v_H = ∇(L + R_γ)(z_k) − ∇L_H(z_k)        (first-order coherence: ∇F_H(z_k) = ∇(L + R_γ)(z_k))
    z⁺ = p gradient steps on F_H from z_k (step τ_H = 1/β_H, β_H = ‖SΦ‖²)
    z_k ← z_k + α_H (z⁺ − z_k)
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, field

import torch

from .bench import Stopwatch
from .operators import Level, operator_norm_sq
from .sara import (
    SARA,
    moreau_yosida_value,
    moreau_yosida_value_and_grad,
    prox_weighted_l1_pos,
    weighted_l1,
)


@dataclass
class Problem:
    """Data of one weighted problem: Φ, y, W (tensor or scalar), Ψ and β = ‖Φ‖²."""

    physics: torch.nn.Module
    y: torch.Tensor
    weights: torch.Tensor | float
    sara: SARA
    beta: float

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        return self.physics.A(x) - self.y

    def grad_data(self, x: torch.Tensor) -> torch.Tensor:
        """∇L(x) = Φ*(Φx − y)."""
        return self.physics.A_adjoint(self.residual(x))

    def objective(self, x: torch.Tensor) -> float:
        """F(x) = ½‖Φx − y‖² + ‖W Ψ* x‖₁ (x is assumed ≥ 0)."""
        r = self.residual(x)
        data = 0.5 * torch.sum(r.real**2 + r.imag**2)
        return (data + weighted_l1(self.sara.adjoint(x), self.weights)).item()

    def smoothed_objective(self, x: torch.Tensor, gamma: float) -> float:
        """(L + R_γ)(x): data term plus the Moreau–Yosida smoothing of ‖W Ψ* x‖₁."""
        r = self.residual(x)
        data = 0.5 * torch.sum(r.real**2 + r.imag**2)
        return (data + moreau_yosida_value(x, self.weights, gamma, self.sara)).item()


def snr_db(x: torch.Tensor, x_true: torch.Tensor) -> float:
    """Reconstruction SNR: 20 log10(‖x_true‖ / ‖x − x_true‖)."""
    err = torch.linalg.vector_norm(x - x_true)
    return (20 * torch.log10(torch.linalg.vector_norm(x_true) / err)).item()


@dataclass
class History:
    """Traces recorded every ``record_every`` iterations (and at k = 0 and at the end).

    ``time`` is the algorithm's wall-clock time in seconds, excluding the recording.
    ``inner_iters`` has one entry per outer iteration (dual FB sub-iterations).
    ``ml_iters`` lists the iterations k whose ML step was accepted, ``ml_rejected`` those
    whose ML step was computed but rejected by the safeguard (IML-FISTA only).
    """

    iters: list[int] = field(default_factory=list)
    time: list[float] = field(default_factory=list)
    objective: list[float] = field(default_factory=list)
    snr: list[float] = field(default_factory=list)
    inner_iters: list[int] = field(default_factory=list)
    ml_iters: list[int] = field(default_factory=list)
    ml_rejected: list[int] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "iters": self.iters,
            "time": self.time,
            "objective": self.objective,
            "snr": self.snr,
            "inner_iters": self.inner_iters,
            "ml_iters": self.ml_iters,
            "ml_rejected": self.ml_rejected,
        }


@dataclass
class SolverResult:
    x: torch.Tensor
    history: History


def fb(problem: Problem, **kwargs) -> SolverResult:
    """Forward-backward: x_{k+1} = prox_{τR}(x_k − τ∇L(x_k)). See ``_run`` for options."""
    return _run(problem, accelerate=False, **kwargs)


def fista(problem: Problem, a: float = 4.0, **kwargs) -> SolverResult:
    """FISTA with Chambolle–Dossal inertia t_k = (k + a − 1)/a (a > 2):

        z_k     = x_k + ((t_k − 1)/t_{k+1}) (x_k − x_{k−1})
        x_{k+1} = prox_{τR}(z_k − τ∇L(z_k))

    See ``_run`` for the other options.
    """
    if a <= 2:
        raise ValueError("a must be > 2")
    return _run(problem, accelerate=True, a=a, **kwargs)


@dataclass
class CoarseModel:
    """Coarse level H: Φ_H = SΦ, the data Sy and β_H = ‖SΦ‖²."""

    physics: torch.nn.Module
    y: torch.Tensor
    beta: float

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        """Φ_H x − Sy."""
        return self.physics.A(x) - self.y

    def grad(self, x: torch.Tensor) -> torch.Tensor:
        """∇L_H(x) = Φ_H*(Φ_H x − Sy)."""
        return self.physics.A_adjoint(self.residual(x))

    def objective(self, x: torch.Tensor, v: torch.Tensor, r: torch.Tensor | None = None):
        """F_H(x) = ½‖Φ_H x − Sy‖² + ⟨v_H, x⟩ (a 0-d tensor); pass r = Φ_H x − Sy to reuse it."""
        r = self.residual(x) if r is None else r
        return 0.5 * torch.sum(r.real**2 + r.imag**2) + torch.sum(v * x)


def coarse_models(levels: list[Level], img_size: tuple[int, int]) -> list[CoarseModel]:
    """Coarse models from ``operators.build_levels`` output (level 0, the fine one, skipped)."""
    return [
        CoarseModel(lev.physics, lev.y, operator_norm_sq(lev.physics, img_size))
        for lev in levels[1:]
    ]


def coarse_descent(
    x: torch.Tensor,
    model: CoarseModel,
    v: torch.Tensor,
    p: int,
    grad_l: torch.Tensor | None = None,
) -> torch.Tensor:
    """p gradient steps on F_H(x) = L_H(x) + ⟨v, x⟩ with τ_H = 1/β_H (F_H decreases).

    ``grad_l`` = ∇L_H(x) at the starting point, if already known (saves one Φ_H*Φ_H).
    """
    tau_h = 1.0 / model.beta
    for i in range(p):
        g = grad_l if (i == 0 and grad_l is not None) else model.grad(x)
        x = x - tau_h * (g + v)
    return x


def coarse_correction(
    z: torch.Tensor,
    g: torch.Tensor,
    models: list[CoarseModel],
    p: int = 5,
    alpha: float = 1.0,
) -> torch.Tensor:
    """z⁺ from z for the first model in ``models``, whose gradient at z must match ``g``.

    v_H = g − ∇L_H(z), then p gradient steps on F_H. With more than one model (several
    coarse levels), the next coarser model first corrects z in the same way, with the
    target gradient ∇F_H(z) = g (V-cycle): z ← z + α (z⁺_{H+1} − z).

    Safeguard (not in the paper): the correction from the coarser model is kept only if
    it decreases F_H. Coarse models can have fewer visibilities than pixels, so F_H is
    then unbounded below along the null space of SΦ and long coarse steps can diverge.
    """
    model = models[0]
    r_z = model.residual(z)
    grad_l = model.physics.A_adjoint(r_z)  # ∇L_H(z), reused by the first coarse step
    v = g - grad_l
    x = z
    if len(models) > 1:
        cand = z + alpha * (coarse_correction(z, g, models[1:], p, alpha) - z)
        r_c = model.residual(cand)
        if model.objective(cand, v, r_c) < model.objective(z, v, r_z):
            x, grad_l = cand, model.physics.A_adjoint(r_c)
    return coarse_descent(x, model, v, p, grad_l)


def iml_fista(
    problem: Problem,
    coarse: list[CoarseModel],
    ml_iters: int | Collection[int] = 10,
    p: int = 5,
    alpha: float = 1.0,
    gamma: float | None = None,
    a: float = 4.0,
    **kwargs,
) -> SolverResult:
    """IML-FISTA: FISTA with an ML step on z_k at the iterations in ``ml_iters``.

    ``ml_iters`` is either K (ML steps at k = 1, …, K) or the set of iterations k.
    ``coarse`` lists the coarse models from fine to coarse (``coarse_models``).
    γ (Moreau–Yosida parameter of R_γ) defaults to τ = 1/β; α is α_H. With no ML
    iteration this is exactly ``fista``. See ``_run`` for the other options.

    Safeguard (not in the paper): the corrected z_k is kept only if it decreases the
    smoothed objective L + R_γ; otherwise the iteration is a plain FISTA step.
    """
    if a <= 2:
        raise ValueError("a must be > 2")
    if not coarse:
        raise ValueError("at least one coarse model is needed")
    ml_set = set(range(1, ml_iters + 1)) if isinstance(ml_iters, int) else set(ml_iters)
    tau = kwargs.get("tau") or 1.0 / problem.beta
    gamma = tau if gamma is None else gamma

    w, sara = problem.weights, problem.sara

    def ml_step(z: torch.Tensor, k: int) -> tuple[torch.Tensor, bool, torch.Tensor] | None:
        if k not in ml_set:
            return None
        # residuals are reused: the gradient of L at the returned point goes back to the
        # FISTA step, so an ML iteration costs one more Φ*Φ than a FISTA iteration
        r_z = problem.residual(z)
        grad_l = problem.physics.A_adjoint(r_z)
        m_z, grad_m = moreau_yosida_value_and_grad(z, w, gamma, sara)
        g = grad_l + grad_m  # ∇(L + R_γ)(z)
        cand = z + alpha * (coarse_correction(z, g, coarse, p, alpha) - z)
        r_c = problem.residual(cand)
        f_c = 0.5 * torch.sum(r_c.real**2 + r_c.imag**2) + moreau_yosida_value(cand, w, gamma, sara)
        f_z = 0.5 * torch.sum(r_z.real**2 + r_z.imag**2) + m_z
        if f_c < f_z:
            return cand, True, problem.physics.A_adjoint(r_c)
        return z, False, grad_l

    return _run(problem, accelerate=True, a=a, ml_step=ml_step, **kwargs)


def _run(
    problem: Problem,
    accelerate: bool,
    a: float = 4.0,
    x0: torch.Tensor | None = None,
    n_iter: int = 100,
    time_budget: float | None = None,
    tau: float | None = None,
    prox_max_iter: int = 50,
    prox_tol: float = 1e-4,
    prox_tol_decay: float = 0.0,
    record_every: int = 1,
    x_true: torch.Tensor | None = None,
    ml_step: Callable[[torch.Tensor, int], tuple | None] | None = None,
) -> SolverResult:
    """Common loop of FB, FISTA and IML-FISTA.

    Stops after ``n_iter`` iterations or when the algorithm time exceeds ``time_budget``
    seconds. τ defaults to 1/β. The prox at iteration k stops at the relative tolerance
    ``prox_tol / k**prox_tol_decay`` (or after ``prox_max_iter`` dual steps): a decay > 1
    makes the prox errors shrink along the iterations, as the convergence theory of inexact
    FISTA asks for summable errors. Objective and SNR (if ``x_true`` is given) are recorded
    every ``record_every`` iterations with the clock stopped. ``ml_step(z, k)`` returns
    (z_k, accepted, ∇L(z_k)), or None when iteration k has no ML step.
    """
    y = problem.y
    device = y.device
    img_size = problem.sara.img_size
    tau = 1.0 / problem.beta if tau is None else tau
    x = torch.zeros(*y.shape[:-1], *img_size, device=device) if x0 is None else x0.clone()
    x_prev = x
    u = None  # dual variable of the prox, reused as warm start
    hist = History()
    watch = Stopwatch(device)

    def record(k: int) -> None:
        hist.iters.append(k)
        hist.time.append(watch.elapsed)
        hist.objective.append(problem.objective(x))
        if x_true is not None:
            hist.snr.append(snr_db(x, x_true))

    record(0)
    k = 0
    while k < n_iter and (time_budget is None or watch.elapsed < time_budget):
        k += 1
        watch.start()
        if accelerate:
            t_k, t_next = (k + a - 1) / a, (k + a) / a
            z = x + ((t_k - 1) / t_next) * (x - x_prev)
        else:
            z = x
        grad_z = None
        if ml_step is not None:
            out = ml_step(z, k)
            if out is not None:
                z, accepted, grad_z = out
                (hist.ml_iters if accepted else hist.ml_rejected).append(k)
        if grad_z is None:
            grad_z = problem.grad_data(z)
        res = prox_weighted_l1_pos(
            z - tau * grad_z,
            tau,
            problem.weights,
            problem.sara,
            u0=u,
            max_iter=prox_max_iter,
            tol=prox_tol / k**prox_tol_decay,
        )
        x_prev, x, u = x, res.x, res.u
        watch.stop()
        hist.inner_iters.append(res.n_iter)
        if k % record_every == 0:
            record(k)
    if hist.iters[-1] != k:
        record(k)
    return SolverResult(x=x, history=hist)
