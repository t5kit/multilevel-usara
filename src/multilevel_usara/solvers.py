"""FB and FISTA for one weighted uSARA problem.

    minimize  F(x) = L(x) + R(x, W),
    L(x) = ½‖Φx − y‖²,   R(x, W) = ‖W Ψ* x‖₁ + ι₊(x)          (arXiv:2403.13385)

The prox of R has no closed form and is computed with dual forward-backward
sub-iterations (``sara.prox_weighted_l1_pos``), warm-started from the previous dual variable.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .bench import Stopwatch
from .sara import SARA, prox_weighted_l1_pos, weighted_l1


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


def snr_db(x: torch.Tensor, x_true: torch.Tensor) -> float:
    """Reconstruction SNR: 20 log10(‖x_true‖ / ‖x − x_true‖)."""
    err = torch.linalg.vector_norm(x - x_true)
    return (20 * torch.log10(torch.linalg.vector_norm(x_true) / err)).item()


@dataclass
class History:
    """Traces recorded every ``record_every`` iterations (and at k = 0 and at the end).

    ``time`` is the algorithm's wall-clock time in seconds, excluding the recording.
    ``inner_iters`` has one entry per outer iteration (dual FB sub-iterations).
    """

    iters: list[int] = field(default_factory=list)
    time: list[float] = field(default_factory=list)
    objective: list[float] = field(default_factory=list)
    snr: list[float] = field(default_factory=list)
    inner_iters: list[int] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "iters": self.iters,
            "time": self.time,
            "objective": self.objective,
            "snr": self.snr,
            "inner_iters": self.inner_iters,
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
) -> SolverResult:
    """Common loop of FB and FISTA.

    Stops after ``n_iter`` iterations or when the algorithm time exceeds ``time_budget``
    seconds. τ defaults to 1/β. The prox at iteration k stops at the relative tolerance
    ``prox_tol / k**prox_tol_decay`` (or after ``prox_max_iter`` dual steps): a decay > 1
    makes the prox errors shrink along the iterations, as the convergence theory of inexact
    FISTA asks for summable errors. Objective and SNR (if ``x_true`` is given) are recorded
    every ``record_every`` iterations with the clock stopped.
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
        res = prox_weighted_l1_pos(
            z - tau * problem.grad_data(z),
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
