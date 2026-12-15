import torch

from multilevel_usara.sara import moreau_yosida_grad
from multilevel_usara.solvers import (
    coarse_correction,
    coarse_descent,
    fista,
    iml_fista,
)


def _rand_like(x, seed):
    return torch.rand(x.shape, generator=torch.Generator().manual_seed(seed))


def _target_grad(problem, z):
    """∇(L + R_γ)(z) with γ = τ = 1/β."""
    gamma = 1.0 / problem.beta
    return problem.grad_data(z) + moreau_yosida_grad(z, problem.weights, gamma, problem.sara)


def test_first_order_coherence(setup, coarse3):
    """One coarse step from z moves along −∇(L + R_γ)(z): ∇F_H(z) matches the fine gradient."""
    problem, x_true = setup
    z = _rand_like(x_true, 5)
    g = _target_grad(problem, z)
    for model in coarse3:
        z_plus = coarse_correction(z, g, [model], p=1)
        assert torch.allclose(z_plus, z - g / model.beta, atol=1e-6)


def test_coarse_descent_decreases_f_h(setup, coarse3):
    problem, x_true = setup
    z = _rand_like(x_true, 6)
    g = _target_grad(problem, z)
    for model in coarse3:
        v = g - model.grad(z)
        values, x = [model.objective(z, v)], z
        for _ in range(5):
            x = coarse_descent(x, model, v, p=1)
            values.append(model.objective(x, v))
        assert all(b <= a + 1e-6 * abs(a) for a, b in zip(values[:-1], values[1:], strict=True))
        assert values[-1] < values[0]


def test_coarse_norms_ordered(coarse3, setup):
    problem, _ = setup
    betas = [problem.beta] + [m.beta for m in coarse3]
    assert all(b <= a * (1 + 1e-4) for a, b in zip(betas[:-1], betas[1:], strict=True))


def test_no_ml_step_equals_fista(setup, coarse3):
    problem, _ = setup
    kw = dict(n_iter=15, record_every=15)
    x_f = fista(problem, **kw).x
    res = iml_fista(problem, coarse3, ml_iters=0, **kw)
    assert res.history.ml_iters == []
    assert torch.equal(res.x, x_f)


def test_iml_fista_three_levels(setup, coarse3):
    problem, x_true = setup
    res = iml_fista(problem, coarse3, ml_iters=10, n_iter=60, record_every=1, x_true=x_true)
    h = res.history
    # every scheduled ML step is either accepted or rejected by the safeguard
    assert sorted(h.ml_iters + h.ml_rejected) == list(range(1, 11))
    assert 1 in h.ml_iters
    assert (res.x >= 0).all()
    ref = fista(problem, n_iter=60, record_every=1).history.objective
    # faster in iterations early on, and the same limit
    assert h.objective[5] < ref[5]
    assert h.objective[10] < ref[10]
    assert abs(h.objective[-1] - ref[-1]) <= 1e-3 * ref[-1]


def test_smoothed_objective_bounds(setup):
    """0 ≤ ‖WΨ*x‖₁ − R_γ(x), so (L + R_γ)(x) ≤ F(x)."""
    problem, x_true = setup
    gamma = 1.0 / problem.beta
    assert problem.smoothed_objective(x_true, gamma) <= problem.objective(x_true) + 1e-6
