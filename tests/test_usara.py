import math

import torch

from multilevel_usara.bench import compare_usara, usara_table
from multilevel_usara.solvers import fista, noise_level_rho, update_weights, usara


def test_noise_level_rho():
    assert math.isclose(noise_level_rho(2.0, 8.0), 2.0 / math.sqrt(2) / 4.0)


def test_update_weights(setup):
    problem, x_true = setup
    lam, rho = 0.3, 0.05
    sara = problem.sara
    w = update_weights(x_true, sara, lam, rho)
    c = sara.adjoint(x_true).abs()
    assert torch.allclose(w, lam * rho / (rho + c))
    assert torch.all(w <= lam + 1e-7) and torch.all(w > 0)
    # a zero image gives W = λ: the first problem is the unweighted one
    assert torch.allclose(
        update_weights(torch.zeros_like(x_true), sara, lam, rho), torch.full_like(w, lam)
    )


def test_no_reweight_is_fista(setup):
    problem, x_true = setup
    lam = problem.weights
    ref = fista(problem, n_iter=30, rel_tol=1e-9)
    res = usara(problem, lam, rho=0.1, n_reweights=0, inner_max_iter=30, inner_rel_tol=1e-9)
    assert torch.allclose(res.x, ref.x)
    assert res.history.objective == ref.history.objective
    assert res.history.reweight_iters == []


def test_reweighting_improves_snr(setup):
    problem, x_true = setup
    lam = problem.weights
    rho = 1e-2 * x_true.max().item()
    plain = fista(problem, n_iter=300, x_true=x_true)
    rw = usara(problem, lam, rho, n_reweights=4, inner_max_iter=60, x_true=x_true)
    h = rw.history
    assert len(h.reweight_iters) == 4
    assert h.iters == sorted(set(h.iters))  # concatenated, strictly increasing
    assert all(t1 >= t0 for t0, t1 in zip(h.time, h.time[1:], strict=False))
    assert len(h.inner_iters) == h.iters[-1]
    assert h.snr[-1] > plain.history.snr[-1] + 0.5


def test_usara_iml_runs(setup, coarse3):
    problem, x_true = setup
    lam = problem.weights
    rho = 1e-2 * x_true.max().item()
    res = usara(
        problem,
        lam,
        rho,
        n_reweights=2,
        coarse=coarse3,
        ml_iters=3,
        p=2,
        inner_max_iter=40,
        x_true=x_true,
    )
    h = res.history
    assert len(h.reweight_iters) == 2
    # ML steps at the first iterations of each reweighted problem
    starts = [0] + h.reweight_iters
    ml = sorted(h.ml_iters + h.ml_rejected)
    assert ml == [s + k for s in starts for k in (1, 2, 3)]
    assert torch.isfinite(res.x).all()


def test_usara_time_budget(setup):
    problem, x_true = setup
    res = usara(problem, problem.weights, 0.1, n_reweights=10**6, time_budget=0.5)
    assert res.history.time[-1] < 2.0


def test_compare_usara(setup, coarse3):
    problem, x_true = setup
    runs = compare_usara(
        problem,
        problem.weights,
        1e-2 * x_true.max().item(),
        coarse3,
        x_true,
        K_values=(2,),
        p_values=(1,),
        n_levels_values=(2,),
        time_budget=0.5,
        inner_max_iter=20,
    )
    assert set(runs) == {"fista no-rw", "usara fista", "usara iml L=2 p=1 K=2"}
    assert "usara fista" in usara_table(runs, snr_times=(0.1,))
