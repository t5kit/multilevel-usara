import pytest
import torch

from multilevel_usara.data import add_noise
from multilevel_usara.operators import make_operator, operator_norm_sq
from multilevel_usara.sara import SARA, prox_weighted_l1_pos
from multilevel_usara.solvers import Problem, fb, fista, snr_db

IMG = (32, 32)


def _blobs(img_size, seed=0):
    """Positive image made of a few Gaussian blobs."""
    gen = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(
        torch.arange(img_size[0], dtype=torch.float32),
        torch.arange(img_size[1], dtype=torch.float32),
        indexing="ij",
    )
    x = torch.zeros(img_size)
    for _ in range(5):
        cy, cx = torch.rand(2, generator=gen) * torch.tensor(img_size)
        s = 1 + 3 * torch.rand(1, generator=gen)
        x += torch.rand(1, generator=gen) * torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / s**2)
    return x[None, None]


@pytest.fixture(scope="module")
def setup():
    gen = torch.Generator().manual_seed(0)
    uv = (torch.rand(2, 600, generator=gen) - 0.5) * 2 * torch.pi
    phi = make_operator(IMG, uv)
    x_true = _blobs(IMG)
    y, _ = add_noise(phi.A(x_true), input_snr_db=30.0, seed=1)
    # a 3-basis subset of SARA keeps the tests fast; the solvers do not depend on it
    sara = SARA(IMG, bases=("db1", "db4", "dirac"), level=2)
    lam = 1e-2 * sara.adjoint(phi.A_adjoint(y)).abs().max().item()
    beta = operator_norm_sq(phi, IMG, n_iter=500, tol=1e-7)
    return Problem(phi, y, lam, sara, beta), x_true


def test_add_noise_snr():
    y0 = torch.complex(torch.randn(1, 1, 20000), torch.randn(1, 1, 20000))
    y, sigma = add_noise(y0, 19.0, seed=0)
    noise = torch.sum((y - y0).abs() ** 2) / torch.sum(y0.abs() ** 2)
    assert -10 * torch.log10(noise).item() == pytest.approx(19.0, abs=0.1)
    assert sigma > 0


def test_fb_decreases_and_feasible(setup):
    problem, x_true = setup
    res = fb(problem, n_iter=40, prox_max_iter=200, prox_tol=1e-7, x_true=x_true)
    obj = torch.tensor(res.history.objective)
    assert torch.all(obj[1:] <= obj[:-1] * (1 + 1e-5))
    assert (res.x >= 0).all()
    assert res.history.snr[-1] > res.history.snr[1]
    assert len(res.history.inner_iters) == 40


def test_fista_beats_fb(setup):
    problem, _ = setup
    kw = dict(n_iter=40, prox_max_iter=50, prox_tol=1e-6, record_every=40)
    f_fb = fb(problem, **kw).history.objective[-1]
    f_fista = fista(problem, **kw).history.objective[-1]
    assert f_fista < f_fb


def test_fixed_point(setup):
    """After enough iterations, x ≈ prox_{τR}(x − τ∇L(x))."""
    problem, _ = setup
    res = fista(problem, n_iter=150, prox_max_iter=100, prox_tol=1e-7, record_every=150)
    x = res.x
    tau = 1.0 / problem.beta
    p = prox_weighted_l1_pos(
        x - tau * problem.grad_data(x),
        tau,
        problem.weights,
        problem.sara,
        max_iter=3000,
        tol=1e-9,
    ).x
    assert torch.linalg.vector_norm(p - x) / torch.linalg.vector_norm(x) < 1e-2


def test_time_budget_and_record_every(setup):
    problem, _ = setup
    res = fb(problem, n_iter=10_000, time_budget=0.3, record_every=5)
    h = res.history
    assert h.iters[0] == 0 and h.iters[-1] == len(h.inner_iters) < 10_000
    assert all(i % 5 == 0 for i in h.iters[1:-1])
    assert h.time == sorted(h.time)


def test_snr_db():
    x = torch.ones(4)
    assert snr_db(x + 0.1, x) == pytest.approx(20.0)
