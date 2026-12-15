"""Shared small synthetic problem for the solver tests (CPU, no network)."""

import pytest
import torch

from multilevel_usara.data import add_noise
from multilevel_usara.operators import build_levels, make_operator, operator_norm_sq
from multilevel_usara.sara import SARA
from multilevel_usara.solvers import Problem, coarse_models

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


@pytest.fixture(scope="session")
def synthetic():
    gen = torch.Generator().manual_seed(0)
    uv = (torch.rand(2, 600, generator=gen) - 0.5) * 2 * torch.pi
    phi = make_operator(IMG, uv)
    x_true = _blobs(IMG)
    y, _ = add_noise(phi.A(x_true), input_snr_db=30.0, seed=1)
    # a 3-basis subset of SARA keeps the tests fast; the solvers do not depend on it
    sara = SARA(IMG, bases=("db1", "db4", "dirac"), level=2)
    lam = 1e-2 * sara.adjoint(phi.A_adjoint(y)).abs().max().item()
    beta = operator_norm_sq(phi, IMG, n_iter=500, tol=1e-7)
    return {"problem": Problem(phi, y, lam, sara, beta), "x_true": x_true, "uv": uv}


@pytest.fixture(scope="session")
def setup(synthetic):
    return synthetic["problem"], synthetic["x_true"]


@pytest.fixture(scope="session")
def coarse3(synthetic):
    """Two coarse models (3 levels in all), each with half the visibilities."""
    problem = synthetic["problem"]
    levels = build_levels(IMG, synthetic["uv"], problem.y, n_levels=3)
    return coarse_models(levels, IMG)
