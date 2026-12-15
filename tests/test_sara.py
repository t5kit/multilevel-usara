import pytest
import torch

from multilevel_usara.sara import (
    SARA,
    moreau_yosida_grad,
    moreau_yosida_value,
    moreau_yosida_value_and_grad,
    prox_weighted_l1_pos,
    weighted_l1,
)


def _rand(*shape, seed=0, dtype=torch.float64):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


@pytest.mark.parametrize("img_size", [(32, 32), (33, 30)])
def test_tight_frame_and_adjoint(img_size):
    sara = SARA(img_size, level=3)
    x = _rand(2, 1, *img_size)
    c = sara.adjoint(x)
    assert c.shape == (2, 1, sara.n_coeffs)
    # Ψ Ψ* = I and ‖Ψ* x‖ = ‖x‖
    assert torch.allclose(sara.forward(c), x, atol=1e-10)
    assert torch.allclose(torch.linalg.vector_norm(c), torch.linalg.vector_norm(x))
    # ⟨Ψ* x, d⟩ = ⟨x, Ψ d⟩ for d not in the range of Ψ*
    d = _rand(2, 1, sara.n_coeffs, seed=1)
    assert torch.allclose(torch.sum(c * d), torch.sum(x * sara.forward(d)))


def _primal(x, z, tau, w, sara):
    return 0.5 * torch.sum((x - z) ** 2) + tau * weighted_l1(sara.adjoint(x), w)


def _dual(u, z, sara):
    # D(u) = ½‖z‖² − ½‖P₊(z − Ψu)‖², for |u| ≤ τW
    return 0.5 * torch.sum(z**2) - 0.5 * torch.sum(torch.clamp(z - sara.forward(u), min=0) ** 2)


def test_prox_duality_gap():
    img_size = (16, 16)
    sara = SARA(img_size, level=2)
    z = _rand(1, 1, *img_size)
    w = torch.rand(1, 1, sara.n_coeffs, generator=torch.Generator().manual_seed(2), dtype=z.dtype)
    tau = 0.3
    early = prox_weighted_l1_pos(z, tau, w, sara, max_iter=500, tol=0.0)
    res = prox_weighted_l1_pos(z, tau, w, sara, max_iter=5000, tol=0.0)
    assert (res.x >= 0).all()
    assert (res.u.abs() <= tau * w + 1e-12).all()
    p, d = _primal(res.x, z, tau, w, sara), _dual(res.u, z, sara)
    assert p - d >= -1e-10
    # the gap shrinks with the iterations (dual FB converges at a sublinear rate)
    gap_early = _primal(early.x, z, tau, w, sara) - _dual(early.u, z, sara)
    assert p - d < 0.2 * gap_early
    assert (p - d) / p < 1e-5
    # warm start from the solution stops at once and stays there
    res2 = prox_weighted_l1_pos(z, tau, w, sara, u0=res.u, tol=1e-6)
    assert res2.n_iter <= 2
    assert torch.allclose(res2.x, res.x, atol=1e-6)


def test_prox_known_cases():
    img_size = (16, 16)
    z = _rand(1, 1, *img_size)
    sara = SARA(img_size, level=2)
    # W = 0: projection onto the positive orthant
    res = prox_weighted_l1_pos(z, 1.0, 0.0, sara)
    assert torch.allclose(res.x, z.clamp(min=0))
    # very large W: Ψ* x = 0, hence x = 0
    res = prox_weighted_l1_pos(z, 1.0, 1e6, sara, max_iter=50)
    assert torch.allclose(res.x, torch.zeros_like(z), atol=1e-8)
    # Dirac only (Ψ = I): x = max(z − τW, 0)
    dirac = SARA(img_size, bases=("dirac",))
    w = torch.rand(1, 1, dirac.n_coeffs, generator=torch.Generator().manual_seed(3), dtype=z.dtype)
    res = prox_weighted_l1_pos(z, 0.5, w, dirac, max_iter=100, tol=1e-12)
    assert torch.allclose(res.x, (z - 0.5 * w.reshape_as(z)).clamp(min=0), atol=1e-10)


@pytest.mark.parametrize("weights", [0.7, "tensor"])
def test_moreau_yosida_grad_matches_autograd(weights):
    img_size = (16, 16)
    sara = SARA(img_size, level=2)
    if weights == "tensor":
        weights = torch.rand(
            1, 1, sara.n_coeffs, generator=torch.Generator().manual_seed(4), dtype=torch.float64
        )
    x = _rand(1, 1, *img_size).requires_grad_(True)
    gamma = 0.05
    (g_ref,) = torch.autograd.grad(moreau_yosida_value(x, weights, gamma, sara), x)
    g = moreau_yosida_grad(x.detach(), weights, gamma, sara)
    assert torch.allclose(g, g_ref, atol=1e-10)


def test_moreau_yosida_tends_to_l1():
    img_size = (16, 16)
    sara = SARA(img_size, level=2)
    x = _rand(1, 1, *img_size)
    exact = weighted_l1(sara.adjoint(x), 0.7)
    for gamma in (1e-1, 1e-3):
        smooth = moreau_yosida_value(x, 0.7, gamma, sara)
        # 0 ≤ ‖WΨ*x‖₁ − R_γ(x) ≤ γ Σ w² / 2
        gap = exact - smooth
        assert 0 <= gap <= gamma * 0.49 / 2 * sara.n_coeffs + 1e-12


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_matches_cpu():
    img_size = (32, 32)
    sara = SARA(img_size, level=3)
    x = _rand(1, 1, *img_size, dtype=torch.float32)
    c_cpu = sara.adjoint(x)
    c_mps = sara.adjoint(x.to("mps"))
    assert torch.allclose(c_mps.cpu(), c_cpu, atol=1e-5)
    assert torch.allclose(sara.forward(c_mps).cpu(), x, atol=1e-5)


def test_moreau_yosida_value_and_grad():
    img_size = (16, 16)
    sara = SARA(img_size, level=2)
    x = _rand(1, 1, *img_size)
    val, grad = moreau_yosida_value_and_grad(x, 0.7, 0.05, sara)
    assert torch.allclose(val, moreau_yosida_value(x, 0.7, 0.05, sara))
    assert torch.allclose(grad, moreau_yosida_grad(x, 0.7, 0.05, sara))
