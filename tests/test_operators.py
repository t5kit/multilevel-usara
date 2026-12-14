import pytest
import torch

from multilevel_usara.operators import (
    build_levels,
    make_operator,
    operator_norm_sq,
    radius_order,
)


def _uv(m: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return (torch.rand(2, m, generator=gen) - 0.5) * 2 * torch.pi  # (2, m), radians


def _levels(img_size=(16, 16), m=400, n_levels=3, seed=0):
    uv = _uv(m, seed)
    phi = make_operator(img_size, uv)
    gen = torch.Generator().manual_seed(seed + 1)
    x = torch.rand(1, 1, *img_size, generator=gen)
    y = phi.A(x)
    return uv, x, y, build_levels(img_size, uv, y, n_levels=n_levels)


def _adjoint_gap(physics, img_size, seed=0) -> float:
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(1, 1, *img_size, generator=gen)
    phix = physics.A(x)
    re, im = torch.randn(2, *phix.shape, generator=gen)
    y = torch.complex(re, im)
    lhs = torch.sum((phix.conj() * y).real)  # Re⟨Φx, y⟩
    rhs = torch.sum(x * physics.A_adjoint(y))  # ⟨x, Φ*y⟩
    return (abs(lhs - rhs) / abs(lhs)).item()


def test_adjoint_all_levels():
    img_size = (16, 16)
    _, _, _, levels = _levels(img_size)
    for lev in levels:
        assert _adjoint_gap(lev.physics, img_size) < 1e-4


def test_selection_sizes_nested_and_shortest():
    uv, _, y, levels = _levels(m=400)
    assert [lev.n_vis for lev in levels] == [400, 200, 100]
    radius = torch.linalg.vector_norm(uv, dim=0)
    for fine, coarse in zip(levels[:-1], levels[1:], strict=True):
        # nested: coarse points are a subset of the level above
        assert torch.isin(coarse.indices, fine.indices).all()
        # shortest baselines: every kept radius ≤ every dropped radius
        dropped = fine.indices[~torch.isin(fine.indices, coarse.indices)]
        assert radius[coarse.indices].max() <= radius[dropped].min()
        # Sy is the subset of y
        assert torch.equal(coarse.y, y[..., coarse.indices])


def test_radius_order_sorted():
    uv = _uv(300)
    r = torch.linalg.vector_norm(uv, dim=0)[radius_order(uv)]
    assert torch.all(r[1:] >= r[:-1])


def test_coarse_operator_is_row_subset():
    """SΦx built on the selected points equals (Φx) restricted to those points."""
    _, x, y, levels = _levels()
    for lev in levels[1:]:
        assert torch.allclose(lev.physics.A(x), y[..., lev.indices], rtol=1e-4, atol=1e-5)


def _dense_norm_sq(physics, img_size) -> float:
    """Largest eigenvalue of Φ*Φ from the explicit matrix (real map R^n → C^m)."""
    n = img_size[0] * img_size[1]
    basis = torch.eye(n).reshape(n, 1, *img_size)
    cols = torch.cat([physics.A(basis[i : i + 1]).flatten()[None] for i in range(n)])
    mat = cols.T.to(torch.complex128)  # (m, n)
    gram = (mat.conj().T @ mat).real
    return torch.linalg.eigvalsh(gram).max().item()


def test_power_iteration_matches_dense():
    img_size = (8, 8)
    phi = make_operator(img_size, _uv(150))
    est = operator_norm_sq(phi, img_size, n_iter=1000, tol=1e-8)
    ref = _dense_norm_sq(phi, img_size)
    assert est == pytest.approx(ref, rel=1e-3)


def test_coarse_norms_not_larger():
    img_size = (16, 16)
    _, _, _, levels = _levels(img_size)
    norms = [operator_norm_sq(lev.physics, img_size, n_iter=500, tol=1e-7) for lev in levels]
    for fine, coarse in zip(norms[:-1], norms[1:], strict=True):
        assert coarse <= fine * (1 + 1e-4)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_matches_cpu():
    img_size = (16, 16)
    uv = _uv(400)
    x = torch.rand(1, 1, *img_size, generator=torch.Generator().manual_seed(1))
    y_cpu = make_operator(img_size, uv).A(x)
    levels = build_levels(img_size, uv, y_cpu.to("mps"), device="mps")
    for lev in levels:
        out = lev.physics.A(x.to("mps")).cpu()
        assert torch.allclose(out, y_cpu[..., lev.indices.cpu()], rtol=1e-3, atol=1e-4)
