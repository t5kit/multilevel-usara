import torch


def test_radio_operator_adjoint():
    """deepinv's radio operator runs and A^H is the adjoint of A on CPU."""
    from deepinv.physics import RadioInterferometry

    torch.manual_seed(0)
    img_size = (32, 32)
    uv = (torch.rand(2, 500) - 0.5) * 2 * torch.pi  # (2, m), radians in [-pi, pi)
    physics = RadioInterferometry(img_size=img_size, samples_loc=uv)
    x = torch.rand(1, 1, *img_size)
    y = torch.randn_like(physics.A(x))
    lhs = torch.vdot(physics.A(x).flatten(), y.flatten()).real
    rhs = torch.vdot(x.flatten().to(y.dtype), physics.A_adjoint(y).flatten().to(y.dtype)).real
    assert torch.allclose(lhs, rhs, rtol=1e-3)
