import math

import numpy as np
import torch

from multilevel_usara.bench import compare_solvers, operator_costs, summary_table
from multilevel_usara.data import SPEED_OF_LIGHT, earth_rotation_uv, scale_uv
from multilevel_usara.operators import build_levels
from multilevel_usara.sara import SARA

# 4 made-up antennas near the MeerKAT site (ITRF, metres); no download in the tests
XYZ = np.array(
    [
        [5109224.0, 2006790.0, -3239100.0],
        [5109300.0, 2006700.0, -3239000.0],
        [5108900.0, 2007100.0, -3239500.0],
        [5110000.0, 2006000.0, -3238500.0],
    ]
)


def test_uv_shape_and_baseline_lengths():
    n_time = 7
    uv = earth_rotation_uv(XYZ, n_time, dec_deg=-40.0, freq_hz=1.4e9)
    n_bl = 4 * 3 // 2
    assert uv.shape == (2, n_bl * n_time)
    # |(u, v)| ≤ |b| / λ: the projection cannot be longer than the baseline
    lam = SPEED_OF_LIGHT / 1.4e9
    i, j = np.triu_indices(4, k=1)
    b_len = np.linalg.norm(XYZ[j] - XYZ[i], axis=1) / lam
    r = np.sqrt((uv**2).sum(axis=0)).reshape(n_bl, n_time)
    assert np.all(r <= b_len[:, None] * (1 + 1e-9))


def test_uv_pole_source_gives_circles():
    """At δ = 90° the tracks are circles: |(u, v)| is constant over the hour angle."""
    uv = earth_rotation_uv(XYZ, 9, dec_deg=90.0)
    r = np.sqrt((uv**2).sum(axis=0)).reshape(6, 9)
    assert np.allclose(r, r[:, :1], rtol=1e-9)


def test_uv_meridian_transit():
    """At H = 0: u = Y (east component), v = −sin δ X + cos δ Z (meridian frame, lon = 0)."""
    dec = -40.0
    uv = earth_rotation_uv(
        XYZ, 3, dec_deg=dec, hour_angle_hours=(-1, 1), freq_hz=SPEED_OF_LIGHT, lon_deg=0.0
    )
    b = XYZ[1] - XYZ[0]  # first baseline, λ = 1 m
    d = math.radians(dec)
    assert np.isclose(uv[0, 1], b[1])
    assert np.isclose(uv[1, 1], -math.sin(d) * b[0] + math.cos(d) * b[2])


def test_scale_uv():
    uv = earth_rotation_uv(XYZ, 5)
    out = scale_uv(uv, superresolution=1.5)
    assert out.dtype == torch.float32 and out.shape == uv.shape
    assert abs(torch.linalg.vector_norm(out, dim=0).max().item() - math.pi / 1.5) < 1e-5


def test_bench_helpers(synthetic, coarse3):
    problem, x_true = synthetic["problem"], synthetic["x_true"]
    levels = build_levels((32, 32), synthetic["uv"], problem.y, n_levels=3)
    costs = operator_costs(levels, SARA((32, 32), bases=("db1", "dirac"), level=2), x_true)
    assert [c[1] for c in costs] == [600, 300, 150, 0]
    assert all(c[2] > 0 for c in costs)
    runs = compare_solvers(
        problem,
        coarse3,
        x_true,
        K_values=(2,),
        p_values=(1, 2),
        n_levels_values=(2, 3),
        time_budget=0.2,
    )
    names = {f"iml L={L} p={p} K=2 a=1" for L in (2, 3) for p in (1, 2)}
    assert set(runs) == {"fista"} | names
    table = summary_table(runs, snr_times=(0.1,))
    assert all(n in table for n in names)
