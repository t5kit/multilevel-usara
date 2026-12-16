"""Step 5: uSARA (reweighting) with FISTA and with IML-FISTA on the 3C353 / VLA demo data.

    uv run python examples/step5_usara.py --device mps --time-budget 60

Compares FISTA without reweighting, uSARA with FISTA, and uSARA with IML-FISTA (ML steps
at the first K iterations of every reweighted problem) at the same time budget, and
writes the traces to results/step5_<device>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from multilevel_usara.bench import compare_usara, usara_table
from multilevel_usara.data import add_noise, load_demo
from multilevel_usara.operators import build_levels, make_operator, operator_norm_sq
from multilevel_usara.sara import SARA
from multilevel_usara.solvers import Problem, coarse_models, noise_level_rho


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--time-budget", type=float, default=60.0, help="seconds per run")
    parser.add_argument("--input-snr", type=float, default=19.0)
    parser.add_argument(
        "--lam-factor", type=float, default=3e-5, help="no reweighting: λ = factor × max|Ψ*Φ*y|"
    )
    parser.add_argument("--rw-lam-factor", type=float, default=1e-4, help="same, for uSARA")
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--p", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--K", type=int, nargs="+", default=[5])
    parser.add_argument("--inner-max-iter", type=int, default=50, help="iterations per weights")
    parser.add_argument("--record-every", type=int, default=1)
    args = parser.parse_args()
    device = torch.device(args.device)

    x_true, uv = load_demo()
    img_size = tuple(x_true.shape[-2:])
    x_true = x_true.to(device)
    phi = make_operator(img_size, uv, device)
    y, sigma = add_noise(phi.A(x_true), args.input_snr, seed=0)
    sara = SARA(img_size)
    scale = sara.adjoint(phi.A_adjoint(y)).abs().max().item()
    lam, rw_lam = args.lam_factor * scale, args.rw_lam_factor * scale
    beta = operator_norm_sq(phi, img_size)
    rho = noise_level_rho(sigma, beta)
    problem = Problem(phi, y, lam, sara, beta)
    levels = build_levels(img_size, uv, y, n_levels=max(args.levels), device=device)
    coarse = coarse_models(levels, img_size)
    print(
        f"m per level: {[lev.n_vis for lev in levels]}, λ = {lam:.4g} / {rw_lam:.4g}, ρ = {rho:.4g}"
    )

    runs = compare_usara(
        problem,
        rw_lam,
        rho,
        coarse,
        x_true,
        K_values=args.K,
        p_values=args.p,
        n_levels_values=args.levels,
        time_budget=args.time_budget,
        inner_max_iter=args.inner_max_iter,
        record_every=args.record_every,
    )
    print(usara_table(runs, snr_times=(5, 15, 30)))

    path = Path("results") / f"step5_{device.type}.json"
    path.parent.mkdir(exist_ok=True)
    out = {
        "device": str(device),
        "lam": lam,
        "rw_lam": rw_lam,
        "rho": rho,
        "runs": {k: h.as_dict() for k, h in runs.items()},
    }
    path.write_text(json.dumps(out))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
