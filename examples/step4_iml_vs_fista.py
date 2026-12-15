"""Step 4: FISTA vs IML-FISTA (3 levels, p = 5) on the 3C353 / VLA demo data.

    uv run python examples/step4_iml_vs_fista.py --device mps --time-budget 30

Runs FISTA and IML-FISTA for several settings (K = number of first iterations with an
ML step, α_H) at the same time budget, and writes the traces to results/step4_<device>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from multilevel_usara.bench import compare_solvers, summary_table
from multilevel_usara.data import add_noise, load_demo
from multilevel_usara.operators import build_levels, make_operator, operator_norm_sq
from multilevel_usara.sara import SARA
from multilevel_usara.solvers import Problem, coarse_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--time-budget", type=float, default=30.0, help="seconds per run")
    parser.add_argument("--input-snr", type=float, default=19.0)
    parser.add_argument("--lam-factor", type=float, default=3e-5, help="λ = factor × max|Ψ*Φ*y|")
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--p", type=int, default=5)
    parser.add_argument("--K", type=int, nargs="+", default=[5, 10, 20, 50])
    parser.add_argument("--alpha", type=float, nargs="+", default=[1.0, 0.5])
    parser.add_argument("--record-every", type=int, default=1)
    args = parser.parse_args()
    device = torch.device(args.device)

    x_true, uv = load_demo()
    img_size = tuple(x_true.shape[-2:])
    x_true = x_true.to(device)
    phi = make_operator(img_size, uv, device)
    y, _ = add_noise(phi.A(x_true), args.input_snr, seed=0)
    sara = SARA(img_size)
    lam = args.lam_factor * sara.adjoint(phi.A_adjoint(y)).abs().max().item()
    problem = Problem(phi, y, lam, sara, operator_norm_sq(phi, img_size))
    levels = build_levels(img_size, uv, y, n_levels=args.levels, device=device)
    coarse = coarse_models(levels, img_size)
    print(f"m per level: {[lev.n_vis for lev in levels]}")
    print(f"β per level: {[round(b, 2) for b in [problem.beta] + [c.beta for c in coarse]]}")

    runs = compare_solvers(
        problem,
        coarse,
        x_true,
        K_values=args.K,
        alphas=args.alpha,
        p_values=[args.p],
        time_budget=args.time_budget,
        record_every=args.record_every,
    )
    print(summary_table(runs))

    path = Path("results") / f"step4_{device.type}.json"
    path.parent.mkdir(exist_ok=True)
    out = {"device": str(device), "lam": lam, "runs": {k: h.as_dict() for k, h in runs.items()}}
    path.write_text(json.dumps(out))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
