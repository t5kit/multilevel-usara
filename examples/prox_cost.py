"""FISTA vs IML-FISTA when the prox costs more, on the 3C353 / VLA demo data.

    uv run python examples/prox_cost.py --device mps

By default the prox (dual forward-backward) stops on a relative tolerance and, warm-started,
usually needs one sub-iteration, so a FISTA iteration costs about one Φ*Φ. Here the prox
also runs a fixed number of sub-iterations (``--prox-iters``, tolerance 0), which makes each
fine iteration more expensive while the coarse steps of IML-FISTA (R_H = 0, no prox) keep
their cost. For each setting the runs share a time budget; the table gives the time to reach
F − F* ≤ 1e-3 F*, with F* the best objective of that setting. Traces go to
results/prox_cost_<device>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from multilevel_usara.bench import summary_table
from multilevel_usara.data import add_noise, load_demo
from multilevel_usara.operators import build_levels, make_operator, operator_norm_sq
from multilevel_usara.sara import SARA
from multilevel_usara.solvers import Problem, coarse_models, fista, iml_fista


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input-snr", type=float, default=19.0)
    parser.add_argument("--lam-factor", type=float, default=3e-5, help="λ = factor × max|Ψ*Φ*y|")
    parser.add_argument(
        "--prox-iters",
        type=int,
        nargs="+",
        default=[0, 10, 30],
        help="fixed dual FB sub-iterations per prox (0: default tolerance 1e-4)",
    )
    parser.add_argument(
        "--time-budgets", type=float, nargs="+", default=[30, 60, 120], help="seconds per run"
    )
    args = parser.parse_args()
    if len(args.time_budgets) != len(args.prox_iters):
        parser.error("give one time budget per --prox-iters value")
    device = torch.device(args.device)

    x_true, uv = load_demo()
    img_size = tuple(x_true.shape[-2:])
    x_true = x_true.to(device)
    phi = make_operator(img_size, uv, device)
    y, _ = add_noise(phi.A(x_true), args.input_snr, seed=0)
    sara = SARA(img_size)
    lam = args.lam_factor * sara.adjoint(phi.A_adjoint(y)).abs().max().item()
    problem = Problem(phi, y, lam, sara, operator_norm_sq(phi, img_size))
    coarse = coarse_models(build_levels(img_size, uv, y, n_levels=3, device=device), img_size)

    out = {"device": str(device), "lam": lam, "settings": {}}
    for n_prox, budget in zip(args.prox_iters, args.time_budgets, strict=True):
        prox = {} if n_prox == 0 else {"prox_max_iter": n_prox, "prox_tol": 0.0}
        opts = dict(n_iter=10**9, time_budget=budget, x_true=x_true, **prox)
        runs = {
            "fista": fista(problem, **opts).history,
            "iml L=2 p=1 K=5": iml_fista(problem, coarse[:1], ml_iters=5, p=1, **opts).history,
            "iml L=3 p=5 K=5": iml_fista(problem, coarse, ml_iters=5, p=5, **opts).history,
            "iml L=3 p=5 K=20": iml_fista(problem, coarse, ml_iters=20, p=5, **opts).history,
        }
        key = "tolerance" if n_prox == 0 else f"{n_prox} sub-iterations"
        print(f"\nprox: {key}")
        print(summary_table(runs, snr_times=(budget / 4, budget / 2)))
        out["settings"][key] = {k: h.as_dict() for k, h in runs.items()}

    path = Path("results") / f"prox_cost_{device.type}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
