"""Step 4: FISTA vs IML-FISTA (3 levels, p = 5) on the 3C353 / VLA demo data.

    uv run python examples/step4_iml_vs_fista.py --device mps --time-budget 30

Runs FISTA and IML-FISTA for several settings (K = number of first iterations with an
ML step, α_H) at the same time budget, and writes the traces to results/step4_<device>.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch

from multilevel_usara.data import add_noise, load_demo
from multilevel_usara.operators import build_levels, make_operator, operator_norm_sq
from multilevel_usara.sara import SARA
from multilevel_usara.solvers import Problem, coarse_models, fista, iml_fista


def _at(h, t: float) -> int:
    """Index of the first record at or after time t (last record if none)."""
    return next((i for i, s in enumerate(h.time) if s >= t), len(h.time) - 1)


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

    opts = dict(n_iter=10**9, time_budget=args.time_budget, record_every=args.record_every)
    runs = {"fista": fista(problem, x_true=x_true, **opts).history}
    for K, alpha in itertools.product(args.K, args.alpha):
        runs[f"iml K={K} a={alpha:g}"] = iml_fista(
            problem, coarse, ml_iters=K, p=args.p, alpha=alpha, x_true=x_true, **opts
        ).history

    f_best = min(min(h.objective) for h in runs.values())
    print(f"\nF* (best seen) = {f_best:.6g}")
    header = f"{'run':18s} {'it':>5s} {'ML ok/rej':>9s}  t(F-F*<1e-3F*)"
    print(header + "   SNR@2s  SNR@5s SNR@10s  SNR end")
    for name, h in runs.items():
        t_hit = next(
            (t for t, f in zip(h.time, h.objective, strict=True) if f - f_best <= 1e-3 * f_best),
            float("nan"),
        )
        snrs = "  ".join(f"{h.snr[_at(h, t)]:6.2f}" for t in (2, 5, 10))
        ml = f"{len(h.ml_iters)}/{len(h.ml_rejected)}"
        print(
            f"{name:18s} {h.iters[-1]:5d} {ml:>9s}  {t_hit:8.1f} s       {snrs}  {h.snr[-1]:7.2f}"
        )

    path = Path("results") / f"step4_{device.type}.json"
    path.parent.mkdir(exist_ok=True)
    out = {"device": str(device), "lam": lam, "runs": {k: h.as_dict() for k, h in runs.items()}}
    path.write_text(json.dumps(out))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
