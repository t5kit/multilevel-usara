"""Step 3: FB vs FISTA on one weighted uSARA problem (3C353 image, VLA u-v coverage).

    uv run python examples/step3_fb_vs_fista.py --device mps --time-budget 60

Downloads the demo data into data/ on the first run and writes the traces to
results/step3_<device>.json (both folders are git-ignored).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from multilevel_usara.data import add_noise, load_demo
from multilevel_usara.operators import make_operator, operator_norm_sq
from multilevel_usara.sara import SARA
from multilevel_usara.solvers import Problem, fb, fista, snr_db


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--time-budget", type=float, default=60.0, help="seconds per solver")
    parser.add_argument("--input-snr", type=float, default=19.0)
    parser.add_argument(
        "--lam-factors",
        type=float,
        nargs="+",
        default=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
        help="λ = factor × max|Ψ*Φ*y|; the best one (by FISTA SNR) is used for the comparison",
    )
    parser.add_argument("--search-budget", type=float, default=20.0, help="seconds per λ")
    parser.add_argument("--prox-max-iter", type=int, default=50)
    parser.add_argument("--prox-tol", type=float, default=1e-4)
    parser.add_argument("--record-every", type=int, default=5)
    args = parser.parse_args()
    device = torch.device(args.device)

    x_true, uv = load_demo()
    img_size = tuple(x_true.shape[-2:])
    x_true = x_true.to(device)
    phi = make_operator(img_size, uv, device)
    y, sigma = add_noise(phi.A(x_true), args.input_snr, seed=0)
    beta = operator_norm_sq(phi, img_size)
    sara = SARA(img_size)
    scale = sara.adjoint(phi.A_adjoint(y)).abs().max().item()
    print(f"image {img_size}, m = {uv.shape[1]:,}, σ = {sigma:.3g}, β = ‖Φ‖² = {beta:.4g}")

    opts = dict(prox_max_iter=args.prox_max_iter, prox_tol=args.prox_tol, x_true=x_true)

    # λ: short FISTA runs, keep the factor with the best final SNR
    search = {}
    for f in args.lam_factors:
        res = fista(
            Problem(phi, y, f * scale, sara, beta),
            n_iter=10**9,
            time_budget=args.search_budget,
            record_every=10**9,
            **opts,
        )
        search[f] = snr_db(res.x, x_true)
        print(f"  λ factor {f:g}: SNR {search[f]:.2f} dB after {len(res.history.inner_iters)} it")
    best = max(search, key=search.get)
    problem = Problem(phi, y, best * scale, sara, beta)
    print(f"λ = {best:g} × {scale:.4g} = {best * scale:.4g}")

    out = {"device": str(device), "lam_factor": best, "lam": best * scale, "search": search}
    for name, solver in (("fb", fb), ("fista", fista)):
        res = solver(
            problem,
            n_iter=10**9,
            time_budget=args.time_budget,
            record_every=args.record_every,
            **opts,
        )
        h = res.history
        n_inner = sum(h.inner_iters) / len(h.inner_iters)
        print(
            f"{name:6s} {h.iters[-1]:5d} it in {h.time[-1]:6.1f} s  "
            f"F = {h.objective[-1]:.6g}  SNR = {h.snr[-1]:.2f} dB  "
            f"(mean inner it {n_inner:.1f})"
        )
        out[name] = h.as_dict()

    path = Path("results") / f"step3_{device.type}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
