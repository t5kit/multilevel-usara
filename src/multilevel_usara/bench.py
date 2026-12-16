"""Timing helpers. Wall-clock time is measured after device synchronization."""

from __future__ import annotations

import time

import torch


def synchronize(device: torch.device | str) -> None:
    """Wait for queued work on ``device`` to finish (no-op on CPU)."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class Stopwatch:
    """Accumulating stopwatch that synchronizes the device at start and stop.

    Used to time the algorithms only: the clock is stopped while objective values and
    SNR are recorded.
    """

    def __init__(self, device: torch.device | str):
        self.device = device
        self.elapsed = 0.0
        self._t0: float | None = None

    def start(self) -> None:
        synchronize(self.device)
        self._t0 = time.perf_counter()

    def stop(self) -> float:
        if self._t0 is None:
            raise RuntimeError("Stopwatch.stop() called before start()")
        synchronize(self.device)
        self.elapsed += time.perf_counter() - self._t0
        self._t0 = None
        return self.elapsed


def time_call(fn, device: torch.device | str, repeat: int = 3) -> float:
    """Mean wall-clock time of ``fn()`` in seconds, after one warm-up call."""
    fn()
    synchronize(device)
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    synchronize(device)
    return (time.perf_counter() - t0) / repeat


def operator_costs(levels, sara, x: torch.Tensor) -> list[tuple[str, int, float]]:
    """Time of Φ_H*Φ_H x at each level and of Ψ Ψ* x: (name, m, seconds)."""
    device = x.device
    rows = []
    for h, lev in enumerate(levels):
        t = time_call(lambda lev=lev: lev.physics.A_adjoint(lev.physics.A(x)), device)
        rows.append((f"Φ*Φ level {h}", lev.n_vis, t))
    rows.append(("Ψ Ψ*", 0, time_call(lambda: sara.forward(sara.adjoint(x)), device)))
    return rows


def compare_solvers(
    problem,
    coarse,
    x_true: torch.Tensor,
    K_values=(5, 10, 20),
    alphas=(1.0,),
    p_values=(5,),
    n_levels_values=None,
    time_budget: float = 60.0,
    record_every: int = 1,
) -> dict:
    """FISTA and IML-FISTA at equal time, over the grid
    levels (``n_levels_values``, default: all of ``coarse``) × p × K × α.

    ``coarse`` lists the coarse models from fine to coarse; L levels use ``coarse[:L-1]``.
    Returns {run name: History}.
    """
    from .solvers import fista, iml_fista

    if n_levels_values is None:
        n_levels_values = (len(coarse) + 1,)
    opts = dict(n_iter=10**9, time_budget=time_budget, record_every=record_every, x_true=x_true)
    runs = {"fista": fista(problem, **opts).history}
    for n_levels in n_levels_values:
        for p in p_values:
            for K in K_values:
                for alpha in alphas:
                    name = f"iml L={n_levels} p={p} K={K} a={alpha:g}"
                    runs[name] = iml_fista(
                        problem, coarse[: n_levels - 1], ml_iters=K, p=p, alpha=alpha, **opts
                    ).history
    return runs


def compare_usara(
    problem,
    lam: float,
    rho: float,
    coarse,
    x_true: torch.Tensor,
    K_values=(5,),
    p_values=(1, 5),
    n_levels_values=None,
    time_budget: float = 300.0,
    n_reweights: int = 10**9,
    inner_max_iter: int = 50,
    inner_rel_tol: float | None = None,
    record_every: int = 1,
) -> dict:
    """uSARA with FISTA and with IML-FISTA (grid levels × p × K, α = 1) at equal time,
    plus FISTA without reweighting ("fista no-rw", on ``problem`` with its own weights;
    the uSARA runs use ``lam``). Returns {run name: History}."""
    from .solvers import fista, usara

    if n_levels_values is None:
        n_levels_values = (len(coarse) + 1,)
    common = dict(time_budget=time_budget, record_every=record_every, x_true=x_true)
    opts = dict(
        lam=lam,
        rho=rho,
        n_reweights=n_reweights,
        inner_max_iter=inner_max_iter,
        inner_rel_tol=inner_rel_tol,
        **common,
    )
    runs = {"fista no-rw": fista(problem, n_iter=10**9, **common).history}
    runs["usara fista"] = usara(problem, **opts).history
    for n_levels in n_levels_values:
        for p in p_values:
            for K in K_values:
                name = f"usara iml L={n_levels} p={p} K={K}"
                runs[name] = usara(
                    problem, coarse=coarse[: n_levels - 1], ml_iters=K, p=p, **opts
                ).history
    return runs


def usara_table(runs: dict, snr_times=(10, 30, 100)) -> str:
    """Text table for reweighted runs: iterations, weight updates, SNR at given times."""

    def at(h, t):
        return next((i for i, s in enumerate(h.time) if s >= t), len(h.time) - 1)

    head = f"{'run':28s} {'it':>6s} {'rw':>4s} {'time':>7s}"
    head += "".join(f" {'SNR@' + str(t) + 's':>9s}" for t in snr_times) + f" {'SNR end':>8s}"
    lines = [head]
    for name, h in runs.items():
        row = f"{name:28s} {h.iters[-1]:6d} {len(h.reweight_iters):4d} {h.time[-1]:6.1f}s"
        row += "".join(f" {h.snr[at(h, t)]:8.2f} " for t in snr_times) + f" {h.snr[-1]:8.2f}"
        lines.append(row)
    return "\n".join(lines)


def summary_table(runs: dict, snr_times=(2, 5, 10), rel_tol: float = 1e-3) -> str:
    """Text table: iterations, accepted/rejected ML steps, time to reach
    F − F* ≤ rel_tol · F* (F* = best objective seen in any run) and SNR at given times."""

    def at(h, t):
        return next((i for i, s in enumerate(h.time) if s >= t), len(h.time) - 1)

    f_best = min(min(h.objective) for h in runs.values())
    head = f"{'run':24s} {'it':>6s} {'ML ok/rej':>9s} {'t to F*':>9s}"
    head += "".join(f" {'SNR@' + str(t) + 's':>9s}" for t in snr_times) + f" {'SNR end':>8s}"
    lines = [
        f"F* (best seen) = {f_best:.6g}, 't to F*' = first time with F - F* <= {rel_tol:g} F*",
        head,
    ]
    for name, h in runs.items():
        t_hit = next(
            (t for t, f in zip(h.time, h.objective, strict=True) if f - f_best <= rel_tol * f_best),
            float("nan"),
        )
        ml = f"{len(h.ml_iters)}/{len(h.ml_rejected)}"
        row = f"{name:24s} {h.iters[-1]:6d} {ml:>9s} {t_hit:8.1f}s"
        row += "".join(f" {h.snr[at(h, t)]:8.2f} " for t in snr_times) + f" {h.snr[-1]:8.2f}"
        lines.append(row)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """FISTA vs IML-FISTA on a simulated MeerKAT coverage (3C353 image).

    python -m multilevel_usara.bench --device cuda --nt 500 --time-budget 60
    python -m multilevel_usara.bench --device cuda --nt 1000 --reweight --time-budget 300

    A single value in --lam-factors (or --rw-lam-factors) skips the λ search.

    With --reweight, compares uSARA (reweighting) with FISTA and with IML-FISTA inside.
    """
    import argparse
    import json
    from pathlib import Path

    from .data import add_noise, load_demo, meerkat_uv
    from .operators import build_levels, make_operator, operator_norm_sq
    from .sara import SARA
    from .solvers import Problem, coarse_models, fista, noise_level_rho, snr_db, usara

    parser = argparse.ArgumentParser(description="FISTA vs IML-FISTA, simulated MeerKAT")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--nt", type=int, default=500, help="points per baseline (m = 2016 nt)")
    parser.add_argument("--dec", type=float, default=-40.0, help="declination in degrees")
    parser.add_argument("--superres", type=float, default=1.5)
    parser.add_argument("--input-snr", type=float, default=19.0)
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--p", type=int, nargs="+", default=[1, 2, 5])
    parser.add_argument("--K", type=int, nargs="+", default=[5])
    parser.add_argument("--alpha", type=float, nargs="+", default=[1.0])
    parser.add_argument("--time-budget", type=float, default=60.0, help="seconds per run")
    parser.add_argument("--lam-factors", type=float, nargs="+", default=[3e-6, 1e-5, 3e-5, 1e-4])
    parser.add_argument("--search-budget", type=float, default=15.0, help="seconds per λ")
    parser.add_argument("--reweight", action="store_true", help="compare uSARA runs")
    parser.add_argument(
        "--record-every", type=int, default=1, help="record objective and SNR every N iterations"
    )
    parser.add_argument("--inner-max-iter", type=int, default=50, help="iterations per weights")
    parser.add_argument("--rw-lam-factors", type=float, nargs="+", default=[3e-5, 1e-4, 3e-4, 1e-3])
    parser.add_argument("--rw-search-budget", type=float, default=60.0, help="seconds per λ")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args(argv)
    device = torch.device(args.device)

    x_true, _ = load_demo(args.data_dir)
    img_size = tuple(x_true.shape[-2:])
    x_true = x_true.to(device)
    uv = meerkat_uv(
        args.nt, dec_deg=args.dec, superresolution=args.superres, data_dir=args.data_dir
    )
    phi = make_operator(img_size, uv, device)
    y, sigma = add_noise(phi.A(x_true), args.input_snr, seed=0)
    sara = SARA(img_size)
    levels = build_levels(img_size, uv, y, n_levels=max(args.levels), device=device)
    beta = operator_norm_sq(phi, img_size)
    coarse = coarse_models(levels, img_size)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    print(f"device {gpu}, image {img_size}, m = {uv.shape[1]:,}, σ = {sigma:.3g}")
    print(f"β per level: {[round(b, 3) for b in [beta] + [c.beta for c in coarse]]}")
    costs = operator_costs(levels, sara, x_true)
    for name, m, t in costs:
        print(f"  {name:12s} m = {m:>11,d}  {t * 1e3:8.1f} ms")
    peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    if peak_gb is not None:
        print(f"  peak GPU memory so far: {peak_gb:.2f} GB")

    scale = sara.adjoint(phi.A_adjoint(y)).abs().max().item()
    # with a single factor there is nothing to choose: the search is skipped
    search = {args.lam_factors[0]: None} if len(args.lam_factors) == 1 else {}
    for f in args.lam_factors if len(args.lam_factors) > 1 else []:
        res = fista(
            Problem(phi, y, f * scale, sara, beta),
            n_iter=10**9,
            time_budget=args.search_budget,
            record_every=10**9,
        )
        search[f] = snr_db(res.x, x_true)
        print(f"  λ factor {f:g}: SNR {search[f]:.2f} dB ({len(res.history.inner_iters)} it)")
    best = max(search, key=lambda f: search[f] or 0.0)
    problem = Problem(phi, y, best * scale, sara, beta)
    if len(search) > 1 and best in (min(search), max(search)):
        print("  note: the best λ factor is at the edge of --lam-factors; widen the grid")
    print(f"λ = {best:g} × max|Ψ*Φ*y| = {best * scale:.4g}\n")

    rho = noise_level_rho(sigma, beta)
    rw_search, rw_best = {}, None
    if args.reweight:
        print(f"ρ = {rho:.4g}")
        if len(args.rw_lam_factors) == 1:
            rw_search[args.rw_lam_factors[0]] = None
        for f in args.rw_lam_factors if len(args.rw_lam_factors) > 1 else []:
            res = usara(
                problem,
                f * scale,
                rho,
                n_reweights=10**9,
                inner_max_iter=args.inner_max_iter,
                time_budget=args.rw_search_budget,
                record_every=10**9,
            )
            rw_search[f] = snr_db(res.x, x_true)
            print(f"  uSARA λ factor {f:g}: SNR {rw_search[f]:.2f} dB")
        rw_best = max(rw_search, key=lambda f: rw_search[f] or 0.0)
        if len(rw_search) > 1 and rw_best in (min(rw_search), max(rw_search)):
            print("  note: the best λ factor is at the edge of --rw-lam-factors; widen the grid")
        print(f"uSARA λ = {rw_best:g} × max|Ψ*Φ*y| = {rw_best * scale:.4g}\n")
        runs = compare_usara(
            problem,
            rw_best * scale,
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
        print(usara_table(runs))
    else:
        runs = compare_solvers(
            problem,
            coarse,
            x_true,
            K_values=args.K,
            alphas=args.alpha,
            p_values=args.p,
            n_levels_values=args.levels,
            time_budget=args.time_budget,
            record_every=args.record_every,
        )
        print(summary_table(runs))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "usara" if args.reweight else "large_m"
    path = out_dir / f"{prefix}_nt{args.nt}_{device.type}.json"
    path.write_text(
        json.dumps(
            {
                "args": vars(args),
                "device_name": gpu,
                "m": uv.shape[1],
                "sigma": sigma,
                "betas": [beta] + [c.beta for c in coarse],
                "peak_gpu_gb": peak_gb,
                "costs": [{"name": n, "m": m, "seconds": t} for n, m, t in costs],
                "lam_search": search,
                "lam_factor": best,
                "lam": best * scale,
                "rho": rho,
                "rw_lam_search": rw_search,
                "rw_lam_factor": rw_best,
                "rw_lam": None if rw_best is None else rw_best * scale,
                "runs": {k: h.as_dict() for k, h in runs.items()},
            }
        )
    )
    print(f"saved {path}")


if __name__ == "__main__":
    main()
