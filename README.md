# multilevel-usara

![multilevel-usara](assets/banner.png)

Unofficial PyTorch implementation of the multilevel acceleration of uSARA for
radio-interferometric (RI) imaging, from

> Guillaume Lauga, Audrey Repetti, Elisa Riccietti, Nelly Pustelnik, Paulo Gonçalves,
> Yves Wiaux. *A multilevel framework for accelerating uSARA in radio-interferometric
> imaging.* EUSIPCO 2024. arXiv:2403.13385.

This project is not affiliated with the authors. The paper leaves several settings open;
the ones chosen here are listed [below](#settings-not-given-in-the-paper), and results
from this code may differ from the paper's for that reason.

## Summary

- uSARA (reweighted analysis ℓ1 in the SARA dictionary, with positivity) is solved by
  forward-backward (FB), FISTA and IML-FISTA. The coarse levels of IML-FISTA live in the
  **visibility domain**: level *h* keeps the shortest half of the baselines of level *h − 1*,
  so all levels share the image space and need no prolongation or restriction.

  ![u-v coverage at each level](assets/uv_levels.png)
- Everything runs on CPU, Apple GPUs (MPS) and NVIDIA GPUs (CUDA), on top of
  [DeepInverse](https://github.com/deepinv/deepinv) (`RadioInterferometry`, based on
  `torchkbnufft`) and [ptwt](https://github.com/v0lta/PyTorch-Wavelet-Toolbox).
- **Main finding.** Whether IML-FISTA is faster than FISTA *in time* depends on how much a
  fine iteration costs compared with a coarse step. The coarse steps need no prox. With the
  default prox here (warm-started, usually one dual sub-iteration) on a GPU, a FISTA
  iteration costs about one Φ*Φ, and FISTA reaches a given accuracy about 10–25% sooner
  than IML-FISTA, at all problem sizes tried up to the paper's m = 10,080,000. When the
  prox costs more (a fixed 10 or 30 dual sub-iterations), IML-FISTA reaches the same accuracy up to **2× faster**
  (see [Prox cost](#prox-cost)). Per iteration, IML-FISTA is always ahead early on.
  The paper reports IML-FISTA at about 17.8 dB against FISTA at 13.3 dB after about 1,500 s
  on CPU. This was not reproduced with the default prox. The paper does not give its prox
  settings, so this does not show which setting it used.

## Method

Problem, for weights *W* (notation of the paper):

    minimize_x  F(x) = ½‖Φx − y‖² + ‖W Ψ* x‖₁ + ι₊(x),     Φ = GFZ (NUFFT)

- Ψ: SARA dictionary (Daubechies db1–db8 and Dirac, 4 levels), scaled by 1/3 so that
  ΨΨ* = I.
- prox of ‖WΨ*·‖₁ + ι₊: dual forward-backward, warm-started from the previous dual variable.
- IML-FISTA: before the first *K* FISTA iterations, an ML step on the extrapolated point z:
  - v_H = ∇(L + R_γ)(z) − ∇L_H(z), with L_H(x) = ½‖SΦx − Sy‖², and R_γ the Moreau–Yosida
    smoothing of the weighted ℓ1 term;
  - then *p* gradient steps on F_H(x) = L_H(x) + ⟨v_H, x⟩ with step 1/β_H, β_H = ‖SΦ‖²,
    giving z⁺;
  - finally z ← z + α_H (z⁺ − z).

  With 3 levels this is a V-cycle: level 2 corrects z before level 1.
- uSARA: the problem is solved again with weights
  W_{i+1} = λρ (ρ + |Ψ* x̃_i|)⁻¹, starting from the previous solution. The inertia restarts
  for each problem, and the ML steps come at the first *K* iterations of every problem.

Code: `operators.py` (Φ, coarse levels, ‖Φ‖²), `sara.py` (Ψ, prox, smoothing),
`solvers.py` (FB, FISTA, IML-FISTA, uSARA), `data.py` (test image, u-v coverages),
`bench.py` (timing, benchmark command).

## Results

Test image: 3C353 (512 × 512, from DeepInverse). Noise: white Gaussian, input SNR 19 dB.
SNR = 20 log₁₀(‖x‖ / ‖x̂ − x‖). Times count the algorithm only (device synchronized;
recording the objective and SNR is excluded). "Time to 1e-3" is the first time with
F − F* ≤ 10⁻³ F*, where F* is the best objective of all runs being compared.

Data sets:

- **Demo:** the VLA u-v coverage from DeepInverse, m = 208,171. Run on an Apple-silicon GPU
  (MPS).
- **MeerKAT:** simulated, 64 antennas, declination −40°, 8 h, one frequency.
  *n* points per baseline give m = 2016 *n*; *n* = 5,000 gives m = 10,080,000, as in the
  paper. Run on a free Colab Tesla T4.

### One weighted problem, MeerKAT m = 10,080,000 (T4, 600 s per run)

Cost of one operation: Φ*Φ takes 1.54 s at the fine level, and 0.78 s and 0.40 s at the two
coarse levels. ΨΨ* takes 0.02 s. Peak GPU memory is 2.0 GB.

![Convergence per iteration and per second](assets/convergence_m10M.png)

| Run | Time to 1e-3 | SNR at 60 s | SNR at 600 s | Gap F − F* at iteration 10 |
|---|---|---|---|---|
| FISTA | **114 s** | **16.7 dB** | 25.5 dB | 0.86 F* |
| IML-FISTA, 3 levels, p = 1, K = 5 | 129 s | 14.7 dB | 25.5 dB | 0.34 F* |
| IML-FISTA, 3 levels, p = 5, K = 5 | 143 s | 14.9 dB | 25.4 dB | **0.044 F*** |

All operation costs grow linearly with m, so the ratio between the two methods stayed the
same at m = 1 M, 2 M and 10 M. On this coverage, the largest eigenvalue of Φ*Φ comes from the
short baselines: β_H ≈ β at every level. So the coarse levels allow no larger steps; they
only make each step cheaper.

### Prox cost

Demo data (MPS). The prox is run either with the default tolerance or with a fixed number of
dual sub-iterations.

![Time to 1e-3 for each prox cost](assets/prox_cost.png)

| Prox | FISTA | IML 2 levels, p = 1, K = 5 | IML 3 levels, p = 5, K = 5 | IML 3 levels, p = 5, K = 20 |
|---|---|---|---|---|
| tolerance 1e-4 (≈ 1 sub-iteration) | **7.3 s** | 7.7 s | 8.4 s | 10.8 s |
| 10 sub-iterations | 27.7 s | 24.5 s | 27.0 s | **16.6 s** |
| 30 sub-iterations | 62.0 s | 60.5 s | 58.0 s | **31.1 s** |

The table gives the time to 1e-3. A more expensive prox also makes more ML steps (larger
*K*) worthwhile.

### uSARA (reweighting)

| Data | Budget | FISTA, no reweighting | uSARA with FISTA | uSARA with IML-FISTA (3 levels, p = 5, K = 5) |
|---|---|---|---|---|
| Demo (MPS) | 60 s | 23.1 dB | **24.1 dB** | 23.9 dB |
| MeerKAT, m = 2,016,000 (T4) | 600 s | 24.5 dB¹ | **24.7 dB** | 24.3 dB |

¹ Best value over the λ grid, reached by 300 s.

Counted per reweighting, IML-FISTA starts ahead: SNR after the first problem is 19.5 dB,
against 18.9 dB for FISTA. Both reach 24.3 dB at the 23rd reweighting. With the default
prox, each reweighting takes longer with IML-FISTA (26 s against 18 s at m = 2 M), so it
is behind in time.

At m = 10 M, uSARA with the λ chosen at m = 2 M (23.4 dB at 900 s) stayed below FISTA
without reweighting (25.7 dB). λ was not searched again at that size.

## Settings not given in the paper

- **Smoothing.** R_γ smooths the weighted ℓ1 term in the coefficient domain:
  R_γ(x) = env_γ(‖W·‖₁)(Ψ*x), so ∇R_γ(x) = Ψ clip(Ψ*x/γ, −W, W). γ = τ = 1/β.
- **Wavelets.** 4 levels, boundary mode `zero` (the reconstruction is then the exact
  adjoint).
- **Prox.** Dual FB with step 1. Stops when ‖x_{k+1} − x_k‖ ≤ 10⁻⁴‖x_{k+1}‖ or after 50
  sub-iterations. The dual variable is warm-started across iterations and across reweightings.
- **FISTA.** Inertia t_k = (k + a − 1)/a with a = 4 (Chambolle–Dossal). Step τ = 1/β for FB
  and FISTA. β = ‖Φ‖² is computed by power iteration.
- **IML-FISTA.**
  - τ_H = 1/β_H, α_H = 1, ML steps at the first *K* iterations (K = 5 unless stated).
  - Safeguards: a correction is kept only if it decreases L + R_γ (fine level) or F_H
    (coarse levels). Without them, 3 levels with α_H = 1 diverged: the coarse levels have
    fewer visibilities than pixels, so F_H is unbounded below.
- **uSARA.**
  - Weights: λρ(ρ + |Ψ*x|)⁻¹. The extra factor ρ makes W_0 = λ.
  - ρ = η/√(2β), where η is the standard deviation of the real part of the noise.
  - 50 iterations per reweighting. A stopping rule on the relative change (5·10⁻⁴) stopped
    every problem after the first one within 1–2 iterations, and the SNR dropped.
- **λ.** λ = c · max|Ψ*Φ*y|, with c chosen by SNR after a short FISTA or uSARA run. Short
  runs favour a larger λ, because a larger λ converges faster. The values used are:
  - demo: c = 3·10⁻⁵ (one problem) and 10⁻⁴ (uSARA);
  - MeerKAT: c = 3·10⁻⁶ (one problem) and 3·10⁻⁵ (uSARA).
- **Coarse levels.** Built by sorting the u-v points by radius and keeping the shortest
  half at each level. There are 3 levels in all.
- **MeerKAT u-v coverage.**
  - Earth-rotation synthesis from the antenna positions in
    [ratt-ru/simms](https://github.com/ratt-ru/simms). The file is downloaded at run time
    and is not included here.
  - Hour angle −4 h to +4 h, 1.4 GHz, no elevation limit, w ignored.
  - u-v scaled so that the longest baseline is at π/1.5 (super-resolution factor 1.5).
- **Noise.** Input SNR = 10 log₁₀(‖Φx‖² / E‖ε‖²), with complex white Gaussian noise.

## Install and reproduce

```
uv sync
uv run pytest -q
```

| Command | What it does |
|---|---|
| `uv run python examples/step3_fb_vs_fista.py --device mps` | FB vs FISTA (demo) |
| `uv run python examples/step4_iml_vs_fista.py --device mps` | FISTA vs IML-FISTA (demo) |
| `uv run python examples/prox_cost.py --device mps` | effect of the prox cost (demo) |
| `uv run python examples/step5_usara.py --device mps` | uSARA (demo) |
| `uv run python -m multilevel_usara.bench --device cuda --nt 5000 ...` | MeerKAT benchmark |

[examples/colab_large_m.ipynb](examples/colab_large_m.ipynb) runs the MeerKAT benchmark on a
free Colab GPU, with the exact arguments used above.
`uv run python scripts/make_figures.py` redraws the images in `assets/` from those results. The demo data are downloaded on first
use into `data/`, and results are written to `results/`.

## Related work

- [basp-group/Small-scale-RI-imaging](https://github.com/basp-group/Small-scale-RI-imaging):
  the BASP group's Python implementation of uSARA, AIRI and cAIRI (single level).
- [laugaguillaume/IMLFISTA](https://github.com/laugaguillaume/IMLFISTA): the first author's
  IML FISTA for general image restoration (multilevel in the image domain).

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{lauga2024multilevel,
  title     = {A multilevel framework for accelerating {uSARA} in radio-interferometric imaging},
  author    = {Lauga, Guillaume and Repetti, Audrey and Riccietti, Elisa and Pustelnik, Nelly
               and Gon{\c{c}}alves, Paulo and Wiaux, Yves},
  booktitle = {32nd European Signal Processing Conference (EUSIPCO)},
  year      = {2024},
  doi       = {10.23919/EUSIPCO63174.2024.10715263}
}
```

## License

MIT
