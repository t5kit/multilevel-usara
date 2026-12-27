# multilevel-usara

**Unofficial** implementation of "A multilevel framework for accelerating uSARA in
radio-interferometric imaging" (Guillaume Lauga, Audrey Repetti, Elisa Riccietti, Nelly
Pustelnik, Paulo Gonçalves, Yves Wiaux / arXiv:2403.13385, EUSIPCO 2024).
Not affiliated with the authors.

This file is part of the public GitHub repository. Do not add anything here (or in any
committed file) that should not be public:
- personal information: names, email addresses, local paths, machine details beyond what
  the README already states
- secrets: API keys, tokens, passwords
- private plans or correspondence (e.g. emails with the paper's authors)
- raw evaluation outputs and downloaded datasets (`results/`, `data/` are git-ignored)
- third-party content that cannot be redistributed

Put private notes in `notes/`, which is git-ignored. At the start of a session, read the
files in `notes/` if the directory exists.

## 1. Paper summary
- RI imaging: recover an image x ∈ R^n from visibilities y = Φx + ε, Φ = GFZ
  (zero-padding Z, 2D FFT F, sparse interpolation G to the non-uniform u-v points).
  m (visibilities) ≫ n; the cost is dominated by m
- uSARA: minimize ½‖Φx − y‖² + ‖W_i Ψ* x‖₁ + ι₊(x), with Ψ the SARA dictionary
  (Daubechies db1–db8 + Dirac), reweighted: W_{i+1} = diag(λ (ρ + |Ψ* x̃_{i+1}|)⁻¹)
- The prox of the weighted analysis ℓ1 + positivity has no closed form; computed with
  dual forward-backward sub-iterations
- Fine level: FISTA iterations. Before some FISTA iterations, an ML step:
  z⁺ = p gradient steps on the coarse objective F_H from z_k, then z_k ← z_k + α_H (z⁺ − z_k)
- **Coarse model in the data domain** (the paper's contribution): L_H(x) = ½‖SΦx − Sy‖²,
  where S keeps a subset of visibilities — the shortest baselines (low frequencies).
  Same image space at every level, so no prolongation/restriction operators
- Coarse objective (eq. 9): F_H(x) = L_H(x) + ⟨v_H, x⟩ with R_H = 0 and
  v_H = ∇(L + R_γ)(z_k) − ∇L_H(z_k), where R_γ is the Moreau–Yosida smoothing of the
  weighted ℓ1 term only (positivity is not smoothed)
- Convergence (from IML FISTA): F(x_k) − F* decreases at 1/k² if the coarse steps decrease F_H
  (τ_H < 1/β_H)
- Setup: 3 levels, each coarse level has half the visibilities of the level above; p = 5
- Experiments: 64 MeerKAT antennas, 5,000 visibilities per baseline (m = 10,080,000),
  512×512 simulated M31 image, white Gaussian noise for 19 dB input SNR; λ by grid search.
  Compare FB, FISTA and IML-FISTA by objective and SNR vs CPU time (1,500 s budget without
  reweighting, 10,000 s with reweighting). Reported: IML-FISTA ≈ 17.8 dB vs FISTA ≈ 13.3 dB
  at ~1,500 s
- Not specified in the paper (choose and document): which FISTA iterations get an ML step,
  τ_H, α_H, γ, ρ, λ, number of dual FB sub-iterations, initialization

## 2. Decisions
- PyTorch, on top of DeepInverse: `deepinv.physics.RadioInterferometry` (torchkbnufft) for
  Φ; `samples_loc` has shape (2, m), in radians
- SARA dictionary via ptwt; normalize so that Ψ Ψ* = I (tight frame: 9 orthonormal bases
  scaled by 1/3)
- Coarse operators: Φ_H = S Φ by building a `RadioInterferometry` on the selected u-v
  points (keep the points with the smallest |u-v| radius, which matches "shortest
  baselines" for a fixed frequency)
- Device-agnostic: CPU, MPS, CUDA. Measure wall-clock time with device synchronization
- Data: start with DeepInverse's demo image (3C353) and VLA u-v coverage; then a
  simulated MeerKAT coverage (public antenna positions) at smaller m before the full
  10M-visibility setup
- License: MIT. Do not copy code from GPL projects (e.g. the BASP group's Python
  implementation); read them only as references for behaviour

## 3. Working rules
- Ask before committing
- Everything must run for free: CPU/MPS locally; CUDA runs only on free GPU services
- Keep the paper's notation in code comments (Φ, S, F_H, v_H, W_i, Ψ) so the code can be
  checked against the paper

## 4. Design
```
src/multilevel_usara/
├── operators.py   # RI operator wrappers, visibility sub-sampling S, power iteration for ‖Φ‖²
├── sara.py        # SARA dictionary Ψ / Ψ* (ptwt), weighted ℓ1 prox via dual FB, smoothing
├── solvers.py     # FB, FISTA, IML-FISTA (ML step), reweighting loop
├── data.py        # test images, u-v coverages (VLA demo, simulated MeerKAT)
└── bench.py       # timing on CPU / MPS / CUDA, objective and SNR traces
```

## 5. Plan
| Step | Work | How to check |
|---|---|---|
| 1 | Operators, ‖Φ‖² by power iteration, S by u-v radius | Adjoint tests, ‖SΦ‖ ≤ ‖Φ‖ |
| 2 | SARA Ψ, weighted ℓ1 prox (dual FB), Moreau–Yosida gradient | Ψ Ψ* = I; prox optimality on small cases |
| 3 | FB and FISTA for one weighted problem | Objective decreases; FISTA beats FB |
| 4 | IML-FISTA (3 levels, p = 5) | Faster than FISTA in time on the demo data |
| 5 | Reweighting loop (full uSARA) | SNR curves like Fig. 2 right |
| 6 | Simulated MeerKAT setup; CPU / MPS / CUDA benchmarks | Compare with Fig. 2 and 3 |
| 7 | README with results, examples | ― |

## 6. Commands
```
uv sync
uv run pytest -q
uv run ruff check .
uv run python scripts/make_figures.py   # redraw assets/ (banner, social preview, README figures)
```
