"""Make the images in ``assets/`` (banner, social preview and README figures).

    uv run python scripts/make_figures.py

The banner and the u-v figure need the MeerKAT antenna positions (downloaded into
``data/`` on first use, see ``data.py``). The result figures read the benchmark outputs in
``results/`` (git-ignored), written by:

- ``results/colab_run5/large_m_nt5000_cuda.json``: ``examples/colab_large_m.ipynb``
  (one weighted problem, m = 10,080,000, Tesla T4)
- ``results/heavy_prox_mps.json``: ``examples/prox_cost.py --device mps``
  (saved as ``results/prox_cost_mps.json`` by the current script)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from multilevel_usara.data import earth_rotation_uv, load_meerkat_antennas  # noqa: E402

ASSETS = Path("assets")
BG = "#0f141c"
TITLE = "#f2f4f7"
SUB = "#a3acb9"
# Fine level, level 1, level 2 (shortest baselines)
LEVEL_COLORS = ["#3b5b84", "#4f9cf0", "#ff8a3d"]

INK = "#1f2328"
MUTED = "#59636e"
GRID = "#e6e8eb"
SERIES = {"fista": "#59636e", "p1": "#2f7fe0", "p5": "#e8710a"}


def uv_levels(n_time: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """u-v points (both halves of the plane) and their level: 0 fine, 1, 2 coarsest."""
    uv = earth_rotation_uv(load_meerkat_antennas(), n_time)
    uv = np.concatenate([uv, -uv], axis=1)
    r = np.hypot(*uv)
    order = np.argsort(r, kind="stable")
    level = np.zeros(r.size, dtype=int)
    level[order[: r.size // 2]] = 1  # level 1 keeps the shortest half
    level[order[: r.size // 4]] = 2  # level 2 keeps the shortest half of level 1
    return uv / r.max(), level


def warp(uv: np.ndarray, gamma: float = 0.35) -> np.ndarray:
    """Radius r -> r**gamma, so that the short baselines (dense core) become visible."""
    r = np.hypot(*uv)
    return uv * np.where(r > 0, r ** (gamma - 1), 0.0)


def draw_uv(ax, uv, level, size: float, zoom: float = 1.0) -> None:
    for h in (0, 1, 2):
        sel = level == h
        ax.scatter(uv[0, sel], uv[1, sel], s=size, c=LEVEL_COLORS[h], lw=0, alpha=0.9,
                   rasterized=True)
    lim = 1.02 / zoom
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")


def banner(uv, level) -> None:
    fig = plt.figure(figsize=(16, 4), dpi=100, facecolor=BG)
    fig.text(0.045, 0.58, "multilevel-usara", color=TITLE, fontsize=44, weight="bold",
             va="center")
    fig.text(0.045, 0.40, "Unofficial PyTorch implementation of multilevel uSARA", color=SUB,
             fontsize=17, va="center")
    fig.text(0.045, 0.31, "for radio-interferometric imaging (arXiv:2403.13385)", color=SUB,
             fontsize=17, va="center")
    for i in range(3):
        ax = fig.add_axes([0.53 + i * 0.16, 0.04, 0.15, 0.92])
        ax.set_facecolor(BG)
        keep = level >= i
        sub = uv[:, keep]
        draw_uv(ax, sub, level[keep], size=0.25, zoom=1 / np.hypot(*sub).max())
    fig.savefig(ASSETS / "banner.png", facecolor=BG)
    plt.close(fig)


def social_preview(uv, level) -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
    fig.text(0.07, 0.72, "multilevel-usara", color=TITLE, fontsize=50, weight="bold",
             va="center")
    fig.text(0.07, 0.58, "Multilevel FISTA for uSARA,", color=SUB, fontsize=21, va="center")
    fig.text(0.07, 0.51, "coarse levels in the visibility domain", color=SUB, fontsize=21,
             va="center")
    y = 0.36
    for h, label in ((0, "all visibilities (fine level)"), (1, "shortest 1/2 (level 1)"),
                     (2, "shortest 1/4 (level 2)")):
        fig.text(0.07, y, "\u25cf", color=LEVEL_COLORS[h], fontsize=18, va="center")
        fig.text(0.10, y, label, color=SUB, fontsize=16, va="center")
        y -= 0.065
    fig.text(0.07, 0.08, "PyTorch \u00b7 CPU / Apple GPU / CUDA", color=SUB, fontsize=16,
             va="center")
    fig.text(0.93, 0.08, "Unofficial \u00b7 arXiv:2403.13385", color=SUB, fontsize=16,
             va="center", ha="right")
    ax = fig.add_axes([0.56, 0.16, 0.40, 0.80])
    ax.set_facecolor(BG)
    draw_uv(ax, warp(uv), level, size=0.35)
    fig.savefig(ASSETS / "social-preview.png", facecolor=BG)
    plt.close(fig)


def uv_figure(uv, level) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), dpi=110)
    titles = ["Fine level: all m points", "Level 1: shortest m/2", "Level 2: shortest m/4"]
    for i, ax in enumerate(axes):
        keep = level >= i
        sub = uv[:, keep]
        lim = 1.02 * np.hypot(*sub).max()
        colors = np.array(LEVEL_COLORS)[level[keep]]
        ax.scatter(sub[0], sub[1], s=0.15, c=colors, lw=0, rasterized=True)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        if i:
            ax.text(0.03, 0.03, f"zoom ×{1.02 / lim:.0f}", transform=ax.transAxes,
                    fontsize=9, color=MUTED)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
        ax.set_title(titles[i], fontsize=11, color=INK)
    fig.suptitle("Simulated MeerKAT u-v coverage (64 antennas, 8 h, dec −40°) and the coarse "
                 "levels", fontsize=11, color=MUTED, y=0.04)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ASSETS / "uv_levels.png", facecolor="white")
    plt.close(fig)


def style(ax) -> None:
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9ced4")
    ax.tick_params(colors=MUTED, labelsize=9)


def convergence_figure(path: Path) -> None:
    d = json.loads(path.read_text())
    runs = d["runs"]
    f_star = min(min(r["objective"]) for r in runs.values())
    names = {"fista": ("FISTA", SERIES["fista"]),
             "iml L=3 p=1 K=5 a=1": ("IML-FISTA, p = 1", SERIES["p1"]),
             "iml L=3 p=5 K=5 a=1": ("IML-FISTA, p = 5", SERIES["p5"])}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=110)
    for key, (label, color) in names.items():
        r = runs[key]
        gap = (np.array(r["objective"]) - f_star) / f_star
        gap = np.maximum(gap, 1e-6)
        it = np.array(r["iters"])
        a1.plot(it, gap, color=color, lw=2, label=label)
        a2.plot(r["time"], gap, color=color, lw=2, label=label)
    for ax in (a1, a2):
        ax.set_yscale("log")
        ax.axhline(1e-3, color="#8c959f", lw=1, ls="--")
        style(ax)
    a1.set_xlim(0, 60)
    a2.set_xlim(0, 300)
    a1.set_ylim(1e-4, 20)
    a2.set_ylim(1e-4, 20)
    a1.set_xlabel("Iteration", color=INK)
    a2.set_xlabel("Time (s, Tesla T4)", color=INK)
    a1.set_ylabel("(F − F*) / F*", color=INK)
    a1.set_title("Per iteration: IML-FISTA ahead early", fontsize=11, color=INK, loc="left")
    a2.set_title("Per second: FISTA reaches 1e-3 first", fontsize=11, color=INK, loc="left")
    a1.legend(frameon=False, fontsize=9)
    fig.suptitle(f"One weighted problem, MeerKAT, m = {d['m']:,}, 3 levels, K = 5",
                 fontsize=10, color=MUTED, y=0.03)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(ASSETS / "convergence_m10M.png", facecolor="white")
    plt.close(fig)


def time_to(r: dict, f_star: float, tol: float = 1e-3) -> float:
    for t, f in zip(r["time"], r["objective"], strict=True):
        if f - f_star <= tol * f_star:
            return t
    return float("nan")


def prox_figure(path: Path) -> None:
    d = json.loads(path.read_text())
    settings = [("default", "tolerance 1e-4\n(≈ 1 sub-iteration)"),
                ("prox10", "10 sub-iterations"), ("prox30", "30 sub-iterations")]
    runs = [("fista", "FISTA", SERIES["fista"]),
            ("iml L=2 p=1 K=5", "IML 2 levels, p = 1, K = 5", "#9cc3f5"),
            ("iml L=3 p=5 K=5", "IML 3 levels, p = 5, K = 5", SERIES["p1"]),
            ("iml L=3 p=5 K=20", "IML 3 levels, p = 5, K = 20", SERIES["p5"])]
    fig, ax = plt.subplots(figsize=(9, 4.0), dpi=110)
    width = 0.2
    x = np.arange(len(settings))
    for j, (key, label, color) in enumerate(runs):
        vals = []
        for s, _ in settings:
            f_star = min(min(r["objective"]) for r in d[s].values())
            vals.append(time_to(d[s][key], f_star))
        bars = ax.bar(x + (j - 1.5) * width, vals, width * 0.9, color=color, label=label)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center",
                    va="bottom", fontsize=8, color=MUTED)
        print(label, [round(v, 1) for v in vals], file=sys.stderr)
    ax.set_xticks(x, [s[1] for s in settings])
    ax.set_ylabel("Time to 1e-3 (s, lower is better)", color=INK)
    ax.set_title("Prox cost decides the winner (demo data, Apple GPU)", fontsize=11,
                 color=INK, loc="left")
    style(ax)
    ax.grid(False, axis="x")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(ASSETS / "prox_cost.png", facecolor="white")
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    uv, level = uv_levels()
    banner(uv, level)
    social_preview(uv, level)
    uv_figure(uv, level)
    conv = Path("results/colab_run5/large_m_nt5000_cuda.json")
    if conv.exists():
        convergence_figure(conv)
    prox = next((p for p in (Path("results/prox_cost_mps.json"),
                             Path("results/heavy_prox_mps.json")) if p.exists()), None)
    if prox is not None:
        prox_figure(prox)


if __name__ == "__main__":
    main()
