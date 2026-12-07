"""Reproduce Figure 1: diffusion-dependent reversal of spatial correlation.

Solve the dimensionless Neumann eigenproblem on (0, 1) using a conservative
cell-centred finite-difference discretisation. No digitised image data are used.
Run: python figure1.py --output-dir results
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Allow execution on headless systems (e.g. GitHub CI).
import matplotlib.pyplot as plt
import numpy as np
import scipy
from numpy.typing import NDArray
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq

Array = NDArray[np.float64]
AMPLITUDES = (0.1, 0.2, 0.4)
ROOT_XTOL = 1e-10
EIGEN_ATOL = 1e-12
D0 = 2.0 / np.pi**2


class SpectralProblem:
    """Cell-centred discretisation of -d*Delta_N + p_± on the unit interval.

    p_± = (1 + eps*f)(1 ± eps*g). Its smallest eigenvalues are Lambda_±/m.
    The desired growth-rate difference is (Lambda_- - Lambda_+)/m.
    """

    def __init__(self, n: int, profile: str = "harmonic") -> None:
        if n < 2:
            raise ValueError("At least two cells are required.")
        self.n = n
        self.y = (np.arange(n, dtype=float) + 0.5) / n
        c1 = np.cos(np.pi * self.y)
        c2 = np.cos(2.0 * np.pi * self.y)
        profiles = {
            "harmonic": (c1, c1),
            "mixed1": ((c1 + c2) / 2.0, c1),
            "mixed2": ((c1 + c2) / 2.0, c2),
        }
        if profile not in profiles:
            raise ValueError(f"Unknown profile: {profile}")
        self.f, self.g = profiles[profile]
        # -Delta_N: boundary diagonal is 1/h², interior diagonal is 2/h².
        self.diagonal = np.full(n, 2.0 * n**2)
        self.diagonal[[0, -1]] = float(n**2)
        self.off_diagonal = np.full(n - 1, -float(n**2))

    def thresholds(self, d: float, eps: float) -> tuple[float, float]:
        """Return the two smallest eigenvalues (Lambda_+/m, Lambda_-/m)."""
        if not np.isfinite(d) or d <= 0 or not 0 <= eps < 1:
            raise ValueError("Require finite d > 0 and 0 <= eps < 1.")
        antigen = 1.0 + eps * self.f
        base = d * self.diagonal
        off = d * self.off_diagonal
        values = []
        for sign in (1.0, -1.0):
            p = antigen * (1.0 + sign * eps * self.g)
            eig = eigh_tridiagonal(
                base + p, off, eigvals_only=True, select="i",
                select_range=(0, 0), lapack_driver="stebz", tol=EIGEN_ATOL,
            )[0]
            values.append(float(eig))
        return values[0], values[1]

    def delta(self, d: float, eps: float) -> float:
        """Return delta/m; the constant proliferation term cancels exactly."""
        plus, minus = self.thresholds(d, eps)
        return minus - plus

    def critical_diffusion(self, eps: float, reference: float) -> float:
        """Find a positive-to-negative crossing near a predicted/previous root.

        Local continuation does not establish global uniqueness. Fail explicitly
        if the expected sign-changing bracket is lost, rather than silently
        selecting a distant root.
        """
        if not 0 < eps < 1 or reference <= 0:
            raise ValueError("Require 0 < eps < 1 and reference > 0.")
        lo, hi = 0.8 * reference, 1.2 * reference
        # Scaling the objective avoids tiny values for weak heterogeneity.
        def objective(d: float) -> float:
            return self.delta(d, eps) / eps**2

        a, b = objective(lo), objective(hi)
        if not a > 0 > b:
            raise RuntimeError(
                f"Lost crossing at eps={eps:g}: bracket=({lo:g}, {hi:g}), "
                f"scaled residuals=({a:g}, {b:g}). Refine continuation."
            )
        root = brentq(objective, lo, hi, xtol=ROOT_XTOL, rtol=1e-12)
        if abs(self.delta(root, eps)) > 1e-8:
            raise RuntimeError(f"Large eigenvalue difference at d*={root:g}.")
        return float(root)


def trace_branch(problem: SpectralProblem, eps_values: Array, d0: float) -> Array:
    """Numerically follow a branch beginning at the small-amplitude limit."""
    if np.any(np.diff(eps_values) <= 0):
        raise ValueError("Amplitude samples must be strictly increasing.")
    roots = []
    previous = d0
    for eps in eps_values:
        previous = problem.critical_diffusion(float(eps), previous)
        roots.append(previous)
    return np.asarray(roots)


def write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def validate(n: int) -> list[tuple[int, float]]:
    """Check homogeneous solution, large-d limit, and mesh refinement."""
    problem = SpectralProblem(n)
    np.testing.assert_allclose(problem.thresholds(0.2, 0.0), (1, 1), atol=1e-8, rtol=0)
    # For harmonic profiles, delta/m tends to -eps² at large d.
    np.testing.assert_allclose(problem.delta(20.0, 0.2) / 0.2**2, -1.0, atol=0.02, rtol=0)
    meshes = (300, 600, 1200, 2400)
    convergence = [(k, SpectralProblem(k).critical_diffusion(0.2, D0)) for k in meshes]
    errors = np.abs(np.diff([r for _, r in convergence]))
    orders = np.log2(errors[:-1] / errors[1:])
    if not np.all((orders > 1.7) & (orders < 2.3)):
        raise RuntimeError(f"Unexpected mesh-convergence orders: {orders}")
    print("Mesh convergence (eps=0.2):")
    for k, root in convergence:
        print(f"  N={k:4d}: d*={root:.10f}")
    print("Observed orders:", ", ".join(f"{p:.3f}" for p in orders))
    return convergence


def make_figure(output: Path, n: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    harmonic = SpectralProblem(n)
    ds = np.geomspace(0.008, 1.5, 180)
    es = np.linspace(0.05, 0.6, 25)
    curves = np.array([[harmonic.delta(float(d), eps) / eps**2 for d in ds]
                       for eps in AMPLITUDES])
    harmonic_roots = [harmonic.critical_diffusion(eps, D0) for eps in AMPLITUDES]
    mixed1 = trace_branch(SpectralProblem(n, "mixed1"), es, D0)
    mixed2 = trace_branch(SpectralProblem(n, "mixed2"), es, D0 / 4.0)
    convergence = validate(n)

    write_csv(output / "panel_a.csv", ["d", "delta_over_m_eps2_eps_0.1", "delta_over_m_eps2_eps_0.2", "delta_over_m_eps2_eps_0.4"], zip(ds, *curves))
    write_csv(output / "panel_b.csv", ["epsilon", "d_star_mixed1", "d_star_mixed2"], zip(es, mixed1, mixed2))
    write_csv(output / "harmonic_roots.csv", ["epsilon", "d_star", "d_star_asymptotic"],
              [(e, r, D0 * (1.0 - 5.0 * e**2 / 8.0)) for e, r in zip(AMPLITUDES, harmonic_roots)])
    write_csv(output / "mesh_convergence.csv", ["N", "d_star_epsilon_0.2"], convergence)
    (output / "metadata.json").write_text(json.dumps({
        "N": n, "root_xtol": ROOT_XTOL, "root_rtol": 1e-12,
        "eigenvalue_atol_requested": EIGEN_ATOL,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "d_range": [float(ds[0]), float(ds[-1])], "d_samples": len(ds),
        "epsilon_range_panel_b": [float(es[0]), float(es[-1])], "epsilon_samples": len(es),
    }, indent=2) + "\n", encoding="utf-8")

    # 170 mm wide, suitable for a full-width journal figure. Fonts remain
    # embedded in PDF; SVG retains editable text. Styles distinguish all series
    # without relying on colour.
    with plt.rc_context({
        "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.labelsize": 11, "legend.fontsize": 8.5,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.linewidth": 0.85, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "savefig.facecolor": "white",
    }):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(170/25.4, 76/25.4), layout="constrained")
        for ax, label in ((ax_a, "(a)"), (ax_b, "(b)")):
            ax.spines[["top", "right"]].set_visible(False)
            ax.text(0.025, 0.97, label, transform=ax.transAxes, ha="left", va="top", fontsize=11, fontweight="bold")
        ax_a.axhline(0, color="0.60", lw=0.85, zorder=0)
        ax_a.axvline(D0, color="0.50", lw=1.0, ls=":", zorder=0)
        for eps, curve, ls, root in zip(AMPLITUDES, curves, ("-", "--", "-."), harmonic_roots):
            ax_a.plot(ds, curve, ls=ls, color="black", lw=1.55, label=fr"$\varepsilon={eps:g}$")
            ax_a.plot(root, 0, "o", ms=2.7, mfc="white", mec="black", mew=0.7, zorder=4)
        ax_a.set(xscale="log", xlim=(0.007, 1.8), ylim=(-1.5, 15), xlabel=r"$d$", ylabel=r"$\delta/(m\varepsilon^2)$")
        ax_a.set_yticks(np.arange(0, 15.1, 2.5))
        ax_a.text(D0 * 1.10, 8.2, r"$d_0^*=2/\pi^2$", color="0.30", fontsize=8.5, va="center")
        ax_a.legend(loc="upper right", frameon=False, handlelength=2.7, borderaxespad=0.65)

        ax_b.axhline(D0, color="0.50", lw=1.0, ls=":", zorder=0)
        ax_b.axhline(D0 / 4, color="0.50", lw=1.0, ls=":", zorder=0)
        ax_b.plot(es, mixed1, "-o", color="black", lw=1.55, ms=3.6, markevery=4, label=r"$g=\cos(\pi y)$")
        ax_b.plot(es, mixed2, "--s", color="black", lw=1.55, ms=3.6, markevery=4, label=r"$g=\cos(2\pi y)$")
        ax_b.set(xlim=(0.02, 0.63), ylim=(0, 0.23), xlabel=r"$\varepsilon$", ylabel=r"$d^*$")
        ax_b.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        ax_b.set_yticks(np.arange(0, 0.201, 0.05))
        ax_b.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax_b.legend(loc="center right", frameon=False, handlelength=2.7)
        for extension in ("pdf", "svg", "png"):
            fig.savefig(output / f"fig_spectral_reversal.{extension}", dpi=600)
        plt.close(fig)

    print("Harmonic critical diffusion values:")
    for eps, root in zip(AMPLITUDES, harmonic_roots):
        print(f"  eps={eps:g}: d*={root:.9f}")
    print(f"Figure and numerical data saved to {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1200, help="Number of cells (default: 1200).")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    make_figure(args.output_dir, args.n)


if __name__ == "__main__":
    main()
