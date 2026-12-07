"""Reproduce Figure 2: asymptotic tumour persistence and extinction.

Uses the same cell-centred Neumann eigenproblem as figure1.py.
Run: python figure2.py --n 1200 --output-dir results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
import numpy as np
import scipy
from scipy.linalg import eigh
from scipy.optimize import brentq

from figure1 import D0, EIGEN_ATOL, ROOT_XTOL, SpectralProblem, write_csv

EPSILON = 0.2
D_MIN, D_MAX = 0.008, 1.5
EXAMPLES = ((0.1, 0.97), (0.8, 1.0))


def galerkin_thresholds(d: float, eps: float, modes: int = 40) -> tuple[float, float]:
    """Independent cosine Galerkin check using midpoint quadrature.

    Basis: 1, sqrt(2)*cos(k*pi*y), k=1,...,modes-1. For the harmonic
    potentials (trigonometric polynomials), the quadrature with 8*modes
    points integrates the matrix elements to floating-point accuracy.
    """
    y = (np.arange(8 * modes) + 0.5) / (8 * modes)
    k = np.arange(modes)
    basis = np.cos(np.pi * y[:, None] * k[None, :])
    basis[:, 1:] *= np.sqrt(2.0)
    c = np.cos(np.pi * y)
    diffusion = np.diag(d * (np.pi * k)**2)
    values = []
    for sign in (1, -1):
        potential = (1 + eps * c) * (1 + sign * eps * c)
        matrix = diffusion + basis.T @ (potential[:, None] * basis) / y.size
        values.append(float(eigh(matrix, subset_by_index=[0, 0], eigvals_only=True)[0]))
    return values[0], values[1]


def validate(problem: SpectralProblem, ds: np.ndarray, thresholds: np.ndarray,
             root: float) -> tuple[list[tuple], list[tuple], dict]:
    """Check signs, limits, sampled monotonicity and mesh convergence."""
    q_plus, q_minus = thresholds.T
    delta = q_minus - q_plus
    # Both thresholds are non-decreasing with d by the variational principle.
    # The small tolerance accounts for numerical eigensolver round-off.
    if np.any(np.diff(thresholds, axis=0) < -1e-8):
        raise RuntimeError("Unexpected decrease of a principal threshold.")
    if not (delta[0] > 0 and delta[-1] < 0):
        raise RuntimeError("The plotted interval does not bracket the reversal.")
    if np.any(delta[ds < root] <= 0) or np.any(delta[ds > root] >= 0):
        raise RuntimeError("Additional sign changes detected on the sampled grid.")
    # The exact homogeneous solution is q_+=q_-=1.
    np.testing.assert_allclose(problem.thresholds(0.2, 0), (1, 1), atol=1e-8, rtol=0)
    # In the continuum: q_+(0+)=(1-eps)^2, q_-(0+)=1-eps^2;
    # q_±(infinity)=1±eps^2/2. Test the latter at a large finite d.
    np.testing.assert_allclose(problem.thresholds(20.0, EPSILON),
                               (1 + EPSILON**2 / 2, 1 - EPSILON**2 / 2),
                               atol=5e-4, rtol=0)
    examples = []
    for index, (d, rho) in enumerate(EXAMPLES):
        plus, minus = problem.thresholds(d, EPSILON)
        gp, gm = galerkin_thresholds(d, EPSILON)
        lp, lm = rho - plus, rho - minus
        expected = (lp > 0 and lm < 0) if index == 0 else (lp < 0 and lm > 0)
        if not expected:
            raise RuntimeError("The manuscript's example has unexpected signs.")
        examples.append((d, rho, plus, minus, lp, lm, gp, gm,
                         abs(plus-gp), abs(minus-gm)))
    convergence = [(n, SpectralProblem(n).critical_diffusion(EPSILON, D0))
                   for n in (300, 600, 1200, 2400)]
    errors = np.abs(np.diff([r for _, r in convergence]))
    orders = np.log2(errors[:-1] / errors[1:])
    if not np.all((orders > 1.7) & (orders < 2.3)):
        raise RuntimeError(f"Unexpected mesh convergence: {orders}")
    def independent_delta(d: float) -> float:
        plus, minus = galerkin_thresholds(d, EPSILON)
        return minus - plus
    root_g = brentq(independent_delta, 0.8*D0, 1.2*D0, xtol=ROOT_XTOL, rtol=1e-12)
    qp, qm = problem.thresholds(root, EPSILON)
    if abs(qp - qm) > 1e-8:
        raise RuntimeError("Large residual at the computed root.")
    report = {"d_star": root, "rho_star": (qp + qm)/2,
              "root_residual": abs(qp-qm), "galerkin_d_star": root_g,
              "absolute_root_difference": abs(root-root_g),
              "observed_mesh_orders": orders.tolist(),
              "sampled_sign_change_check": "passed"}
    if problem.n >= 1200:
        if abs(root-root_g) > 1e-6:
            raise RuntimeError("Finite-difference and Galerkin roots disagree.")
        if max(max(row[-2:]) for row in examples) > 1e-6:
            raise RuntimeError("Finite-difference and Galerkin thresholds disagree.")
    return examples, convergence, report


def make_figure(output: Path, n: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    problem = SpectralProblem(n, "harmonic")
    root = problem.critical_diffusion(EPSILON, D0)
    # Include the computed crossing explicitly so both filled regions meet
    # at the numerical root, rather than at an interpolated grid crossing.
    ds = np.sort(np.unique(np.r_[np.geomspace(D_MIN, D_MAX, 300), root]))
    thresholds = np.array([problem.thresholds(float(d), EPSILON) for d in ds])
    examples, convergence, report = validate(problem, ds, thresholds, root)
    plus, minus = thresholds.T
    write_csv(output / "figure2_thresholds.csv", ["d", "Lambda_plus_over_m", "Lambda_minus_over_m", "delta_over_m"],
              zip(ds, plus, minus, minus-plus))
    write_csv(output / "figure2_examples.csv", ["d", "rho", "q_plus_fd", "q_minus_fd", "lambda_plus_over_m", "lambda_minus_over_m", "q_plus_galerkin", "q_minus_galerkin", "abs_error_plus", "abs_error_minus"], examples)
    write_csv(output / "figure2_mesh_convergence.csv", ["N", "d_star"], convergence)
    (output / "figure2_metadata.json").write_text(json.dumps({
        "epsilon": EPSILON, "N": n, "profiles": "f=g=cos(pi*y)",
        "d_range": [D_MIN, D_MAX], "d_samples": len(ds),
        "root_xtol": ROOT_XTOL, "root_rtol": 1e-12,
        "eigenvalue_atol_requested": EIGEN_ATOL, "galerkin_modes": 40,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__, **report,
    }, indent=2) + "\n", encoding="utf-8")

    # Match the typography and line weights of Figure 1. This single-panel
    # figure is 130 mm wide; its original dimension is retained on export.
    with plt.rc_context({
        "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif",
        "font.size": 9, "axes.labelsize": 11, "legend.fontsize": 8.5,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.linewidth": 0.85,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2.0, "ytick.minor.size": 2.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "hatch.linewidth": 0.55, "savefig.facecolor": "white",
    }):
        fig, ax = plt.subplots(figsize=(130/25.4, 82/25.4), layout="constrained")
        ax.spines[["top", "right"]].set_visible(False)
        # q_+ < rho <= q_-: plus persists, minus becomes extinct.
        # q_- < rho <= q_+: minus persists, plus becomes extinct.
        # The inclusion of the upper boundary is described in the README;
        # a filled region alone cannot distinguish open/closed boundaries.
        # Set the two plotted values at the root to their mean, removing
        # only the tiny numerical residual there; the CSV retains raw values.
        p_plot, m_plot = plus.copy(), minus.copy()
        i = int(np.flatnonzero(ds == root)[0])
        p_plot[i] = m_plot[i] = (plus[i] + minus[i])/2
        ax.fill_between(ds, p_plot, m_plot, where=p_plot <= m_plot,
                        facecolor="0.84", edgecolor="none", zorder=1)
        ax.fill_between(ds, m_plot, p_plot, where=m_plot <= p_plot,
                        facecolor="0.97", edgecolor="0.47", hatch="////", linewidth=0, zorder=1)
        ax.axvline(root, color="0.50", lw=1.0, ls=":", zorder=2)
        ax.plot(ds, p_plot, color="black", lw=1.55, zorder=3)
        ax.plot(ds, m_plot, color="black", lw=1.55, ls="--", zorder=3)
        ax.plot(root, report["rho_star"], "o", ms=3.5, mfc="white", mec="black", mew=0.8, zorder=4)
        ax.set(xscale="log", xlim=(0.007, 1.8), ylim=(0.70, 1.035),
               xlabel=r"$d$", ylabel=r"$\rho=r/m$")
        ax.set_yticks(np.arange(0.70, 1.001, 0.05))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.yaxis.set_minor_locator(MultipleLocator(0.025))
        ax.text(root, 1.023, r"$d^*$", color="0.30", ha="center", va="top", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
        handles = [
            Line2D([0], [0], color="black", lw=1.55, label=r"$\Lambda_+/m$"),
            Line2D([0], [0], color="black", lw=1.55, ls="--", label=r"$\Lambda_-/m$"),
            Patch(facecolor="0.84", edgecolor="none", label=r"$C_+$: persistence; $C_-$: extinction"),
            Patch(facecolor="0.97", edgecolor="0.47", hatch="////", linewidth=0.4,
                  label=r"$C_-$: persistence; $C_+$: extinction"),
        ]
        ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", edgecolor="none",
                  framealpha=1.0, handlelength=2.7, borderaxespad=0.7, labelspacing=0.45)
        for extension in ("pdf", "svg", "png"):
            fig.savefig(output / f"fig_outcome_thresholds.{extension}", dpi=600)
        plt.close(fig)
    print(json.dumps(report, indent=2))
    for d, rho, _, _, lp, lm, *_ in examples:
        print(f"d={d:g}, rho={rho:g}: lambda_+/m={lp:.9f}, lambda_-/m={lm:.9f}")
    print(f"Figure and numerical data saved to {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1200, help="Number of cells (default: 1200).")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    make_figure(args.output_dir, args.n)


if __name__ == "__main__":
    main()
