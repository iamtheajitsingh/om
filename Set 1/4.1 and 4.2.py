"""Nonlinear Programming (Kuhn-Tucker / KKT Conditions) - Example 3.

Solves:
    Minimize z = x1^2 + x2^2
    Subject to:
        x1 + x2 >= 4
        2*x1 + x2 >= 5
        x1, x2 >= 0

Rewrites constraints in standard form g_i(x) <= 0, enumerates active sets to
verify the analytical KKT conditions (stationarity, primal/dual feasibility,
complementary slackness), cross-verifies numerically with scipy.optimize.minimize
(SLSQP), and generates a contour + feasible region plot.
"""

from itertools import product
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize


def objective(x: np.ndarray) -> float:
    """Objective function z = x1^2 + x2^2."""
    return float(x[0] ** 2 + x[1] ** 2)


def is_primal_feasible(x1: float, x2: float, tol: float = 1e-9) -> bool:
    """Check primal constraints: x1 + x2 >= 4, 2*x1 + x2 >= 5, x1 >= 0, x2 >= 0."""
    return (
        x1 >= -tol
        and x2 >= -tol
        and (x1 + x2) >= 4.0 - tol
        and (2.0 * x1 + x2) >= 5.0 - tol
    )


def solve_kkt_active_set() -> dict:
    """Solve KKT system by enumerating all 2^2 active subsets of (g1, g2) for x1,x2 > 0.

    g1(x) = 4 - x1 - x2 <= 0   (grad g1 = [-1, -1])
    g2(x) = 5 - 2*x1 - x2 <= 0 (grad g2 = [-2, -1])
    Stationarity (for interior x1, x2 > 0):
        2*x1 - lambda1 - 2*lambda2 = 0
        2*x2 - lambda1 -   lambda2 = 0
    """
    candidates = []
    # Also allow boundary cases x1=0 or x2=0 via non-negativity multipliers if needed;
    # here we test (active_g1, active_g2) in {False, True}^2 directly.
    for act1, act2 in product([False, True], repeat=2):
        # Unknowns: [x1, x2, lam1, lam2]
        # Equations:
        # 2*x1 - lam1 - 2*lam2 = 0
        # 2*x2 - lam1 -   lam2 = 0
        # if act1: x1 + x2 = 4 else: lam1 = 0
        # if act2: 2*x1 + x2 = 5 else: lam2 = 0
        M = np.array(
            [
                [2.0, 0.0, -1.0, -2.0],
                [0.0, 2.0, -1.0, -1.0],
                [1.0, 1.0, 0.0, 0.0] if act1 else [0.0, 0.0, 1.0, 0.0],
                [2.0, 1.0, 0.0, 0.0] if act2 else [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        rhs = np.array(
            [0.0, 0.0, 4.0 if act1 else 0.0, 5.0 if act2 else 0.0],
            dtype=float,
        )
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        x1, x2, lam1, lam2 = np.linalg.solve(M, rhs)
        primal_ok = is_primal_feasible(x1, x2)
        dual_ok = lam1 >= -1e-9 and lam2 >= -1e-9
        kkt_ok = primal_ok and dual_ok
        candidates.append(
            {
                "active_set": tuple(name for name, flag in [("g1", act1), ("g2", act2)] if flag),
                "x1": float(x1),
                "x2": float(x2),
                "lambda1": float(lam1),
                "lambda2": float(lam2),
                "primal_feasible": primal_ok,
                "dual_feasible": dual_ok,
                "kkt_satisfied": kkt_ok,
                "z": float(x1 ** 2 + x2 ** 2),
            }
        )

    valid = [c for c in candidates if c["kkt_satisfied"]]
    if not valid:
        raise RuntimeError("No KKT point found in interior active sets.")
    best = min(valid, key=lambda c: c["z"])
    return {"candidates": candidates, "optimal": best}


def solve_with_scipy_slsqp() -> dict:
    """Cross-verify numerically using SciPy's SLSQP nonlinear optimizer."""
    constraints = (
        {"type": "ineq", "fun": lambda x: x[0] + x[1] - 4.0},
        {"type": "ineq", "fun": lambda x: 2.0 * x[0] + x[1] - 5.0},
    )
    bounds = [(0.0, None), (0.0, None)]
    res = minimize(
        objective,
        x0=np.array([5.0, 5.0]),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12},
    )
    if not res.success:
        raise RuntimeError(f"SciPy SLSQP failed: {res.message}")
    return {
        "x1": float(res.x[0]),
        "x2": float(res.x[1]),
        "z": float(res.fun),
    }


def solve_nlp_example3(save_plot: bool = True) -> dict:
    """Solve NLP Example 3 via KKT and SLSQP and optionally save a contour plot."""
    kkt_res = solve_kkt_active_set()
    scipy_res = solve_with_scipy_slsqp()

    plot_path = None
    if save_plot:
        plot_dir = Path(__file__).resolve().parent / "plots"
        plot_dir.mkdir(exist_ok=True)
        plot_path = plot_dir / "practical_nlp_kkt_example3.png"
        _plot_nlp(kkt_res["optimal"], plot_path)

    return {
        "kkt": kkt_res,
        "scipy_verification": scipy_res,
        "plot_path": str(plot_path) if plot_path else None,
    }


def _plot_nlp(opt: dict, out_path: Path) -> None:
    """Plot contour lines of z = x1^2 + x2^2, constraints, and KKT optimal point."""
    fig, ax = plt.subplots(figsize=(7, 6))
    x1 = np.linspace(0, 6, 300)
    x2_grid = np.linspace(0, 6, 300)
    X1, X2 = np.meshgrid(x1, x2_grid)
    Z = X1 ** 2 + X2 ** 2

    levels = [4, 8, 12, 18, 25, 36]
    cs = ax.contour(X1, X2, Z, levels=levels, cmap="viridis", alpha=0.75)
    ax.clabel(cs, inline=True, fontsize=8, fmt="z=%.0f")

    c1 = 4.0 - x1
    c2 = 5.0 - 2.0 * x1
    ax.plot(x1, c1, "r-", linewidth=2, label=r"$x_1 + x_2 = 4$")
    ax.plot(x1, c2, "b-", linewidth=2, label=r"$2x_1 + x_2 = 5$")

    lower_bound = np.maximum(0.0, np.maximum(c1, c2))
    ax.fill_between(x1, lower_bound, 6.0, where=(lower_bound <= 6.0), color="lightgreen", alpha=0.35, label="Feasible Region")

    ax.plot(
        opt["x1"],
        opt["x2"],
        "*",
        color="gold",
        markeredgecolor="black",
        markersize=15,
        zorder=6,
        label=f"KKT Optimum ({opt['x1']:.0f}, {opt['x2']:.0f}), z = {opt['z']:.0f}",
    )

    ax.set_xlim(0, 5.5)
    ax.set_ylim(0, 5.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title(r"NLP Example 3: $\min\ z = x_1^2 + x_2^2$ (KKT Conditions)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    res = solve_nlp_example3(save_plot=True)
    print("=== Nonlinear Programming (Kuhn-Tucker / KKT) - Example 3 ===")
    print("Problem: Minimize z = x1^2 + x2^2")
    print("         s.t. g1(x) = 4 - x1 - x2 <= 0")
    print("              g2(x) = 5 - 2*x1 - x2 <= 0")
    print("              x1, x2 >= 0")

    print("\nKKT Active-Set Evaluation:")
    for cand in res["kkt"]["candidates"]:
        status = "KKT OPTIMAL" if cand["kkt_satisfied"] else "Infeasible / Fails KKT"
        print(
            f"  Active={cand['active_set'] or ('None',)}: "
            f"(x1={cand['x1']:.2f}, x2={cand['x2']:.2f}), "
            f"lambda=({cand['lambda1']:.2f}, {cand['lambda2']:.2f}), "
            f"z={cand['z']:.2f} -> {status}"
        )

    opt = res["kkt"]["optimal"]
    print(
        f"\nOptimal Solution (Convex QP -> KKT is necessary & sufficient): "
        f"x1 = {opt['x1']:.4f}, x2 = {opt['x2']:.4f}, min z = {opt['z']:.4f}"
    )
    print(f"Lagrange Multipliers: lambda1 = {opt['lambda1']:.4f}, lambda2 = {opt['lambda2']:.4f}")
    sc = res["scipy_verification"]
    print(f"SciPy SLSQP Verification: x1={sc['x1']:.6f}, x2={sc['x2']:.6f}, z={sc['z']:.6f}")
    print(f"Plot saved to: {res['plot_path']}")


if __name__ == "__main__":
    main()
