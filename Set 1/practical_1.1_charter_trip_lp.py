"""Practical 1.1: Charter Trip Linear Programming Problem (Formulation, Reduction, Graphical Method).

Solves the 3-variable charter trip LP by reducing it to 2 variables using x1 + x2 + x3 = 200,
finds all feasible corner points, identifies the optimal package mix, verifies against
scipy.optimize.linprog, and generates a graphical solution plot.
"""

from pathlib import Path
from itertools import combinations
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog


TOTAL_PERSONS = 200
AIRCRAFT_FLAT_FEE = 200_000

PACKAGES = {
    "Deluxe": {"price": 10_000, "hotel": 3_000, "meals_other": 4_750},
    "Standard": {"price": 7_000, "hotel": 2_200, "meals_other": 2_500},
    "Economy": {"price": 6_500, "hotel": 1_900, "meals_other": 2_200},
}


def unit_contributions() -> dict[str, int]:
    """Compute per-person profit contribution before the flat aircraft fee."""
    return {
        name: d["price"] - d["hotel"] - d["meals_other"]
        for name, d in PACKAGES.items()
    }


def evaluate_profit_3var(x1: float, x2: float, x3: float) -> float:
    """Compute net profit Z = 2250*x1 + 2300*x2 + 2400*x3 - 200000."""
    contrib = unit_contributions()
    return (
        contrib["Deluxe"] * x1
        + contrib["Standard"] * x2
        + contrib["Economy"] * x3
        - AIRCRAFT_FLAT_FEE
    )


def evaluate_profit_2var(x1: float, x2: float) -> float:
    """Compute restated 2-variable profit Z = 280000 - 150*x1 - 100*x2."""
    return evaluate_profit_3var(x1, x2, TOTAL_PERSONS - x1 - x2)


def is_feasible_2var(x1: float, x2: float, tol: float = 1e-7) -> bool:
    """Check all restated 2-variable constraints for (x1, x2)."""
    x3 = TOTAL_PERSONS - x1 - x2
    return (
        x1 >= 20 - tol          # a. >= 10% Deluxe (20)
        and x1 <= 60 + tol      # d. <= 60 Deluxe
        and x2 >= 70 - tol      # b. >= 35% Standard (70)
        and x2 <= 140 + tol     # b. <= 70% Standard (140)
        and x3 >= 60 - tol      # c. >= 30% Economy (60) => x1 + x2 <= 140
        and (x1 + x2) >= 120 - tol  # e. Deluxe + Standard >= 120
        and x1 >= -tol
        and x2 >= -tol
    )


def find_feasible_vertices() -> list[tuple[float, float]]:
    """Enumerate pairwise intersections of boundary lines and keep feasible vertices."""
    # Each line: a*x1 + b*x2 = c
    lines = [
        (1.0, 0.0, 20.0),    # x1 = 20
        (1.0, 0.0, 60.0),    # x1 = 60
        (0.0, 1.0, 70.0),    # x2 = 70
        (0.0, 1.0, 140.0),   # x2 = 140
        (1.0, 1.0, 140.0),   # x1 + x2 = 140 (from x3 >= 60)
        (1.0, 1.0, 120.0),   # x1 + x2 = 120
    ]

    vertices: list[tuple[float, float]] = []
    for (a1, b1, c1), (a2, b2, c2) in combinations(lines, 2):
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-12:
            continue
        x1 = (c1 * b2 - c2 * b1) / det
        x2 = (a1 * c2 - a2 * c1) / det
        if is_feasible_2var(x1, x2):
            pt = (round(x1, 6), round(x2, 6))
            if not any(abs(pt[0] - vx) < 1e-6 and abs(pt[1] - vy) < 1e-6 for vx, vy in vertices):
                vertices.append(pt)

    # Sort vertices counter-clockwise around their centroid for clean polygon plotting
    cx = sum(v[0] for v in vertices) / len(vertices)
    cy = sum(v[1] for v in vertices) / len(vertices)
    vertices.sort(key=lambda p: np.arctan2(p[1] - cy, p[0] - cx))
    return vertices


def solve_with_scipy() -> dict[str, float]:
    """Cross-verify the 3-variable LP using scipy.optimize.linprog."""
    contrib = unit_contributions()
    # linprog minimizes c^T x, so negate contributions
    c = [-contrib["Deluxe"], -contrib["Standard"], -contrib["Economy"]]
    A_ub = [
        [-1, -1, 0],  # x1 + x2 >= 120
    ]
    b_ub = [-120]
    A_eq = [[1, 1, 1]]
    b_eq = [TOTAL_PERSONS]
    bounds = [(20, 60), (70, 140), (60, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"SciPy linprog failed: {res.message}")
    x1, x2, x3 = res.x
    return {
        "x1": float(x1),
        "x2": float(x2),
        "x3": float(x3),
        "profit": float(-res.fun - AIRCRAFT_FLAT_FEE),
    }


def solve_practical_1_1(save_plot: bool = True) -> dict:
    """Solve Practical 1.1 and optionally save the graphical method plot."""
    vertices = find_feasible_vertices()
    evaluated = [
        {
            "x1": x1,
            "x2": x2,
            "x3": TOTAL_PERSONS - x1 - x2,
            "profit": evaluate_profit_2var(x1, x2),
        }
        for x1, x2 in vertices
    ]
    best = max(evaluated, key=lambda row: row["profit"])
    scipy_res = solve_with_scipy()

    plot_path = None
    if save_plot:
        plot_dir = Path(__file__).resolve().parent / "plots"
        plot_dir.mkdir(exist_ok=True)
        plot_path = plot_dir / "practical_1_1_graphical.png"
        _plot_feasible_region(vertices, best, plot_path)

    return {
        "contributions": unit_contributions(),
        "vertices": evaluated,
        "optimal": best,
        "scipy_verification": scipy_res,
        "plot_path": str(plot_path) if plot_path else None,
    }


def _plot_feasible_region(
    vertices: list[tuple[float, float]], best: dict, out_path: Path
) -> None:
    """Render and save the 2-variable graphical solution plot."""
    fig, ax = plt.subplots(figsize=(8, 6))
    x_vals = np.linspace(0, 100, 400)

    ax.axvline(20, color="tab:blue", linestyle="--", label=r"$x_1 = 20$ (Deluxe $\geq 10\%$)")
    ax.axvline(60, color="tab:cyan", linestyle="--", label=r"$x_1 = 60$ (Deluxe $\leq 60$)")
    ax.axhline(70, color="tab:green", linestyle="--", label=r"$x_2 = 70$ (Standard $\geq 35\%$)")
    ax.plot(x_vals, 120 - x_vals, color="tab:orange", label=r"$x_1 + x_2 = 120$ (Hotel min)")
    ax.plot(x_vals, 140 - x_vals, color="tab:red", label=r"$x_1 + x_2 = 140$ (Economy $\geq 30\%$)")

    poly_x = [v[0] for v in vertices] + [vertices[0][0]]
    poly_y = [v[1] for v in vertices] + [vertices[0][1]]
    ax.fill(poly_x, poly_y, color="lightblue", alpha=0.5, label="Feasible Region")

    for x1, x2 in vertices:
        z = evaluate_profit_2var(x1, x2)
        ax.plot(x1, x2, "ko", markersize=6)
        offset = (6, 6)
        if abs(x1 - 50) < 1e-3 and abs(x2 - 70) < 1e-3:
            offset = (-72, -24)
        elif abs(x1 - 60) < 1e-3 and abs(x2 - 70) < 1e-3:
            offset = (8, -22)
        ax.annotate(
            f"({int(round(x1))}, {int(round(x2))})\nZ=Rs.{int(round(z)):,}",
            (x1, x2),
            textcoords="offset points",
            xytext=offset,
            fontsize=8,
        )

    ax.plot(
        best["x1"],
        best["x2"],
        marker="*",
        color="gold",
        markeredgecolor="black",
        markersize=15,
        label=f"Optimal ({int(round(best['x1']))}, {int(round(best['x2']))})",
    )

    ax.set_xlim(0, 95)
    ax.set_ylim(40, 145)
    ax.set_xlabel(r"Deluxe Packages ($x_1$)")
    ax.set_ylabel(r"Standard Packages ($x_2$)")
    ax.set_title("Practical 1.1: Charter Trip LP (Graphical Method)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    result = solve_practical_1_1(save_plot=True)
    c = result["contributions"]
    print("=== Practical 1.1: Charter Trip LP ===")
    print(f"Per-person margins (Rs.): Deluxe={c['Deluxe']}, Standard={c['Standard']}, Economy={c['Economy']}")
    print("Formulation (3 vars): Max Z = 2250*x1 + 2300*x2 + 2400*x3 - 200000")
    print("Restated (2 vars, x3 = 200 - x1 - x2): Max Z = 280000 - 150*x1 - 100*x2")
    print("\nCorner Points of Feasible Region:")
    for row in result["vertices"]:
        print(
            f"  (x1={row['x1']:.0f}, x2={row['x2']:.0f}, x3={row['x3']:.0f})"
            f" -> Profit Z = Rs. {row['profit']:,.2f}"
        )
    opt = result["optimal"]
    print(
        f"\nOptimal Solution: Deluxe (x1) = {opt['x1']:.0f}, "
        f"Standard (x2) = {opt['x2']:.0f}, Economy (x3) = {opt['x3']:.0f}"
    )
    print(f"Maximum Net Profit: Rs. {opt['profit']:,.2f}")
    sc = result["scipy_verification"]
    print(
        f"SciPy Verification: x1={sc['x1']:.2f}, x2={sc['x2']:.2f}, "
        f"x3={sc['x3']:.2f}, Z=Rs. {sc['profit']:,.2f}"
    )
    print(f"Plot saved to: {result['plot_path']}")


if __name__ == "__main__":
    main()
