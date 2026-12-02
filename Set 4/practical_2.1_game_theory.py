"""Practical 2.1: Two-Person Zero-Sum Game Theory Solver.

Constructs the 3x2 payoff matrix for Player A, checks for a pure-strategy saddle point
via maximin/minimax, performs dominance analysis, and provides a general LP mixed-strategy
solver via scipy.optimize.linprog for verification or non-saddle-point games.
"""

import numpy as np
from scipy.optimize import linprog


STRATEGIES_A = ["A1", "A2", "A3"]
STRATEGIES_B = ["B1", "B2"]

# Payoff matrix from Player A's perspective:
# (A1, B1): A pays 1 -> -1 ; (A1, B2): B pays 6 -> +6
# (A2, B1): B pays 2 -> +2 ; (A2, B2): B pays 4 -> +4
# (A3, B1): A pays 2 -> -2 ; (A3, B2): A pays 6 -> -6
PAYOFF_MATRIX = np.array(
    [
        [-1, 6],
        [2, 4],
        [-2, -6],
    ],
    dtype=float,
)


def find_saddle_points(payoff: np.ndarray) -> dict:
    """Compute row minima, column maxima, maximin, minimax, and saddle points."""
    row_mins = payoff.min(axis=1)
    col_maxs = payoff.max(axis=0)
    maximin = float(row_mins.max())
    minimax = float(col_maxs.min())

    saddle_cells = [
        (i, j)
        for i in range(payoff.shape[0])
        for j in range(payoff.shape[1])
        if payoff[i, j] == row_mins[i] == col_maxs[j]
    ]
    return {
        "row_mins": row_mins,
        "col_maxs": col_maxs,
        "maximin": maximin,
        "minimax": minimax,
        "has_saddle_point": maximin == minimax and len(saddle_cells) > 0,
        "saddle_cells": saddle_cells,
    }


def find_dominated_rows_cols(payoff: np.ndarray) -> dict[str, list[str]]:
    """Identify strictly/weakly dominated rows for A and columns for B."""
    m, n = payoff.shape
    dominated_rows = []
    for i in range(m):
        for k in range(m):
            if i != k and np.all(payoff[k] >= payoff[i]) and np.any(payoff[k] > payoff[i]):
                dominated_rows.append(f"{STRATEGIES_A[i]} dominated by {STRATEGIES_A[k]}")
                break

    dominated_cols = []
    for j in range(n):
        for k in range(n):
            if j != k and np.all(payoff[:, k] <= payoff[:, j]) and np.any(payoff[:, k] < payoff[:, j]):
                dominated_cols.append(f"{STRATEGIES_B[j]} dominated by {STRATEGIES_B[k]}")
                break

    return {"rows": dominated_rows, "cols": dominated_cols}


def solve_game_lp(payoff: np.ndarray) -> dict:
    """Solve any zero-sum game (pure or mixed) via Linear Programming."""
    m, n = payoff.shape
    shift = max(0.0, -float(payoff.min()) + 1.0)
    P_pos = payoff + shift

    # Player A: Max v => Min -v s.t. P^T p >= v, sum(p) = 1, p >= 0
    # Variables: [p_1, ..., p_m, v]
    c_a = np.zeros(m + 1)
    c_a[-1] = -1.0
    A_ub_a = np.hstack([-P_pos.T, np.ones((n, 1))])
    b_ub_a = np.zeros(n)
    A_eq_a = np.zeros((1, m + 1))
    A_eq_a[0, :m] = 1.0
    b_eq_a = np.array([1.0])
    bounds_a = [(0, None)] * m + [(None, None)]
    res_a = linprog(c_a, A_ub=A_ub_a, b_ub=b_ub_a, A_eq=A_eq_a, b_eq=b_eq_a, bounds=bounds_a, method="highs")

    # Player B: Min v => Variables [q_1, ..., q_n, v] s.t. P q <= v, sum(q) = 1, q >= 0
    c_b = np.zeros(n + 1)
    c_b[-1] = 1.0
    A_ub_b = np.hstack([P_pos, -np.ones((m, 1))])
    b_ub_b = np.zeros(m)
    A_eq_b = np.zeros((1, n + 1))
    A_eq_b[0, :n] = 1.0
    b_eq_b = np.array([1.0])
    bounds_b = [(0, None)] * n + [(None, None)]
    res_b = linprog(c_b, A_ub=A_ub_b, b_ub=b_ub_b, A_eq=A_eq_b, b_eq=b_eq_b, bounds=bounds_b, method="highs")

    if not (res_a.success and res_b.success):
        raise RuntimeError("Game LP failed to solve.")

    return {
        "prob_A": res_a.x[:m],
        "prob_B": res_b.x[:n],
        "value_of_game": float(res_a.x[-1] - shift),
    }


def solve_practical_2_1() -> dict:
    """Solve Practical 2.1 and verify saddle point with dominance and LP."""
    saddle = find_saddle_points(PAYOFF_MATRIX)
    dominance = find_dominated_rows_cols(PAYOFF_MATRIX)
    lp_res = solve_game_lp(PAYOFF_MATRIX)

    return {
        "payoff_matrix": PAYOFF_MATRIX,
        "saddle": saddle,
        "dominance": dominance,
        "lp_solution": lp_res,
    }


def main() -> None:
    res = solve_practical_2_1()
    saddle = res["saddle"]
    print("=== Practical 2.1: Two-Person Zero-Sum Game ===")
    print("Payoff Matrix to Player A (in Rs.):")
    print("        " + "  ".join(f"{b:>6}" for b in STRATEGIES_B) + "  | Row Min")
    for i, a in enumerate(STRATEGIES_A):
        row_str = "  ".join(f"{PAYOFF_MATRIX[i, j]:>6.0f}" for j in range(len(STRATEGIES_B)))
        print(f"  {a}    {row_str}  | {saddle['row_mins'][i]:>7.0f}")
    print("ColMax  " + "  ".join(f"{cm:>6.0f}" for cm in saddle["col_maxs"]))

    print(f"\nMaximin = {saddle['maximin']:.0f}, Minimax = {saddle['minimax']:.0f}")
    if res["dominance"]["rows"] or res["dominance"]["cols"]:
        print("Dominance Check:")
        for d in res["dominance"]["rows"] + res["dominance"]["cols"]:
            print(f"  - {d}")

    if saddle["has_saddle_point"]:
        cells = ", ".join(f"({STRATEGIES_A[r]}, {STRATEGIES_B[c]})" for r, c in saddle["saddle_cells"])
        print(f"\nSaddle Point Exists at: {cells}")
        r0, c0 = saddle["saddle_cells"][0]
        print(f"Optimal Pure Strategy for Player A: {STRATEGIES_A[r0]}")
        print(f"Optimal Pure Strategy for Player B: {STRATEGIES_B[c0]}")
        print(f"Value of the Game (V): Rs. {saddle['maximin']:.2f} (Player B pays Rs. 2 to Player A)")

    lp = res["lp_solution"]
    print(
        f"\nLP Verification: p_A = {np.round(lp['prob_A'], 4).tolist()}, "
        f"p_B = {np.round(lp['prob_B'], 4).tolist()}, "
        f"Value = Rs. {lp['value_of_game']:.2f}"
    )


if __name__ == "__main__":
    main()
