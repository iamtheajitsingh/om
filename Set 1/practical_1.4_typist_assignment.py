"""Practical 1.4: Typists Job Allocation (Hungarian Assignment Problem).

Computes full-hour billing cost matrix (ceil(pages / speed) * hourly_rate), solves the
minimum-cost 1-to-1 assignment using the Hungarian algorithm, checks for alternative
optima, and cross-verifies with scipy.optimize.linear_sum_assignment.
"""

import math
from itertools import permutations
import numpy as np
from scipy.optimize import linear_sum_assignment


TYPISTS = {
    "A": {"rate": 5, "speed": 12},
    "B": {"rate": 6, "speed": 14},
    "C": {"rate": 3, "speed": 8},
    "D": {"rate": 4, "speed": 10},
    "E": {"rate": 4, "speed": 11},
}

JOBS = {
    "P": 199,
    "Q": 175,
    "R": 145,
    "S": 298,
    "T": 178,
}


def build_cost_matrix() -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Compute billed hours matrix and rupee cost matrix."""
    typist_names = list(TYPISTS.keys())
    job_names = list(JOBS.keys())
    n, m = len(typist_names), len(job_names)

    hours = np.zeros((n, m), dtype=int)
    costs = np.zeros((n, m), dtype=int)
    for i, t in enumerate(typist_names):
        rate = TYPISTS[t]["rate"]
        speed = TYPISTS[t]["speed"]
        for j, jb in enumerate(job_names):
            hrs = math.ceil(JOBS[jb] / speed)
            hours[i, j] = hrs
            costs[i, j] = hrs * rate
    return typist_names, job_names, hours, costs


def hungarian_min_cost(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """Solve square assignment problem via the O(n^3) Jonker-Volgenant/Hungarian potential method."""
    n = cost_matrix.shape[0]
    u = np.zeros(n + 1, dtype=int)
    v = np.zeros(n + 1, dtype=int)
    p = np.zeros(n + 1, dtype=int)
    way = np.zeros(n + 1, dtype=int)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = int(cost_matrix[i0 - 1, j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += int(delta)
                    v[j] -= int(delta)
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [None] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            assignment[p[j] - 1] = (p[j] - 1, j - 1)
    return assignment


def find_all_optimal_assignments(cost_matrix: np.ndarray, min_cost: int) -> list[tuple[int, ...]]:
    """Enumerate all 5! = 120 permutations to check if multiple optimal assignments exist."""
    n = cost_matrix.shape[0]
    return [
        perm
        for perm in permutations(range(n))
        if sum(int(cost_matrix[i, perm[i]]) for i in range(n)) == min_cost
    ]


def solve_practical_1_4() -> dict:
    """Solve Practical 1.4 and return cost matrix, optimal allocation, and SciPy verification."""
    typists, jobs, hours, costs = build_cost_matrix()
    pairs = hungarian_min_cost(costs)
    total_cost = sum(int(costs[r, c]) for r, c in pairs)

    row_ind, col_ind = linear_sum_assignment(costs)
    scipy_cost = int(costs[row_ind, col_ind].sum())

    all_opt_perms = find_all_optimal_assignments(costs, total_cost)

    schedule = [
        {
            "typist": typists[r],
            "job": jobs[c],
            "pages": JOBS[jobs[c]],
            "speed": TYPISTS[typists[r]]["speed"],
            "billed_hours": int(hours[r, c]),
            "hourly_rate": TYPISTS[typists[r]]["rate"],
            "cost": int(costs[r, c]),
        }
        for r, c in pairs
    ]

    return {
        "typists": typists,
        "jobs": jobs,
        "hours_matrix": hours,
        "cost_matrix": costs,
        "schedule": schedule,
        "min_cost": total_cost,
        "all_optimal_assignments": [
            {typists[i]: jobs[perm[i]] for i in range(len(typists))}
            for perm in all_opt_perms
        ],
        "scipy_min_cost": scipy_cost,
    }


def main() -> None:
    res = solve_practical_1_4()
    typists = res["typists"]
    jobs = res["jobs"]
    costs = res["cost_matrix"]

    print("=== Practical 1.4: Typists Job Allocation (Hungarian Assignment) ===")
    print("Cost Matrix (Rs., paying full hours = ceil(pages / speed) * rate):")
    print("      " + " ".join(f"{jb:>6}" for jb in jobs))
    for i, t in enumerate(typists):
        print(f"  {t}   " + " ".join(f"{costs[i, j]:>6}" for j in range(len(jobs))))

    print("\nOptimal Least-Cost Allocation:")
    for item in res["schedule"]:
        print(
            f"  Typist {item['typist']} -> Job {item['job']} "
            f"({item['pages']} pages @ {item['speed']} pph = {item['billed_hours']} hrs "
            f"* Rs.{item['hourly_rate']}/hr = Rs. {item['cost']})"
        )

    print(f"\nMinimum Total Cost: Rs. {res['min_cost']}")
    print(f"SciPy Verification: Rs. {res['scipy_min_cost']}")
    if len(res["all_optimal_assignments"]) > 1:
        print(f"Note: {len(res['all_optimal_assignments'])} alternative optimal assignments exist:")
        for idx, mapping in enumerate(res["all_optimal_assignments"], 1):
            print(f"  Option {idx}: {mapping}")


if __name__ == "__main__":
    main()
