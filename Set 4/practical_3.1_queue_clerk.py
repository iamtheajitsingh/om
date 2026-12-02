"""Practical 3.1: M/M/1 Queueing Analysis for Road Transport Reservation Clerk.

Computes steady-state M/M/1 queue metrics (Lq, Wq, Ls, Ws, rho), evaluates the effect
of installing a computer system that reduces average service time from 5 to 3 minutes,
and performs an 8-hour/day waiting-cost & break-even analysis at 12 paise/min.
"""

import argparse


def mm1_metrics(arrival_rate_hr: float, service_rate_hr: float) -> dict[str, float]:
    """Return standard steady-state M/M/1 performance measures."""
    if arrival_rate_hr >= service_rate_hr:
        raise ValueError("System unstable: arrival rate must be strictly less than service rate.")
    lam = arrival_rate_hr
    mu = service_rate_hr
    rho = lam / mu
    lq = (lam ** 2) / (mu * (mu - lam))
    ls = lam / (mu - lam)
    wq_hr = lq / lam
    ws_hr = ls / lam
    return {
        "lambda_per_hr": lam,
        "mu_per_hr": mu,
        "rho": rho,
        "Lq": lq,
        "Ls": ls,
        "Wq_hr": wq_hr,
        "Wq_min": wq_hr * 60.0,
        "Ws_hr": ws_hr,
        "Ws_min": ws_hr * 60.0,
    }


def solve_practical_3_1(daily_system_cost_rs: float | None = None) -> dict:
    """Solve Practical 3.1 parts (a), (b), and (c)."""
    lam = 8.0   # customers/hour
    mu_old = 12.0  # customers/hour (5 min service time)
    mu_new = 60.0 / 3.0  # 20 customers/hour (3 min service time)

    hours_per_day = 8.0
    waiting_cost_per_min_rs = 0.12  # 12 paise/min

    old_metrics = mm1_metrics(lam, mu_old)
    new_metrics = mm1_metrics(lam, mu_new)

    customers_per_day = lam * hours_per_day
    old_wait_min_day = customers_per_day * old_metrics["Wq_min"]
    new_wait_min_day = customers_per_day * new_metrics["Wq_min"]

    old_wait_cost_day = old_wait_min_day * waiting_cost_per_min_rs
    new_wait_cost_day = new_wait_min_day * waiting_cost_per_min_rs
    break_even_daily_cost = old_wait_cost_day - new_wait_cost_day

    comparison = None
    if daily_system_cost_rs is not None:
        new_total_cost = daily_system_cost_rs + new_wait_cost_day
        net_daily_saving = old_wait_cost_day - new_total_cost
        comparison = {
            "daily_system_cost_rs": daily_system_cost_rs,
            "new_total_daily_cost_rs": new_total_cost,
            "net_daily_saving_rs": net_daily_saving,
            "recommend_install": new_total_cost < old_wait_cost_day,
        }

    return {
        "current": old_metrics,
        "proposed": new_metrics,
        "customers_per_day": customers_per_day,
        "old_wait_min_day": old_wait_min_day,
        "new_wait_min_day": new_wait_min_day,
        "old_wait_cost_day_rs": old_wait_cost_day,
        "new_wait_cost_day_rs": new_wait_cost_day,
        "break_even_daily_system_cost_rs": break_even_daily_cost,
        "comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Practical 3.1: M/M/1 Reservation Clerk")
    parser.add_argument(
        "--daily-system-cost",
        type=float,
        default=None,
        help="Optional daily fixed cost of computer system (Rs./day) if provided.",
    )
    args = parser.parse_args()

    res = solve_practical_3_1(daily_system_cost_rs=args.daily_system_cost)
    cur = res["current"]
    prop = res["proposed"]

    print("=== Practical 3.1: Reservation Clerk (M/M/1 Queueing Model) ===")
    print("Assumptions: Poisson arrivals (lambda = 8/hr), Exponential service (mu = 12/hr),")
    print("             Single server (c = 1), FCFS discipline, Infinite population & queue capacity.")
    print(f"\na) Average number of customers waiting in queue (Lq): {cur['Lq']:.4f} (4/3) customers")
    print(f"b) Average waiting time before service (Wq): {cur['Wq_min']:.2f} minutes ({cur['Wq_hr']:.4f} hrs)")

    print("\nc) Computer System Evaluation (8-hour day, 64 customers/day):")
    print(f"   Current (5 min service, mu=12/hr):  Wq = {cur['Wq_min']:.2f} min -> "
          f"{res['old_wait_min_day']:.0f} min/day -> Waiting cost = Rs. {res['old_wait_cost_day_rs']:.2f}/day")
    print(f"   Proposed (3 min service, mu=20/hr): Wq = {prop['Wq_min']:.2f} min -> "
          f"{res['new_wait_min_day']:.0f} min/day -> Waiting cost = Rs. {res['new_wait_cost_day_rs']:.2f}/day")
    print(
        f"   Daily waiting-cost saving (Break-even limit): "
        f"Rs. {res['break_even_daily_system_cost_rs']:.2f}/day"
    )
    if res["comparison"] is not None:
        comp = res["comparison"]
        verdict = "INSTALL" if comp["recommend_install"] else "DO NOT INSTALL"
        print(
            f"   At system cost Rs. {comp['daily_system_cost_rs']:.2f}/day: "
            f"New Total = Rs. {comp['new_total_daily_cost_rs']:.2f}/day "
            f"(Net Saving = Rs. {comp['net_daily_saving_rs']:.2f}/day) -> {verdict}"
        )
    else:
        print(
            "   Note: The printed statement omits the fixed daily cost of the computer system; "
            f"install if its daily cost < Rs. {res['break_even_daily_system_cost_rs']:.2f}/day."
        )


if __name__ == "__main__":
    main()
