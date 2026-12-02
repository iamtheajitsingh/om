"""Practical 3.4: EOQ with Quantity Discount (Price Break Evaluation).

Determines annual demand from past order records (8 orders * 200 units = 1,600),
computes standard EOQ at Rs. 400/unit, evaluates the Purchase Manager's 500-unit
order policy with a 10% discount, and reports cost savings and justification.
"""

import math


def total_annual_cost(
    D: float, Q: float, price: float, ordering_cost: float, carrying_rate: float
) -> dict[str, float]:
    """Compute purchase, ordering, carrying, and total annual inventory cost."""
    purchase = D * price
    ordering = (D / Q) * ordering_cost
    carrying = (Q / 2.0) * (carrying_rate * price)
    return {
        "Q": Q,
        "price": price,
        "purchase_cost": purchase,
        "ordering_cost": ordering,
        "carrying_cost": carrying,
        "total_cost": purchase + ordering + carrying,
    }


def solve_practical_3_4() -> dict:
    """Solve Practical 3.4 and compare past, optimal-no-discount, and discount policies."""
    past_orders_per_year = 8
    past_order_size = 200
    D = float(past_orders_per_year * past_order_size)  # 1,600 units/year
    Co = 500.0
    carrying_rate = 0.40
    base_price = 400.0
    discount_rate = 0.10
    discount_price = base_price * (1.0 - discount_rate)  # Rs. 360
    discount_min_q = 500.0

    ch_base = carrying_rate * base_price
    eoq_base = math.sqrt((2.0 * D * Co) / ch_base)

    past_policy = total_annual_cost(D, past_order_size, base_price, Co, carrying_rate)
    eoq_policy = total_annual_cost(D, eoq_base, base_price, Co, carrying_rate)
    discount_policy = total_annual_cost(D, discount_min_q, discount_price, Co, carrying_rate)

    saving_vs_eoq = eoq_policy["total_cost"] - discount_policy["total_cost"]
    saving_vs_past = past_policy["total_cost"] - discount_policy["total_cost"]

    return {
        "D": D,
        "Co": Co,
        "carrying_rate": carrying_rate,
        "base_price": base_price,
        "discount_price": discount_price,
        "eoq_base": eoq_base,
        "past_policy": past_policy,
        "eoq_policy": eoq_policy,
        "discount_policy": discount_policy,
        "saving_vs_eoq": saving_vs_eoq,
        "saving_vs_past": saving_vs_past,
        "is_justified": saving_vs_eoq > 0,
    }


def main() -> None:
    res = solve_practical_3_4()
    print("=== Practical 3.4: EOQ with Quantity Discount ===")
    print(f"Annual Demand (D) = 8 * 200 = {res['D']:.0f} units/year")
    print(f"Standard EOQ without discount (at Rs. {res['base_price']:.0f}/unit): Q* = {res['eoq_base']:.0f} units")

    for label, pol in [
        ("Past Policy (Q=200, Rs.400)", res["past_policy"]),
        ("Optimal EOQ without Discount (Q=100, Rs.400)", res["eoq_policy"]),
        ("Manager's Discount Policy (Q=500, Rs.360)", res["discount_policy"]),
    ]:
        print(f"\n{label}:")
        print(f"  Purchase Cost : Rs. {pol['purchase_cost']:>10,.2f}")
        print(f"  Ordering Cost : Rs. {pol['ordering_cost']:>10,.2f}")
        print(f"  Carrying Cost : Rs. {pol['carrying_cost']:>10,.2f}")
        print(f"  Total Cost    : Rs. {pol['total_cost']:>10,.2f}")

    verdict = "YES, the Purchase Manager is justified." if res["is_justified"] else "NO, not justified."
    print(f"\nDecision: {verdict}")
    print(f"Effect on Company: Saves Rs. {res['saving_vs_eoq']:,.2f}/year vs. standard EOQ")
    print(f"                   (and saves Rs. {res['saving_vs_past']:,.2f}/year vs. past ordering policy)")


if __name__ == "__main__":
    main()
