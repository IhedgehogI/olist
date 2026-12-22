"""Campaign eligibility, budget accounting and cold-start behavior."""

from decimal import Decimal

import pandas as pd

from .common import group


def money(amount: float) -> Decimal:
    """BRL inputs use centavos. Never silently round a contact cost down."""
    value = Decimal(str(amount))
    if not value.is_finite() or value < 0 or value != value.quantize(Decimal("0.01")):
        raise ValueError("Expected nonnegative BRL with at most two decimal places")
    return value


def allocate(
    audience: pd.DataFrame, inventory: pd.DataFrame, budget: float = 0.0
) -> dict[str, dict]:
    """Unverified items are previews only. Never use another merchant's CATE."""
    remaining = money(budget)
    balance = inventory.set_index("product_id").available.to_dict()
    verified = inventory.stock.notna().any()
    offers = {}
    ranked = audience.assign(priority=audience.net * audience.risk)
    for row in ranked.sort_values(["priority", "uid"], ascending=[False, True]).itertuples():
        products = [p for p in row.products if not verified or balance.get(p, 0) > 0]
        cost = money(row.cost_brl) if pd.notna(row.cost_brl) else None
        eligible = bool(
            verified
            and products
            and pd.notna(row.cate)
            and row.net > 0
            and cost is not None
            and cost <= remaining
            and remaining > 0
        )
        arm = group(row.uid) if eligible else None
        send = eligible and arm == 1
        if send:
            balance[products[0]] -= 1
            remaining -= cost
        offers[row.uid] = dict(
            risk=row.risk,
            cate=None if pd.isna(row.cate) else row.cate,
            arm=arm,
            eligible=eligible,
            communicate=send,
            products=products,
            stock_verified=bool(verified),
            net_brl=float(row.net) if send else None,
        )
    return offers


def lookup(bundle: dict, uid: str) -> dict:
    return bundle["offers"].get(
        uid,
        dict(
            risk=None,
            cate=None,
            arm=None,
            stock_verified=False,
            eligible=False,
            communicate=False,
            products=bundle["popular"],
            net_brl=None,
        ),
    )
