"""
Shared contracts between modules.

- DayCustomers / Customer: everything random about a day's customers, drawn BEFORE any
  price is known (arrivals.py + choice.py produce it). Two pricing policies run on the
  same DayCustomers face identical people with identical tastes (common random numbers).
- PricingContext / PricingPolicy: what a pricing policy sees each hour and what it returns.
- ProductionContext / ProductionPolicy: what a production policy sees each morning and what it bakes.
- TABLE_COLUMNS: exact column order of the four output tables.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from bakery_sim.config import Scenario

OptionKey = tuple[str, int]  # (product_id, age); age 0 = fresh, 1 = day-old


@dataclass(frozen=True)
class Customer:
    """One arriving customer and all of their pre-drawn randomness."""

    arrival_minute: float  # minutes since opening
    hour: int  # clock hour of arrival
    type_id: str
    planned_basket_size: int  # N >= 1
    pick_noise: np.ndarray  # shape (planned_basket_size, 1 + len(scenario.option_keys())); column 0 = leave


@dataclass(frozen=True)
class DayCustomers:
    """All customers of one day, sorted by arrival time."""

    day_index: int
    day_of_week: str
    demand_multiplier: float  # M_d
    customers: list[Customer]


@dataclass(frozen=True)
class PricingContext:
    """What a pricing policy may observe when setting prices (each open hour, or before each customer)."""

    scenario: Scenario
    day_index: int
    day_of_week: str
    hour: int
    inventory: dict[OptionKey, int]  # units on the shelf right now, by (product_id, age)
    minute: int = 0  # minutes since opening (0 at the start of the day)
    customers_served_today: int = 0  # customers who have already visited today


@dataclass(frozen=True)
class PriceDecision:
    """A price plus its ladder level and why it was set (logged in prices.csv)."""

    price: float  # dollars
    level: float  # fraction of the item's current menu price, e.g. 0.70
    reason: str  # e.g. "base", "end_of_day", "promo", "day_old", "policy"


class PricingPolicy(Protocol):
    """Sets the price of every (product_id, age); hourly by default, before each customer if it opts in."""

    name: str
    # optional class attribute: reprice_every_customer = True asks the simulator to call prices() before each customer

    def prices(self, context: PricingContext) -> dict[OptionKey, PriceDecision]: ...


@dataclass(frozen=True)
class ProductionContext:
    """What a production policy may observe each morning before baking."""

    scenario: Scenario
    day_index: int
    day_of_week: str
    available_product_ids: list[str]  # items on today's menu; anything else must bake 0
    carried_over_stock: dict[OptionKey, int] = field(default_factory=dict)  # day-old units already on the shelf


class ProductionPolicy(Protocol):
    """Decides how many units of each product to bake this morning (one bake at opening)."""

    name: str

    def bake_quantities(self, context: ProductionContext) -> dict[str, int]: ...


TABLE_COLUMNS = {
    "days": ["day_index", "date", "day_of_week", "split", "demand_multiplier"],
    "prices": ["day_index", "hour", "minute", "product_id", "age", "price", "price_level", "price_reason"],
    "choices": [
        "day_index",
        "visit_id",
        "arrival_minute",
        "hour",
        "type_id",
        "pick_number",
        "options",
        "chosen_product_id",
        "chosen_age",
        "price_paid",
    ],
    "inventory": [
        "day_index",
        "product_id",
        "age",
        "start_units",
        "baked_units",
        "sold_units",
        "carried_over_units",
        "wasted_units",
        "sellout_minute",
    ],
}

# choices.options format: "croissant@0:5.00;sourdough@1:3.85" = every (product@age:price) on the
# shelf at that pick. A walk-out/stop is chosen_product_id="none", chosen_age=-1, price_paid=0.0.
# inventory.wasted_units = leftovers that cannot carry over (valued by scenario.salvage_fraction).
# prices.minute = minutes since opening of the decision (the hour's start for hourly policies); per-customer
# policies log only options whose decision changed since the last logged one that day.
# inventory.sellout_minute is NaN if that (product, age) never ran out that day.
OPTION_SEPARATOR = ";"
NO_PURCHASE = "none"

# Columns hidden from the bakery (dropped in door-counter and register views).
TRUTH_ONLY_COLUMNS = {"days": ["demand_multiplier"], "choices": ["type_id"]}
