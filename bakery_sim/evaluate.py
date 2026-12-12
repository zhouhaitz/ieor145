"""
Policy evaluation: run pricing + production policies on the same test days and compare them.

Every entry faces the identical customers (same seeds), so differences in profit, revenue and
waste come only from the prices and bake quantities each entry chooses. Profit is revenue plus
salvage revenue (leftovers valued at salvage_fraction of menu price; 0 when that fraction is 0)
minus bake cost. Averaging over several seeds shows how much a result depends on luck.

run_summary turns one simulated run into four tidy tables (purchases, sales by hour, inventory,
daily totals); evaluate_policy reports the per-day means of the daily totals.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bakery_sim.config import Scenario
from bakery_sim.dataset import Dataset
from bakery_sim.interfaces import NO_PURCHASE, PricingPolicy, ProductionPolicy
from bakery_sim.simulator import simulate_test

DEFAULT_TEST_SEEDS = [1, 2, 3, 4, 5]

SUMMARY_METRICS = ["profit", "revenue", "bake_cost", "salvage_revenue", "waste_units", "sell_through"]


def unit_costs(scenario: Scenario) -> dict[str, float]:
    """Cost to bake one unit of each product."""
    return {product.product_id: product.unit_cost for product in scenario.products}


def salvage_values(scenario: Scenario) -> dict[str, float]:
    """Value recovered per leftover unit of each product (e.g. resale app)."""
    return {product.product_id: scenario.salvage_fraction * product.base_price for product in scenario.products}


def menu_prices(scenario: Scenario) -> dict[str, float]:
    """Menu price of each product (used to value TGTG bags)."""
    return {product.product_id: product.base_price for product in scenario.products}


def scenario_variant(
    scenario: Scenario, demand_scale: float = 1.0, day_old_value_share: float | None = None, seed: int | None = None
) -> Scenario:
    """Copy of the scenario with scaled traffic, every customer type's day_old_value_share set, and/or a new seed."""
    changes: dict = {"daily_customers": {day: count * demand_scale for day, count in scenario.daily_customers.items()}}
    if day_old_value_share is not None:
        changes["customer_types"] = [
            replace(customer_type, day_old_value_share=day_old_value_share) for customer_type in scenario.customer_types
        ]
    if seed is not None:
        changes["seed"] = seed
    return scenario.with_overrides(**changes)


def popular_items(register_history: Dataset, quantile: float = 0.75) -> list[str]:
    """Items whose average daily fresh units sold are at or above the quantile across items, best seller first."""
    fresh_stock = register_history.inventory[register_history.inventory["age"] == 0]
    average_fresh_units = fresh_stock.groupby("product_id")["sold_units"].mean()
    cutoff = average_fresh_units.quantile(quantile)
    popular = average_fresh_units[average_fresh_units >= cutoff]
    ordered = popular.reset_index().sort_values(["sold_units", "product_id"], ascending=[False, True])
    return ordered["product_id"].tolist()


def run_summary(dataset: Dataset, scenario: Scenario) -> dict[str, pd.DataFrame]:
    """Four tables for one run: purchases, sales_by_hour, inventory (per day, item, age) and daily_totals."""
    purchases = _purchases_table(dataset)
    inventory = _inventory_table(dataset)
    return {
        "purchases": purchases,
        "sales_by_hour": _sales_by_hour_table(purchases),
        "inventory": inventory,
        "daily_totals": _daily_totals_table(purchases, inventory, scenario),
    }


def save_run_summary(summary: dict[str, pd.DataFrame], directory: str | Path) -> None:
    """Write one CSV per table (purchases.csv, sales_by_hour.csv, inventory.csv, daily_totals.csv)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for table_name, table in summary.items():
        table.to_csv(directory / f"{table_name}.csv", index=False)


def _purchases_table(dataset: Dataset) -> pd.DataFrame:
    """Every purchase with its day of week and the ladder level it was sold at."""
    purchases = dataset.choices[dataset.choices["chosen_product_id"] != NO_PURCHASE]
    purchases = purchases.rename(columns={"chosen_product_id": "product_id", "chosen_age": "age"})
    price_levels = dataset.prices.rename(columns={"price_level": "level"})[
        ["day_index", "hour", "product_id", "age", "level"]
    ]
    purchases = purchases.merge(price_levels, on=["day_index", "hour", "product_id", "age"], how="left")
    purchases = purchases.merge(dataset.days[["day_index", "day_of_week"]], on="day_index", how="left")
    columns = ["day_index", "day_of_week", "hour", "product_id", "age", "price_paid", "level"]
    return purchases[columns].reset_index(drop=True)


def _sales_by_hour_table(purchases: pd.DataFrame) -> pd.DataFrame:
    grouped = purchases.groupby(["day_index", "hour", "product_id", "age"], as_index=False)
    sales = grouped.agg(units_sold=("price_paid", "size"), revenue=("price_paid", "sum"))
    sales["average_price"] = sales["revenue"] / sales["units_sold"]
    return sales


def _inventory_table(dataset: Dataset) -> pd.DataFrame:
    unit_columns = ["start_units", "baked_units", "sold_units", "carried_over_units", "wasted_units"]
    inventory = dataset.inventory[["day_index", "product_id", "age", *unit_columns]].copy()
    inventory["sell_through"] = _sell_through(
        inventory["sold_units"], inventory["start_units"] + inventory["baked_units"]
    )
    return inventory


def _daily_totals_table(purchases: pd.DataFrame, inventory: pd.DataFrame, scenario: Scenario) -> pd.DataFrame:
    unit_cost = inventory["product_id"].map(unit_costs(scenario))
    salvage_value = inventory["product_id"].map(salvage_values(scenario))
    money = pd.DataFrame(
        {
            "day_index": inventory["day_index"],
            "bake_cost": inventory["baked_units"] * unit_cost,
            "salvage_revenue": inventory["wasted_units"] * salvage_value,
        }
    )
    units = inventory.groupby("day_index")[["start_units", "baked_units", "sold_units", "wasted_units"]].sum()
    totals = money.groupby("day_index")[["bake_cost", "salvage_revenue"]].sum()
    totals["revenue"] = purchases.groupby("day_index")["price_paid"].sum()
    totals["revenue"] = totals["revenue"].fillna(0.0)
    totals["units_sold"] = units["sold_units"]
    totals["units_baked"] = units["baked_units"]
    totals["waste_units"] = units["wasted_units"]
    totals["profit"] = totals["revenue"] + totals["salvage_revenue"] - totals["bake_cost"]
    totals["sell_through"] = _sell_through(units["sold_units"], units["start_units"] + units["baked_units"])
    column_order = [
        "revenue",
        "units_sold",
        "units_baked",
        "waste_units",
        "bake_cost",
        "salvage_revenue",
        "profit",
        "sell_through",
    ]
    return totals[column_order].reset_index()


def _sell_through(units_sold: pd.Series, units_available: pd.Series) -> pd.Series:
    """Units sold / units available, 0 where nothing was available."""
    return (units_sold / units_available.where(units_available > 0)).fillna(0.0)


def evaluate_policy(
    scenario: Scenario, pricing_policy: PricingPolicy, production_policy: ProductionPolicy | None = None
) -> dict:
    """Per-day means on the test days; production_policy=None bakes the bakery's historical quantities."""
    test_run = simulate_test(scenario, pricing_policy, production_policy)
    summary = run_summary(test_run, scenario)
    daily_totals = summary["daily_totals"]
    inventory = summary["inventory"]
    units_available = inventory["start_units"].sum() + inventory["baked_units"].sum()
    return {
        "pricing": pricing_policy.name,
        "production": production_policy.name if production_policy is not None else "historical",
        "revenue": daily_totals["revenue"].mean(),
        "bake_cost": daily_totals["bake_cost"].mean(),
        "salvage_revenue": daily_totals["salvage_revenue"].mean(),
        "profit": daily_totals["profit"].mean(),
        "units_baked": daily_totals["units_baked"].mean(),
        "units_sold": daily_totals["units_sold"].mean(),
        "waste_units": daily_totals["waste_units"].mean(),
        "sell_through": daily_totals["units_sold"].sum() / units_available,
        "average_price_paid": summary["purchases"]["price_paid"].mean(),
    }


def compare_policies(
    scenario: Scenario,
    entries: dict[str, tuple[PricingPolicy, ProductionPolicy | None]],
    seeds: list[int] | None = None,
    return_per_seed: bool = False,
    baseline: str | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """One row per entry: mean and std across seeds, plus paired profit gain over `baseline` if given."""
    if baseline is not None and baseline not in entries:
        raise ValueError(f"baseline {baseline!r} must be one of the entry names {list(entries)}")
    seeds = seeds if seeds is not None else DEFAULT_TEST_SEEDS
    per_seed_rows = []
    for seed in seeds:
        seeded_scenario = scenario.with_overrides(seed=seed)
        for entry_name, (pricing_policy, production_policy) in entries.items():
            result = evaluate_policy(seeded_scenario, pricing_policy, production_policy)
            per_seed_rows.append({"entry": entry_name, "seed": seed, **result})
    per_seed = pd.DataFrame(per_seed_rows)
    summary_rows = []
    for entry_name in entries:
        entry_rows = per_seed[per_seed["entry"] == entry_name]
        row = {
            "entry": entry_name,
            "pricing": entry_rows["pricing"].iloc[0],
            "production": entry_rows["production"].iloc[0],
        }
        for metric in SUMMARY_METRICS:
            row[f"{metric}_mean"] = float(entry_rows[metric].mean())
            row[f"{metric}_std"] = float(np.std(entry_rows[metric], ddof=0))  # population std, so one seed gives 0
        if baseline is not None:
            # same seed = same customers, so per-seed differences remove most of the noise
            baseline_profit = per_seed[per_seed["entry"] == baseline].set_index("seed")["profit"]
            profit_gain = entry_rows.set_index("seed")["profit"] - baseline_profit
            row["profit_gain_vs_baseline_mean"] = float(profit_gain.mean())
            row["profit_gain_vs_baseline_std"] = float(np.std(profit_gain, ddof=0))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    return (summary, per_seed) if return_per_seed else summary
