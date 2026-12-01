"""
Policy evaluation: run pricing + production policies on the same test days and compare them.

Every entry faces the identical customers (same seeds), so differences in profit, revenue and
waste come only from the prices and bake quantities each entry chooses. Profit is revenue plus
leftover revenue (TGTG bags, or salvage when the scenario has no TGTG) minus bake cost; donated
units earn nothing. Averaging over several seeds shows how much a result depends on luck.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from bakery_sim.config import Scenario
from bakery_sim.interfaces import NO_PURCHASE, PricingPolicy, ProductionPolicy
from bakery_sim.simulator import simulate_test

SUMMARY_METRICS = ["profit", "revenue", "tgtg_revenue", "donated_units", "sell_through"]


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
    scenario: Scenario, demand_scale: float = 1.0, bag_capacity: int | None = None, seed: int | None = None
) -> Scenario:
    """Copy of the scenario with scaled customer traffic, a different TGTG bag capacity and/or seed."""
    changes: dict = {"daily_customers": {day: count * demand_scale for day, count in scenario.daily_customers.items()}}
    if bag_capacity is not None:
        if scenario.tgtg is None:
            raise ValueError("bag_capacity was given but the scenario has no TGTG settings")
        changes["tgtg"] = replace(scenario.tgtg, bag_capacity=bag_capacity)
    if seed is not None:
        changes["seed"] = seed
    return scenario.with_overrides(**changes)


def evaluate_policy(
    scenario: Scenario, pricing_policy: PricingPolicy, production_policy: ProductionPolicy | None = None
) -> dict:
    """Per-day means on the test days; production_policy=None bakes the bakery's historical quantities."""
    test_run = simulate_test(scenario, pricing_policy, production_policy)
    summary = test_run.daily_summary(
        unit_costs(scenario), salvage_values(scenario), tgtg=scenario.tgtg, menu_prices=menu_prices(scenario)
    )
    day_count = test_run.days["day_index"].nunique()
    purchases = test_run.choices[test_run.choices["chosen_product_id"] != NO_PURCHASE]
    return {
        "pricing": pricing_policy.name,
        "production": production_policy.name if production_policy is not None else "historical",
        "profit": summary["profit"].sum() / day_count,
        "revenue": summary["revenue"].sum() / day_count,
        "bake_cost": summary["cost"].sum() / day_count,
        "tgtg_revenue": summary["salvage_revenue"].sum() / day_count,  # salvage revenue when TGTG is off
        "units_baked": summary["baked_units"].sum() / day_count,
        "units_sold": summary["sold_units"].sum() / day_count,
        "tgtg_units": summary["tgtg_units"].sum() / day_count,
        "donated_units": summary["donated_units"].sum() / day_count,
        "sell_through": summary["sold_units"].sum() / summary["baked_units"].sum(),
        "average_price_paid": purchases["price_paid"].mean(),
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
    seeds = seeds if seeds is not None else [scenario.seed]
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
