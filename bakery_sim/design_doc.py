"""
Simulation design write-up for the final report.

docs/simulation_design.template.md holds the prose with {placeholders}; this module fills them from the
scenario config (inputs) and from deterministic simulator runs on the config's own seed (results), so no
number in docs/simulation_design.md can drift from the code. Run:
python -m bakery_sim design-doc --config configs/acme.json --out docs/simulation_design.md
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import numpy as np
import pandas as pd

from bakery_sim.acme import DEFAULT_POPULARITY_RATIO, DEFAULT_POPULARITY_SEED
from bakery_sim.config import Scenario, load_scenario
from bakery_sim.dataset import Dataset
from bakery_sim.estimate import fit_price_aware_mnl, true_price_aware_parameters
from bakery_sim.evaluate import DEFAULT_TEST_SEEDS
from bakery_sim.pricing import FixedPricePolicy
from bakery_sim.report_card import report_card
from bakery_sim.simulator import simulate, simulate_history, simulate_test

DEFAULT_TEMPLATE_PATH = Path(__file__).resolve().parents[1] / "docs" / "simulation_design.template.md"
PLACEHOLDER_PATTERN = re.compile(r"\{([a-z][a-z0-9_]*)\}")  # LaTeX braces such as {i,a} never match
MINIMUM_CHOICES_FOR_MU_CHECK = 300  # a copy chosen at least this often has a well-determined mu
POPULARITY_DAYS = 28  # days simulated at menu price to measure item popularity


def render_template(template_text: str, values: dict[str, str]) -> str:
    """Replace every {name} by values[name]; a name with no value raises KeyError."""
    return PLACEHOLDER_PATTERN.sub(lambda match: values[match.group(1)], template_text)


def config_values(scenario: Scenario) -> dict[str, str]:
    """Inputs read straight from the scenario (and the build constants it was made with)."""
    walk_in = scenario.customer_types[0]
    shelf_lives = [product.shelf_life_days for product in scenario.products]
    prices = [product.base_price for product in scenario.products]
    mean_unit_cost_share = np.mean([product.unit_cost / product.base_price for product in scenario.products])
    historical = scenario.historical_pricing
    daily_customers = list(scenario.daily_customers.values())
    ladder_steps = sorted(scenario.price_ladder, reverse=True)
    warm_up_days = inspect.signature(simulate_test).parameters["warm_up_days"].default
    return {
        "value_scale": f"{next(iter(walk_in.wtp_multiplier.values())):.2f}",
        "spread_fraction": f"{walk_in.wtp_spread_fraction:.2f}",
        "day_old_value_share": f"{walk_in.day_old_value_share:.2f}",
        "product_count": str(len(scenario.products)),
        "same_day_product_count": str(sum(life == 1 for life in shelf_lives)),
        "day_old_product_count": str(sum(life > 1 for life in shelf_lives)),
        "longest_day_old_age": str(max(shelf_lives) - 1),
        "limited_day_product_count": str(sum(len(product.available_days) < 7 for product in scenario.products)),
        "price_minimum": f"{min(prices):.2f}",
        "price_maximum": f"{max(prices):.2f}",
        "unit_cost_percent": f"{100 * mean_unit_cost_share:.0f}",
        "open_hour": str(scenario.open_hour),
        "close_hour": str(scenario.close_hour),
        "customers_per_day": f"{round(float(np.mean(daily_customers)), -1):.0f}",
        "customers_per_day_lowest": f"{min(daily_customers):.0f}",
        "customers_per_day_highest": f"{max(daily_customers):.0f}",
        "busy_factor_cv": f"{scenario.demand_multiplier_cv:.2f}",
        "extra_picks_mean": f"{walk_in.basket_extra_mean:.1f}",
        "planned_picks_mean": f"{1 + walk_in.basket_extra_mean:.1f}",
        "popularity_ratio_target": f"{DEFAULT_POPULARITY_RATIO:.1f}",
        "popularity_seed": str(DEFAULT_POPULARITY_SEED),
        "price_step_percent": f"{100 * (ladder_steps[0] - ladder_steps[1]):.0f}",
        "history_days": str(scenario.n_history_days),
        "history_seed": str(scenario.seed),
        "test_days": str(scenario.n_test_days),
        "warm_up_days": str(warm_up_days),
        "test_seed_count": str(len(DEFAULT_TEST_SEEDS)),
        "end_of_day_percent_off": f"{100 * (1 - historical.end_of_day_level):.0f}",
        "end_of_day_hours": str(historical.end_of_day_hours),
        "day_old_percent_off": f"{100 * (1 - historical.day_old_level):.0f}",
        "deal_day_percent": f"{100 * historical.daily_deal_probability:.0f}",
        "deal_item_count": str(historical.daily_deal_item_count),
        "deal_hours": str(historical.daily_deal_hours),
        "deal_smallest_percent_off": f"{100 * (1 - max(historical.daily_deal_levels)):.0f}",
        "deal_largest_percent_off": f"{100 * (1 - min(historical.daily_deal_levels)):.0f}",
        "supply_ratio": f"{scenario.supply_ratio:.1f}",
        "salvage_percent": f"{100 * scenario.salvage_fraction:.0f}",
    }


def report_card_table(scenario: Scenario, history: Dataset) -> str:
    """The report card as a markdown table (metric, simulated value, sourced band, pass or info)."""
    rows = ["| Metric | Simulated | Band | Result |", "| --- | --- | --- | --- |"]
    for row in report_card(history, scenario).itertuples():
        band = "none" if np.isnan(row.low) else f"{row.low:g} to {row.high:g}"
        result = "info" if pd.isna(row.passed) else "pass" if row.passed else "FAIL"
        rows.append(f"| `{row.metric}` | {row.value:.3g} | {band} | {result} |")
    return "\n".join(rows)


def menu_popularity_ratio(scenario: Scenario) -> float:
    """90th over 10th percentile of units sold per menu day across items, at menu prices with unlimited stock."""
    dataset = simulate(
        scenario=scenario,
        policy=FixedPricePolicy(fresh_level=1.0),
        day_indices=list(range(POPULARITY_DAYS)),
        split="history",
        unlimited_inventory=True,
    )
    fresh_on_menu = dataset.inventory[(dataset.inventory["age"] == 0) & (dataset.inventory["baked_units"] > 0)]
    units_per_menu_day = fresh_on_menu.groupby("product_id")["sold_units"].mean()  # challahs are on the menu 3 days
    return float(np.quantile(units_per_menu_day, 0.9) / np.quantile(units_per_menu_day, 0.1))


def result_values(scenario: Scenario) -> dict[str, str]:
    """Numbers from simulator runs on the scenario's own seed: report card, MNL recovery, popularity, day-old sales."""
    history = simulate_history(scenario)
    choices = history.view("door_counter").choices
    fitted = fit_price_aware_mnl(choices, scenario)
    truth = true_price_aware_parameters(scenario)
    chosen_counts = choices.groupby(["chosen_product_id", "chosen_age"]).size()
    well_observed_copies = [
        copy for copy, count in chosen_counts.items() if count >= MINIMUM_CHOICES_FOR_MU_CHECK and copy in truth.mu
    ]
    worst_mu_error = max(abs(fitted.mu[copy] - truth.mu[copy]) for copy in well_observed_copies)
    day_old_units = history.inventory.loc[history.inventory["age"] >= 1, "sold_units"].sum()
    return {
        "report_card_table": report_card_table(scenario, history),
        "fitted_alpha": f"{fitted.alpha:.2f}",
        "true_alpha": f"{truth.alpha:.2f}",
        "alpha_error_percent": f"{100 * abs(fitted.alpha - truth.alpha) / truth.alpha:.1f}",
        "well_observed_copy_count": str(len(well_observed_copies)),
        "minimum_choices_for_mu_check": str(MINIMUM_CHOICES_FOR_MU_CHECK),
        "worst_mu_error": f"{worst_mu_error:.2f}",
        "popularity_ratio_measured": f"{menu_popularity_ratio(scenario):.1f}",
        "day_old_units_per_day": f"{day_old_units / len(history.days):.0f}",
    }


def run_design_doc(config_path: str | Path, template_path: str | Path, output_path: str | Path) -> None:
    """Fill the template from the config and write the finished document."""
    scenario = load_scenario(config_path)
    template_text = Path(template_path).read_text()
    values = {**config_values(scenario), **result_values(scenario)}
    Path(output_path).write_text(render_template(template_text, values))
