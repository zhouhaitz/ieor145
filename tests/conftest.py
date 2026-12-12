"""Shared fixtures: the baseline scenario and a small fast version of it."""

import dataclasses
from pathlib import Path

import pytest

from bakery_sim.config import DAYS_OF_WEEK, Scenario, load_scenario

BASELINE_PATH = Path(__file__).resolve().parents[1] / "configs" / "baseline.json"


@pytest.fixture
def baseline_scenario() -> Scenario:
    return load_scenario(BASELINE_PATH)


@pytest.fixture
def small_scenario(baseline_scenario: Scenario) -> Scenario:
    """Baseline with few days, for fast tests."""
    return baseline_scenario.with_overrides(n_history_days=7, n_test_days=3)


@pytest.fixture
def single_type_scenario(baseline_scenario: Scenario) -> Scenario:
    """One customer type, three fresh-only products with different appeal, relative price spread, 14 history days."""
    kept_products = [
        dataclasses.replace(product, shelf_life_days=1, appeal=appeal)
        for product, appeal in zip(baseline_scenario.products[:3], [1.0, 1.4, 0.7], strict=True)
    ]
    kept_ids = {product.product_id for product in kept_products}
    customer_type = dataclasses.replace(
        baseline_scenario.customer_types[1],
        type_id="everyone",
        wtp_multiplier={product_id: 1.1 for product_id in kept_ids},
        wtp_spread_fraction=0.25,
    )
    return baseline_scenario.with_overrides(
        products=kept_products,
        customer_types=[customer_type],
        type_share={day: {"everyone": 1.0} for day in DAYS_OF_WEEK},
        bake_schedule=[batch for batch in baseline_scenario.bake_schedule if batch.product_id in kept_ids],
        bake_quantities={
            day: {product_id: quantity for product_id, quantity in quantities.items() if product_id in kept_ids}
            for day, quantities in baseline_scenario.bake_quantities.items()
        },
        carryover_enabled=False,
        n_history_days=14,
        n_test_days=0,
    )


def build_price_aware_scenario(baseline: Scenario) -> Scenario:
    """One customer type with a spread fraction, varied appeals, sourdough sold day-old (carryover on)."""
    appeals = {"croissant": 1.0, "cookie": 1.3, "sourdough": 0.8, "baguette": 1.1}
    products = [dataclasses.replace(product, appeal=appeals[product.product_id]) for product in baseline.products]
    customer_type = dataclasses.replace(
        baseline.customer_types[1],
        type_id="everyone",
        wtp_multiplier={product.product_id: 1.1 for product in products},
        wtp_spread_fraction=0.25,
    )
    return baseline.with_overrides(
        products=products,
        customer_types=[customer_type],
        type_share={day: {"everyone": 1.0} for day in DAYS_OF_WEEK},
        carryover_enabled=True,
        n_history_days=40,
        n_test_days=0,
    )


@pytest.fixture
def price_aware_scenario(baseline_scenario: Scenario) -> Scenario:
    return build_price_aware_scenario(baseline_scenario)
