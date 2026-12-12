"""Stage 1 production policies, weekday menus and leftover accounting (no Too Good To Go)."""

import inspect
import json
from dataclasses import fields, replace
from pathlib import Path

import pytest

from bakery_sim import config, dataset, interfaces, simulator
from bakery_sim.config import Scenario, validate_scenario
from bakery_sim.evaluate import salvage_values, unit_costs
from bakery_sim.example_policies import HistoricalProduction
from bakery_sim.pricing import FixedPricePolicy
from bakery_sim.simulator import simulate, simulate_test


class FixedQuantityProduction:
    """Test policy: bakes the same given quantities every day."""

    def __init__(self, quantities: dict, name: str = "fixed_quantities") -> None:
        self.quantities = quantities
        self.name = name

    def bake_quantities(self, context) -> dict:
        return dict(self.quantities)


def overbake(scenario, factor=3) -> FixedQuantityProduction:
    return FixedQuantityProduction(
        {product_id: factor * units for product_id, units in scenario.bake_quantities["Mon"].items()}
    )


def test_default_production_matches_historical_production(small_scenario):
    default_run = simulate_test(small_scenario, FixedPricePolicy())
    explicit_run = simulate_test(small_scenario, FixedPricePolicy(), HistoricalProduction(small_scenario))
    assert default_run.inventory["baked_units"].sum() == explicit_run.inventory["baked_units"].sum()
    assert default_run.choices["price_paid"].sum() > 0


@pytest.mark.parametrize(
    "quantities, message",
    [
        ({"croissant": -1}, "non-negative integer"),
        ({"croissant": 2.5}, "non-negative integer"),
        ({"not_a_product": 3}, "unknown product"),
    ],
)
def test_invalid_production_raises_value_error_naming_policy(small_scenario, quantities, message):
    policy = FixedQuantityProduction(quantities, name="bad_bakery")
    with pytest.raises(ValueError, match=f"bad_bakery.*{message}"):
        simulate_test(small_scenario, FixedPricePolicy(), policy)


def test_baking_an_off_menu_item_raises(small_scenario):
    products = [
        replace(product, available_days=["Mon"]) if product.product_id == "cookie" else product
        for product in small_scenario.products
    ]
    scenario = small_scenario.with_overrides(products=products)
    policy = FixedQuantityProduction({"cookie": 5}, name="greedy_bakery")
    with pytest.raises(ValueError, match="greedy_bakery.*cookie.*not on the menu"):
        simulate_test(scenario, FixedPricePolicy(), policy)


def test_missing_products_bake_zero(small_scenario):
    run = simulate_test(small_scenario, FixedPricePolicy(), FixedQuantityProduction({"croissant": 7}))
    baked = run.inventory.groupby("product_id")["baked_units"].sum()
    assert baked["croissant"] == 7 * small_scenario.n_test_days
    assert baked.drop("croissant").sum() == 0


def test_off_menu_items_never_appear_as_options(small_scenario):
    products = [
        replace(product, available_days=["Sat", "Sun"]) if product.product_id == "cookie" else product
        for product in small_scenario.products
    ]
    weekday_bake_quantities = {
        day: {**quantities, "cookie": quantities["cookie"] if day in ["Sat", "Sun"] else 0}
        for day, quantities in small_scenario.bake_quantities.items()
    }
    scenario = small_scenario.with_overrides(
        products=products, bake_quantities=weekday_bake_quantities, carryover_enabled=False
    )
    validate_scenario(scenario)
    weekday_production = FixedQuantityProduction({"croissant": 50, "sourdough": 50})
    for production_policy in [None, weekday_production]:
        for unlimited_inventory in [False, True]:
            run = simulate(
                scenario,
                FixedPricePolicy(),
                list(range(scenario.n_history_days, scenario.n_days)),
                "test",
                unlimited_inventory=unlimited_inventory,
                production_policy=production_policy,
            )
            off_menu_days = run.days[~run.days["day_of_week"].isin(["Sat", "Sun"])]["day_index"]
            assert len(off_menu_days) > 0
            off_menu_options = run.choices[run.choices["day_index"].isin(off_menu_days)]["options"]
            assert len(off_menu_options) > 0
            assert not off_menu_options.str.contains("cookie").any()


def test_tgtg_is_removed_everywhere():
    assert not hasattr(config, "TgtgSettings")
    assert not hasattr(simulator, "fill_tgtg_bags")
    assert "tgtg" not in {field.name for field in fields(Scenario)}
    assert "tgtg_bags" not in interfaces.TABLE_COLUMNS["days"]
    assert not {"tgtg_units", "donated_units"} & set(interfaces.TABLE_COLUMNS["inventory"])
    daily_summary_arguments = list(inspect.signature(dataset.Dataset.daily_summary).parameters)
    assert daily_summary_arguments == ["self", "unit_costs", "salvage_values"]


@pytest.mark.parametrize("config_name", ["acme.json", "acme_inputs.json"])
def test_config_files_have_no_tgtg_key(config_name):
    config_path = Path(__file__).resolve().parents[1] / "configs" / config_name
    assert "tgtg" not in json.loads(config_path.read_text())


def test_leftovers_are_wasted_and_valued_by_salvage_fraction(small_scenario):
    run = simulate_test(small_scenario, FixedPricePolicy(), overbake(small_scenario))
    assert run.inventory["wasted_units"].sum() > 0
    summary = run.daily_summary(unit_costs(small_scenario), salvage_values(small_scenario))
    expected = (summary["wasted_units"] * summary["product_id"].map(salvage_values(small_scenario))).sum()
    assert summary["salvage_revenue"].sum() == pytest.approx(expected)
    assert "tgtg_units" not in summary.columns and "donated_units" not in summary.columns


class RawFloatPricing:
    """Test policy: returns floats instead of PriceDecisions."""

    name = "raw_float"

    def prices(self, context) -> dict:
        return {option: 5.0 for option, units in context.inventory.items() if units > 0}


class HandBuiltPricing:
    """Test policy: hand-built PriceDecision whose price does not match its level."""

    name = "hand_built"

    def prices(self, context) -> dict:
        from bakery_sim.interfaces import PriceDecision

        return {
            option: PriceDecision(price=0.01, level=1.0, reason="policy")
            for option, units in context.inventory.items()
            if units > 0
        }


class ListProduction:
    """Test policy: returns a list instead of a dict."""

    name = "list_production"

    def bake_quantities(self, context) -> list:
        return [1, 2, 3]


@pytest.mark.parametrize("policy, message", [(RawFloatPricing(), "ladder_price"), (HandBuiltPricing(), "means")])
def test_malformed_prices_name_the_fix(small_scenario, policy, message):
    with pytest.raises(ValueError, match=message):
        simulate_test(small_scenario, policy)


def test_bake_quantities_must_be_a_dict(small_scenario):
    with pytest.raises(ValueError, match="must return a dict"):
        simulate_test(small_scenario, FixedPricePolicy(), ListProduction())
