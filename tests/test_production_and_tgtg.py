"""Stage 1 production policies, weekday menus and Too Good To Go bags."""

from dataclasses import replace

import pytest

from bakery_sim.config import TgtgSettings, validate_scenario
from bakery_sim.dataset import Dataset
from bakery_sim.evaluate import menu_prices, salvage_values, unit_costs
from bakery_sim.example_policies import HistoricalProduction
from bakery_sim.pricing import FixedPricePolicy
from bakery_sim.simulator import fill_tgtg_bags, simulate, simulate_test

BAG_SETTINGS = TgtgSettings(bag_capacity=3, bag_retail_value=12.0, bag_price=4.0)


class FixedQuantityProduction:
    """Test policy: bakes the same given quantities every day."""

    def __init__(self, quantities: dict, name: str = "fixed_quantities") -> None:
        self.quantities = quantities
        self.name = name

    def bake_quantities(self, context) -> dict:
        return dict(self.quantities)


@pytest.fixture
def tgtg_scenario(small_scenario):
    return small_scenario.with_overrides(tgtg=BAG_SETTINGS, carryover_enabled=False)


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


def test_fill_tgtg_bags_fills_most_valuable_first_and_donates_partial_bag(small_scenario):
    scenario = small_scenario.with_overrides(tgtg=TgtgSettings(bag_capacity=5, bag_retail_value=12.0, bag_price=4.0))
    leftovers = {("croissant", 0): 1, ("cookie", 0): 1, ("sourdough", 0): 2, ("baguette", 0): 1}
    bags, units_in_full_bags = fill_tgtg_bags(scenario, leftovers)
    # sourdough 7.0 + sourdough 7.0 = 14 >= 12 -> bag 1; baguette 4.5 + croissant 5.0 + cookie 3.5 = 13 -> bag 2
    assert bags == 2
    assert units_in_full_bags == {("croissant", 0): 1, ("cookie", 0): 1, ("sourdough", 0): 2, ("baguette", 0): 1}
    partial_bags, partial_units = fill_tgtg_bags(scenario, {("croissant", 0): 2, ("cookie", 0): 1})
    # 5.0 + 5.0 + 3.5 = 13.5 >= 12 is one bag; a lone leftover cookie would be a partial bag
    assert partial_bags == 1
    bags_with_extra, units_with_extra = fill_tgtg_bags(scenario, {("croissant", 0): 2, ("cookie", 0): 2})
    assert bags_with_extra == 1
    assert units_with_extra[("cookie", 0)] == 1  # the second cookie sits in a partly filled bag
    assert sum(units_with_extra.values()) == 3 and sum(partial_units.values()) == 3


def test_tgtg_accounting_in_a_simulation(tgtg_scenario):
    run = simulate_test(tgtg_scenario, FixedPricePolicy(), overbake(tgtg_scenario))
    inventory = run.inventory
    assert (run.days["tgtg_bags"] <= BAG_SETTINGS.bag_capacity).all()
    assert run.days["tgtg_bags"].sum() > 0
    assert (inventory["tgtg_units"] + inventory["donated_units"] == inventory["wasted_units"]).all()
    assert (inventory["donated_units"] >= 0).all()
    summary = run.daily_summary(
        unit_costs(tgtg_scenario),
        salvage_values(tgtg_scenario),
        tgtg=BAG_SETTINGS,
        menu_prices=menu_prices(tgtg_scenario),
    )
    bag_revenue_by_day = summary.groupby("day_index")["salvage_revenue"].sum()
    expected = run.days.set_index("day_index")["tgtg_bags"] * BAG_SETTINGS.bag_price
    assert bag_revenue_by_day.to_dict() == pytest.approx(expected.to_dict())


def test_units_in_full_bags_cover_the_bag_value(tgtg_scenario):
    run = simulate_test(tgtg_scenario, FixedPricePolicy(), overbake(tgtg_scenario))
    prices = menu_prices(tgtg_scenario)
    inventory = run.inventory.assign(menu_value=lambda table: table["tgtg_units"] * table["product_id"].map(prices))
    value_by_day = inventory.groupby("day_index")["menu_value"].sum()
    bags_by_day = run.days.set_index("day_index")["tgtg_bags"]
    assert (value_by_day >= bags_by_day * BAG_SETTINGS.bag_retail_value - 1e-9).all()


def test_zero_bag_capacity_donates_everything(tgtg_scenario):
    scenario = tgtg_scenario.with_overrides(tgtg=TgtgSettings(bag_capacity=0, bag_retail_value=12.0, bag_price=4.0))
    run = simulate_test(scenario, FixedPricePolicy(), overbake(scenario))
    assert run.days["tgtg_bags"].sum() == 0
    assert run.inventory["tgtg_units"].sum() == 0
    assert (run.inventory["donated_units"] == run.inventory["wasted_units"]).all()
    assert run.inventory["wasted_units"].sum() > 0


def test_without_tgtg_everything_is_donated_and_salvage_formula_is_used(small_scenario):
    run = simulate_test(small_scenario, FixedPricePolicy(), overbake(small_scenario))
    assert run.days["tgtg_bags"].sum() == 0
    assert (run.inventory["donated_units"] == run.inventory["wasted_units"]).all()
    summary = run.daily_summary(unit_costs(small_scenario), salvage_values(small_scenario))
    expected = (summary["wasted_units"] * summary["product_id"].map(salvage_values(small_scenario))).sum()
    assert summary["salvage_revenue"].sum() == pytest.approx(expected)


def test_daily_summary_requires_menu_prices_for_tgtg(tgtg_scenario):
    run: Dataset = simulate_test(tgtg_scenario, FixedPricePolicy(), overbake(tgtg_scenario))
    with pytest.raises(ValueError, match="menu_prices"):
        run.daily_summary(unit_costs(tgtg_scenario), salvage_values(tgtg_scenario), tgtg=BAG_SETTINGS)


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


def test_tgtg_fee_reduces_bakery_revenue_per_bag(tgtg_scenario):
    with_fee = tgtg_scenario.with_overrides(tgtg=replace(BAG_SETTINGS, bag_fee_share=0.25))
    run = simulate_test(with_fee, FixedPricePolicy(), overbake(with_fee))
    summary = run.daily_summary(
        unit_costs(with_fee), salvage_values(with_fee), tgtg=with_fee.tgtg, menu_prices=menu_prices(with_fee)
    )
    expected = run.days.set_index("day_index")["tgtg_bags"] * BAG_SETTINGS.bag_price * 0.75
    assert summary.groupby("day_index")["salvage_revenue"].sum().round(6).equals(expected.round(6))


def test_tgtg_fee_share_must_be_below_one(tgtg_scenario):
    with pytest.raises(ValueError, match="bag_fee_share"):
        validate_scenario(tgtg_scenario.with_overrides(tgtg=replace(BAG_SETTINGS, bag_fee_share=1.0)))
