"""Newsvendor production and estimated-MNL pricing."""

from bakery_sim.example_policies import (
    EstimatedMnlPricing,
    HistoricalProduction,
    NewsvendorProduction,
    expected_arrivals_from_history,
)
from bakery_sim.interfaces import PricingContext, ProductionContext
from bakery_sim.simulator import simulate_history


def morning_context(scenario, day_of_week: str) -> ProductionContext:
    product_ids = [product.product_id for product in scenario.products if day_of_week in product.available_days]
    return ProductionContext(scenario, day_index=0, day_of_week=day_of_week, available_product_ids=product_ids)


def test_historical_production_bakes_scenario_quantities(small_scenario):
    context = morning_context(small_scenario, "Tue")
    assert HistoricalProduction(small_scenario).bake_quantities(context) == small_scenario.bake_quantities["Tue"]


def test_newsvendor_bakes_more_at_a_higher_critical_ratio(small_scenario):
    scenario = small_scenario.with_overrides(n_history_days=35)  # five of each weekday
    history = simulate_history(scenario).view("register")
    context = morning_context(scenario, "Sat")
    low = NewsvendorProduction(scenario, history, critical_ratio=0.2).bake_quantities(context)
    high = NewsvendorProduction(scenario, history, critical_ratio=0.95).bake_quantities(context)
    assert all(high[product_id] >= low[product_id] for product_id in low)
    assert sum(high.values()) > sum(low.values())
    assert all(isinstance(units, int) for units in high.values())


def test_newsvendor_default_ratio_and_unknown_history(small_scenario):
    history = simulate_history(small_scenario).view("register")
    policy = NewsvendorProduction(small_scenario, history)
    assert set(policy.bake_quantities(morning_context(small_scenario, "Mon"))) == {
        product.product_id for product in small_scenario.products
    }
    empty_history = history.__class__(
        scenario_id=history.scenario_id,
        days=history.days.iloc[0:0],
        prices=history.prices,
        choices=history.choices.iloc[0:0],
        inventory=history.inventory.iloc[0:0],
    )
    no_history_quantities = NewsvendorProduction(small_scenario, empty_history).bake_quantities(
        morning_context(small_scenario, "Mon")
    )
    assert sum(no_history_quantities.values()) == 0


def test_expected_arrivals_from_history_covers_open_weekday_hours(small_scenario):
    history = simulate_history(small_scenario).view("door_counter")
    arrivals = expected_arrivals_from_history(history)
    assert all(value >= 0 for value in arrivals.values())
    assert {hour for _, hour in arrivals} <= set(small_scenario.open_hours)
    assert {day for day, _ in arrivals} == {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}


def test_estimated_mnl_pricing_returns_ladder_prices_for_every_stocked_item(baseline_scenario):
    arrivals = {("Mon", hour): 12.0 for hour in baseline_scenario.open_hours}
    policy = EstimatedMnlPricing(baseline_scenario, value_scale=1.2, spread_fraction=0.25, expected_arrivals=arrivals)
    inventory = {option: 4 for option in baseline_scenario.option_keys()} | {("croissant", 0): 0}
    context = PricingContext(baseline_scenario, day_index=60, day_of_week="Mon", hour=9, inventory=inventory)
    decisions = policy.prices(context)
    assert set(decisions) == {option for option, units in inventory.items() if units > 0}
    assert all(decision.level in baseline_scenario.price_ladder for decision in decisions.values())
    assert all(decision.price > 0 for decision in decisions.values())
