"""Policy evaluation runs every entry on identical customers and reports comparable per-day numbers."""

import pytest

from bakery_sim.config import TgtgSettings
from bakery_sim.evaluate import compare_policies, evaluate_policy, scenario_variant
from bakery_sim.example_policies import HistoricalProduction, MyopicMnlPolicy
from bakery_sim.interfaces import PricingContext
from bakery_sim.pricing import FixedPricePolicy, HistoricalPricingPolicy


def test_compare_policies_has_one_row_per_entry(small_scenario):
    entries = {
        "fixed": (FixedPricePolicy(), None),
        "historical": (HistoricalPricingPolicy(small_scenario), HistoricalProduction(small_scenario)),
    }
    table = compare_policies(small_scenario, entries)
    assert table["entry"].tolist() == ["fixed", "historical"]
    assert table["pricing"].tolist() == ["fixed_price", "historical"]
    assert (table["sell_through_mean"].between(0, 1)).all()
    assert (table["donated_units_mean"] >= 0).all()
    assert (table["profit_std"] == 0).all()  # one seed


def test_identical_entries_give_identical_results_and_seeds_add_spread(small_scenario):
    entries = {"first": (FixedPricePolicy(), None), "second": (FixedPricePolicy(), None)}
    table, per_seed = compare_policies(small_scenario, entries, seeds=[1, 2, 3], return_per_seed=True)
    assert table.loc[0, "profit_mean"] == table.loc[1, "profit_mean"]
    assert len(per_seed) == 6 and set(per_seed["seed"]) == {1, 2, 3}
    assert table.loc[0, "profit_std"] > 0
    assert per_seed.groupby("seed")["profit"].nunique().eq(1).all()


def test_evaluation_is_deterministic_and_reports_profit_identity(small_scenario):
    first = evaluate_policy(small_scenario, FixedPricePolicy())
    assert first == evaluate_policy(small_scenario, FixedPricePolicy())
    assert first["profit"] == pytest.approx(first["revenue"] + first["tgtg_revenue"] - first["bake_cost"])


def test_scenario_variant_scales_traffic_and_bag_capacity(small_scenario):
    with_bags = small_scenario.with_overrides(tgtg=TgtgSettings(bag_capacity=5, bag_retail_value=10.0, bag_price=3.0))
    variant = scenario_variant(with_bags, demand_scale=1.5, bag_capacity=2, seed=9)
    assert variant.daily_customers["Mon"] == pytest.approx(1.5 * with_bags.daily_customers["Mon"])
    assert variant.tgtg.bag_capacity == 2 and variant.tgtg.bag_price == 3.0 and variant.seed == 9
    with pytest.raises(ValueError):
        scenario_variant(small_scenario, bag_capacity=2)


def test_myopic_policy_prices_every_stocked_option_on_the_ladder(baseline_scenario):
    inventory = {option: 5 for option in baseline_scenario.option_keys()}
    context = PricingContext(baseline_scenario, day_index=60, day_of_week="Mon", hour=12, inventory=inventory)
    decisions = MyopicMnlPolicy().prices(context)
    assert set(decisions) == set(inventory)
    assert all(decision.level in baseline_scenario.price_ladder for decision in decisions.values())


def test_myopic_policy_skips_sold_out_items(baseline_scenario):
    inventory = {option: 0 for option in baseline_scenario.option_keys()} | {("croissant", 0): 3}
    context = PricingContext(baseline_scenario, day_index=60, day_of_week="Sat", hour=9, inventory=inventory)
    assert set(MyopicMnlPolicy().prices(context)) == {("croissant", 0)}


@pytest.mark.slow
def test_myopic_policy_runs_on_full_test_days(baseline_scenario):
    assert evaluate_policy(baseline_scenario, MyopicMnlPolicy())["profit"] > 0


def test_paired_gain_vs_baseline_is_zero_for_identical_policies(small_scenario):
    from bakery_sim.evaluate import compare_policies
    from bakery_sim.pricing import FixedPricePolicy

    entries = {"first": (FixedPricePolicy(), None), "copy": (FixedPricePolicy(), None)}
    summary = compare_policies(small_scenario, entries, seeds=[1, 2], baseline="first")
    assert summary["profit_gain_vs_baseline_mean"].abs().max() == 0
    assert summary["profit_gain_vs_baseline_std"].abs().max() == 0
