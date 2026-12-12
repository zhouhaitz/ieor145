"""Policy evaluation runs every entry on identical customers and reports comparable per-day numbers."""

import pandas as pd
import pytest

from bakery_sim.dataset import Dataset
from bakery_sim.evaluate import (
    DEFAULT_TEST_SEEDS,
    compare_policies,
    evaluate_policy,
    popular_items,
    scenario_variant,
)
from bakery_sim.example_policies import HistoricalProduction, MyopicMnlPolicy
from bakery_sim.interfaces import PricingContext
from bakery_sim.pricing import FixedPricePolicy, HistoricalPricingPolicy
from bakery_sim.simulator import simulate_test


def test_compare_policies_has_one_row_per_entry(small_scenario):
    entries = {
        "fixed": (FixedPricePolicy(), None),
        "historical": (HistoricalPricingPolicy(small_scenario), HistoricalProduction(small_scenario)),
    }
    table = compare_policies(small_scenario, entries, seeds=[1])
    assert table["entry"].tolist() == ["fixed", "historical"]
    assert table["pricing"].tolist() == ["fixed_price", "historical"]
    assert (table["sell_through_mean"].between(0, 1)).all()
    assert (table["waste_units_mean"] >= 0).all()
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
    assert first["profit"] == pytest.approx(first["revenue"] + first["salvage_revenue"] - first["bake_cost"])


def test_evaluate_policy_reports_the_scoring_metrics(small_scenario):
    result = evaluate_policy(small_scenario, FixedPricePolicy())
    expected_keys = {
        "pricing",
        "production",
        "revenue",
        "bake_cost",
        "salvage_revenue",
        "profit",
        "units_baked",
        "units_sold",
        "waste_units",
        "sell_through",
        "average_price_paid",
    }
    assert expected_keys <= set(result)
    assert not {"tgtg_revenue", "tgtg_units", "donated_units"} & set(result)
    assert 0 < result["sell_through"] <= 1


def test_salvage_revenue_is_zero_without_salvage(small_scenario):
    no_salvage = small_scenario.with_overrides(salvage_fraction=0.0)
    result = evaluate_policy(no_salvage, FixedPricePolicy())
    assert result["salvage_revenue"] == 0
    assert result["profit"] == pytest.approx(result["revenue"] - result["bake_cost"])


def test_sell_through_counts_carried_in_units_in_the_denominator(small_scenario):
    result = evaluate_policy(small_scenario, FixedPricePolicy())
    test_run = simulate_test(small_scenario, FixedPricePolicy())
    day_count = test_run.days["day_index"].nunique()
    carried_in_per_day = test_run.inventory["start_units"].sum() / day_count
    assert carried_in_per_day > 0
    expected = result["units_sold"] / (result["units_baked"] + carried_in_per_day)
    assert result["sell_through"] == pytest.approx(expected)


def test_default_test_seeds_are_used_when_seeds_is_none(small_scenario):
    assert DEFAULT_TEST_SEEDS == [1, 2, 3, 4, 5]
    _, per_seed = compare_policies(small_scenario, {"fixed": (FixedPricePolicy(), None)}, return_per_seed=True)
    assert per_seed["seed"].tolist() == DEFAULT_TEST_SEEDS


def test_scenario_variant_scales_traffic_and_day_old_value_share(small_scenario):
    variant = scenario_variant(small_scenario, demand_scale=1.5, day_old_value_share=0.8, seed=9)
    assert variant.daily_customers["Mon"] == pytest.approx(1.5 * small_scenario.daily_customers["Mon"])
    assert {customer_type.day_old_value_share for customer_type in variant.customer_types} == {0.8}
    assert variant.seed == 9
    untouched = scenario_variant(small_scenario)
    assert untouched.customer_types == small_scenario.customer_types


def test_scenario_variant_no_longer_takes_bag_capacity(small_scenario):
    with pytest.raises(TypeError):
        scenario_variant(small_scenario, bag_capacity=2)


def register_history_with_fresh_sales(units_sold_by_product: dict[str, list[int]]) -> Dataset:
    rows = []
    for product_id, daily_units in units_sold_by_product.items():
        for day_index, units in enumerate(daily_units):
            rows.append((day_index, product_id, 0, 0, 10, units, 0, 10 - units))
            rows.append((day_index, product_id, 1, 0, 0, 999, 0, 0))  # day-old sales must not count
    columns = [
        "day_index",
        "product_id",
        "age",
        "start_units",
        "baked_units",
        "sold_units",
        "carried_over_units",
        "wasted_units",
    ]
    empty = pd.DataFrame()
    return Dataset("hand_made", days=empty, prices=empty, choices=empty, inventory=pd.DataFrame(rows, columns=columns))


def test_popular_items_returns_top_quartile_ordered_by_fresh_sales():
    history = register_history_with_fresh_sales({f"item{rank}": [rank, rank] for rank in range(1, 9)})
    assert popular_items(history) == ["item8", "item7"]


def test_popular_items_quantile_controls_the_cutoff_and_includes_ties():
    history = register_history_with_fresh_sales({"a": [4, 4], "b": [4, 4], "c": [1, 1], "d": [2, 2]})
    assert popular_items(history, quantile=0.5) == ["a", "b"]
    assert popular_items(history, quantile=0.0) == ["a", "b", "d", "c"]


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
