"""run_summary turns one simulated run into four tidy tables whose totals agree with evaluate_policy."""

import pandas as pd
import pytest

from bakery_sim.evaluate import evaluate_policy, run_summary, save_run_summary
from bakery_sim.interfaces import NO_PURCHASE
from bakery_sim.pricing import FixedPricePolicy
from bakery_sim.simulator import simulate_test


@pytest.fixture
def test_run(small_scenario):
    return simulate_test(small_scenario, FixedPricePolicy())


@pytest.fixture
def summary(test_run, small_scenario):
    return run_summary(test_run, small_scenario)


def test_summary_has_the_four_tables_with_documented_columns(summary):
    assert set(summary) == {"purchases", "sales_by_hour", "inventory", "daily_totals"}
    assert list(summary["purchases"].columns) == [
        "day_index",
        "day_of_week",
        "hour",
        "product_id",
        "age",
        "price_paid",
        "level",
    ]
    assert list(summary["sales_by_hour"].columns) == [
        "day_index",
        "hour",
        "product_id",
        "age",
        "units_sold",
        "revenue",
        "average_price",
    ]
    assert list(summary["inventory"].columns) == [
        "day_index",
        "product_id",
        "age",
        "start_units",
        "baked_units",
        "sold_units",
        "carried_over_units",
        "wasted_units",
        "sell_through",
    ]
    assert list(summary["daily_totals"].columns) == [
        "day_index",
        "revenue",
        "units_sold",
        "units_baked",
        "waste_units",
        "bake_cost",
        "salvage_revenue",
        "profit",
        "sell_through",
    ]


def test_purchases_has_one_row_per_unit_sold_with_its_ladder_level(summary, test_run, small_scenario):
    purchases = summary["purchases"]
    sold = test_run.choices[test_run.choices["chosen_product_id"] != NO_PURCHASE]
    assert len(purchases) == len(sold)
    assert purchases["price_paid"].sum() == pytest.approx(sold["price_paid"].sum())
    assert purchases["level"].isin(small_scenario.price_ladder).all()
    assert purchases["day_of_week"].isin(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]).all()


def test_sales_by_hour_adds_up_to_purchases(summary):
    by_hour = summary["sales_by_hour"]
    purchases = summary["purchases"]
    assert by_hour["units_sold"].sum() == len(purchases)
    assert by_hour["revenue"].sum() == pytest.approx(purchases["price_paid"].sum())
    assert by_hour["average_price"].tolist() == pytest.approx((by_hour["revenue"] / by_hour["units_sold"]).tolist())


def test_inventory_sell_through_uses_start_plus_baked_units(summary):
    inventory = summary["inventory"]
    stocked = inventory[inventory["start_units"] + inventory["baked_units"] > 0]
    expected = stocked["sold_units"] / (stocked["start_units"] + stocked["baked_units"])
    assert stocked["sell_through"].tolist() == pytest.approx(expected.tolist())


def test_daily_totals_match_the_inventory_and_purchases(summary):
    totals = summary["daily_totals"].set_index("day_index")
    inventory_by_day = summary["inventory"].groupby("day_index")[["baked_units", "sold_units", "wasted_units"]].sum()
    assert totals["units_baked"].tolist() == inventory_by_day["baked_units"].tolist()
    assert totals["units_sold"].tolist() == inventory_by_day["sold_units"].tolist()
    assert totals["waste_units"].tolist() == inventory_by_day["wasted_units"].tolist()
    revenue_by_day = summary["purchases"].groupby("day_index")["price_paid"].sum()
    assert totals["revenue"].tolist() == pytest.approx(revenue_by_day.tolist())
    profit = totals["revenue"] + totals["salvage_revenue"] - totals["bake_cost"]
    assert totals["profit"].tolist() == pytest.approx(profit.tolist())


def test_daily_totals_averaged_equal_evaluate_policy(summary, small_scenario):
    evaluated = evaluate_policy(small_scenario, FixedPricePolicy())
    totals = summary["daily_totals"]
    for column, metric in [
        ("revenue", "revenue"),
        ("units_sold", "units_sold"),
        ("units_baked", "units_baked"),
        ("waste_units", "waste_units"),
        ("bake_cost", "bake_cost"),
        ("salvage_revenue", "salvage_revenue"),
        ("profit", "profit"),
    ]:
        assert totals[column].mean() == pytest.approx(evaluated[metric]), column
    assert summary["purchases"]["price_paid"].mean() == pytest.approx(evaluated["average_price_paid"])


def test_save_run_summary_writes_one_csv_per_table(summary, tmp_path):
    save_run_summary(summary, tmp_path / "run")
    for table_name, table in summary.items():
        saved = pd.read_csv(tmp_path / "run" / f"{table_name}.csv")
        assert list(saved.columns) == list(table.columns)
        assert len(saved) == len(table)


class PerCustomerAlternatingPricing:
    """Test policy: reprices before every customer, alternating menu price and 90% for fresh items."""

    name = "per_customer_alternating"
    reprice_every_customer = True

    def prices(self, context) -> dict:
        from bakery_sim.pricing import ladder_price

        fresh_level = 1.0 if context.customers_served_today % 2 == 0 else 0.9
        return {
            (product_id, age): ladder_price(
                context.scenario, product_id, context.day_index, fresh_level if age == 0 else 0.5
            )
            for (product_id, age), units in context.inventory.items()
            if units > 0
        }


def test_run_summary_counts_each_purchase_once_under_per_customer_repricing():
    from bakery_sim.config import load_scenario
    from bakery_sim.evaluate import run_summary
    from bakery_sim.simulator import simulate_test

    scenario = load_scenario("configs/acme.json").with_overrides(n_test_days=2)
    dataset = simulate_test(scenario, PerCustomerAlternatingPricing())
    purchases = run_summary(dataset, scenario)["purchases"]
    raw_purchases = dataset.choices[dataset.choices["chosen_product_id"] != "none"]
    assert len(purchases) == len(raw_purchases)
    assert purchases["price_paid"].sum() == pytest.approx(raw_purchases["price_paid"].sum())
    assert purchases["level"].notna().all()
    assert set(purchases.loc[purchases["age"] == 0, "level"].round(2)) <= {1.0, 0.9}
