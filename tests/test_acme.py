"""The Acme scenario inputs come straight from the CSV and the baseline inputs, and validate."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bakery_sim.acme import (
    DEFAULT_POPULARITY_RATIO,
    DEFAULT_SPREAD_FRACTION,
    DEFAULT_VALUE_SCALE,
    UNIT_COST_SHARE,
    acme_menu_table,
    build_acme_inputs,
    draw_appeals,
    load_acme_products,
)
from bakery_sim.config import scenario_from_dict, validate_scenario

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "docs" / "data" / "acme_products_enriched.csv"
BASELINE_INPUTS_PATH = ROOT / "configs" / "baseline_inputs.json"
ACME_INPUTS_PATH = ROOT / "configs" / "acme_inputs.json"


@pytest.fixture
def acme_products():
    return load_acme_products(CSV_PATH)


def test_product_count_and_unique_ids(acme_products):
    product_ids = [product.product_id for product in acme_products]
    assert len(acme_products) == 41
    assert len(set(product_ids)) == len(product_ids)


def test_prices_match_csv_and_are_positive(acme_products):
    csv_table = pd.read_csv(CSV_PATH, encoding="utf-8-sig").set_index("Product")
    for product in acme_products:
        assert product.base_price > 0
        assert product.base_price == pytest.approx(csv_table.loc[product.name, "Reference_Price_USD"])


def test_unit_cost_is_thirty_percent(acme_products):
    for product in acme_products:
        assert product.unit_cost == pytest.approx(UNIT_COST_SHARE * product.base_price, abs=0.005)


def test_no_order_only_rows(acme_products):
    csv_table = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    order_only_names = set(csv_table.loc[csv_table["PM_Order_Only"] == 1, "Product"])
    assert order_only_names.isdisjoint({product.name for product in acme_products})


def test_challah_is_friday_to_sunday_only(acme_products):
    plain_challah = next(product for product in acme_products if product.product_id == "challah-plain")
    assert plain_challah.available_days == ["Fri", "Sat", "Sun"]


def test_menu_table_lists_every_product(acme_products):
    menu_table = acme_menu_table(CSV_PATH)
    assert list(menu_table["product_id"]) == [product.product_id for product in acme_products]


def test_built_config_validates():
    scenario = scenario_from_dict(build_acme_inputs(CSV_PATH, BASELINE_INPUTS_PATH))
    validate_scenario(scenario)
    assert scenario.scenario_id == "acme"
    assert scenario.targets["items_per_purchase"] == [1.5, 2.6]
    assert "max_item_revenue_share" not in scenario.targets


def test_building_twice_is_identical():
    assert build_acme_inputs(CSV_PATH, BASELINE_INPUTS_PATH) == build_acme_inputs(CSV_PATH, BASELINE_INPUTS_PATH)


def test_committed_config_matches_fresh_build():
    committed = json.loads(ACME_INPUTS_PATH.read_text())
    assert committed == json.loads(json.dumps(build_acme_inputs(CSV_PATH, BASELINE_INPUTS_PATH)))


PRODUCT_IDS = [f"item-{index}" for index in range(41)]
APPEAL_SETTINGS = {
    "popularity_ratio": DEFAULT_POPULARITY_RATIO,
    "value_scale": DEFAULT_VALUE_SCALE,
    "spread_fraction": DEFAULT_SPREAD_FRACTION,
}


@pytest.fixture
def built_inputs():
    return build_acme_inputs(CSV_PATH, BASELINE_INPUTS_PATH)


def test_shelf_lives_match_csv(acme_products):
    csv_table = pd.read_csv(CSV_PATH, encoding="utf-8-sig").set_index("Product")
    for product in acme_products:
        assert product.shelf_life_days == int(csv_table.loc[product.name, "Perishability_Days"])
    shelf_lives = [product.shelf_life_days for product in acme_products]
    assert (shelf_lives.count(1), shelf_lives.count(2), shelf_lives.count(3)) == (27, 13, 1)


def test_only_the_three_day_item_reaches_age_two(acme_products):
    max_ages = {product.name: product.shelf_life_days - 1 for product in acme_products}
    assert [name for name, max_age in max_ages.items() if max_age == 2] == ["Hella Wet Seeded Levain"]


def test_carryover_on_and_waste_earns_nothing(built_inputs):
    assert built_inputs["carryover_enabled"] is True
    assert built_inputs["salvage_fraction"] == 0.0
    assert "tgtg" not in built_inputs


def test_price_ladder_and_walk_in_day_old_share(built_inputs):
    assert built_inputs["price_ladder"] == [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    assert built_inputs["customer_types"][0]["day_old_value_share"] == 0.65


def test_every_historical_level_is_on_the_ladder(built_inputs):
    history = built_inputs["historical_pricing"]
    levels = [history["day_old_level"], history["end_of_day_level"], *history["daily_deal_levels"]]
    for level in levels:
        assert any(abs(level - ladder_level) < 1e-9 for ladder_level in built_inputs["price_ladder"])
    assert history["promo_days_of_week"] == []
    assert history["menu_increase_fraction"] == 0.0
    assert history["daily_deal_item_count"] == 5


def test_appeals_are_deterministic_for_a_seed():
    first = draw_appeals(PRODUCT_IDS, popularity_seed=145, **APPEAL_SETTINGS)
    second = draw_appeals(PRODUCT_IDS, popularity_seed=145, **APPEAL_SETTINGS)
    other_seed = draw_appeals(PRODUCT_IDS, popularity_seed=146, **APPEAL_SETTINGS)
    assert first == second
    assert first != other_seed
    assert list(first) == PRODUCT_IDS


def test_appeal_attraction_ratio_matches_target():
    appeals = draw_appeals(PRODUCT_IDS, popularity_seed=145, **APPEAL_SETTINGS)
    utilities = [
        (APPEAL_SETTINGS["value_scale"] * appeal - 1.0) / APPEAL_SETTINGS["spread_fraction"]
        for appeal in appeals.values()
    ]
    attraction_ratio = np.exp(np.quantile(utilities, 0.9) - np.quantile(utilities, 0.1))
    assert attraction_ratio == pytest.approx(APPEAL_SETTINGS["popularity_ratio"], abs=1e-9)


def test_nonpositive_appeal_raises():
    with pytest.raises(ValueError):
        draw_appeals(PRODUCT_IDS, popularity_seed=145, popularity_ratio=1000.0, value_scale=0.6, spread_fraction=0.2)


def test_built_products_carry_the_drawn_appeals(built_inputs):
    product_ids = [product["product_id"] for product in built_inputs["products"]]
    expected = draw_appeals(product_ids, popularity_seed=145, **APPEAL_SETTINGS)
    assert {product["product_id"]: product["appeal"] for product in built_inputs["products"]} == expected
