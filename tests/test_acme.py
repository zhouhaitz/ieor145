"""The Acme scenario inputs come straight from the CSV and the baseline inputs, and validate."""

import json
from pathlib import Path

import pandas as pd
import pytest

from bakery_sim.acme import UNIT_COST_SHARE, acme_menu_table, build_acme_inputs, load_acme_products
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
