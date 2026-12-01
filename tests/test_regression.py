"""
Regression guard: the original 4-item baseline must reproduce exactly the numbers it gave
before the Acme / TGTG / production changes. If this fails, a change altered old behavior.
"""

import hashlib
import json
from pathlib import Path

from bakery_sim.config import load_scenario
from bakery_sim.pricing import HistoricalPricingPolicy
from bakery_sim.simulator import simulate

GOLDEN_PATH = Path(__file__).parent / "golden" / "baseline_history_14_days.json"
INVENTORY_COLUMNS = [
    "day_index",
    "product_id",
    "age",
    "start_units",
    "baked_units",
    "sold_units",
    "carried_over_units",
    "wasted_units",
]
CHOICE_COLUMNS = ["day_index", "visit_id", "pick_number", "chosen_product_id", "chosen_age", "price_paid"]


def test_baseline_history_is_unchanged():
    scenario = load_scenario("configs/baseline.json")
    dataset = simulate(scenario, HistoricalPricingPolicy(scenario), list(range(14)), "history")
    golden = json.loads(GOLDEN_PATH.read_text())
    inventory_csv = dataset.inventory[INVENTORY_COLUMNS].to_csv(index=False)
    choices_csv = dataset.choices[CHOICE_COLUMNS].to_csv(index=False, float_format="%.4f")
    assert hashlib.sha256(inventory_csv.encode()).hexdigest() == golden["inventory_sha256"]
    assert hashlib.sha256(choices_csv.encode()).hexdigest() == golden["choices_sha256"]
    assert round(float(dataset.choices["price_paid"].sum()), 2) == golden["revenue"]
