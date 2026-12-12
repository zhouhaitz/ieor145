"""
Checks on the calibrated Acme scenario (configs/acme.json): popularity spread, report card, and that the
price-aware MNL can be learned from its door-counter history.
"""

import numpy as np
import pytest

from bakery_sim.acme import DEFAULT_POPULARITY_RATIO, DEFAULT_SPREAD_FRACTION, DEFAULT_VALUE_SCALE
from bakery_sim.config import load_scenario
from bakery_sim.estimate import fit_price_aware_mnl, true_price_aware_parameters
from bakery_sim.pricing import FixedPricePolicy
from bakery_sim.report_card import report_card
from bakery_sim.simulator import simulate, simulate_history


@pytest.fixture(scope="module")
def acme_scenario():
    return load_scenario("configs/acme.json")


def test_calibrated_scales_match_the_popularity_draw_inputs(acme_scenario):
    walk_in = acme_scenario.customer_types[0]
    assert set(walk_in.wtp_multiplier.values()) == {DEFAULT_VALUE_SCALE}
    assert walk_in.wtp_spread_fraction == DEFAULT_SPREAD_FRACTION


def test_popularity_spread_at_menu_price_is_between_three_and_four(acme_scenario):
    dataset = simulate(
        scenario=acme_scenario,
        policy=FixedPricePolicy(fresh_level=1.0),
        day_indices=list(range(28)),
        split="history",
        unlimited_inventory=True,
    )
    fresh_on_menu = dataset.inventory[(dataset.inventory["age"] == 0) & (dataset.inventory["baked_units"] > 0)]
    units_per_menu_day = fresh_on_menu.groupby("product_id")["sold_units"].mean()  # challahs sell Fri-Sun only
    spread = np.quantile(units_per_menu_day, 0.9) / np.quantile(units_per_menu_day, 0.1)
    assert DEFAULT_POPULARITY_RATIO == 3.5
    assert 3.0 <= spread <= 4.0


@pytest.mark.slow
def test_report_card_passes_on_history(acme_scenario):
    card = report_card(simulate_history(acme_scenario), acme_scenario)
    assert card["passed"].all()


@pytest.mark.slow
def test_price_aware_mnl_is_recovered_from_door_counter_history(acme_scenario):
    choices = simulate_history(acme_scenario).view("door_counter").choices
    fitted = fit_price_aware_mnl(choices, acme_scenario)
    truth = true_price_aware_parameters(acme_scenario)
    assert abs(fitted.alpha - truth.alpha) / truth.alpha <= 0.05
    chosen_counts = choices.groupby(["chosen_product_id", "chosen_age"]).size()
    well_observed = [option for option, count in chosen_counts.items() if count >= 300 and option in truth.mu]
    worst_error = max(abs(fitted.mu[option] - truth.mu[option]) for option in well_observed)
    assert worst_error <= 0.2
