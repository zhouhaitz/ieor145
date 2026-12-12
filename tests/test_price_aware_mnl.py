"""Price-aware MNL (Lecture 20): fit by maximum likelihood, choice probabilities, recovery of the true parameters."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from bakery_sim.choice import choice_probabilities
from bakery_sim.config import load_scenario
from bakery_sim.estimate import (
    PriceAwareMnl,
    build_price_aware_observations,
    fit_price_aware_mnl,
    price_aware_negative_log_likelihood,
    purchase_probabilities,
    true_price_aware_parameters,
)
from bakery_sim.interfaces import NO_PURCHASE
from bakery_sim.pricing import current_menu_price
from bakery_sim.simulator import simulate_history
from tests.conftest import BASELINE_PATH, build_price_aware_scenario

MAX_MU_ERROR = 0.15
MAX_ALPHA_RELATIVE_ERROR = 0.05
MIN_CHOSEN_COUNT = 300  # copies chosen less often than this are not held to the accuracy bound
SMOKE_DAYS = 12
SMOKE_ALPHA_RELATIVE_ERROR = 0.25


def door_counter_choices(scenario):
    return simulate_history(scenario).view("door_counter").choices


@pytest.fixture(scope="module")
def full_history():
    """Module-scoped so the slow test simulates once."""
    scenario = build_price_aware_scenario(load_scenario(BASELINE_PATH))
    return scenario, door_counter_choices(scenario)


def test_purchase_probabilities_sum_to_one_and_include_leaving():
    model = PriceAwareMnl(mu={("a", 0): 1.0, ("b", 0): 0.5, ("b", 1): -0.2}, alpha=2.0)
    probabilities = purchase_probabilities(model, {("a", 0): 0.8, ("b", 0): 1.0, ("b", 1): 0.55})
    assert set(probabilities) == {("a", 0), ("b", 0), ("b", 1), NO_PURCHASE}
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_purchase_probabilities_one_free_item_against_leaving_is_even_odds():
    model = PriceAwareMnl(mu={("a", 0): 0.0}, alpha=3.0)
    probabilities = purchase_probabilities(model, {("a", 0): 0.0})
    assert probabilities[("a", 0)] == pytest.approx(0.5)
    assert probabilities[NO_PURCHASE] == pytest.approx(0.5)


def test_purchase_probabilities_fall_when_price_level_rises():
    model = PriceAwareMnl(mu={("a", 0): 1.0}, alpha=2.0)
    cheap = purchase_probabilities(model, {("a", 0): 0.7})[("a", 0)]
    expensive = purchase_probabilities(model, {("a", 0): 1.0})[("a", 0)]
    assert cheap > expensive


def test_purchase_probabilities_with_nothing_offered_means_leaving():
    model = PriceAwareMnl(mu={("a", 0): 1.0}, alpha=2.0)
    assert purchase_probabilities(model, {}) == {NO_PURCHASE: 1.0}


def test_purchase_probabilities_reject_an_unknown_copy():
    model = PriceAwareMnl(mu={("a", 0): 1.0}, alpha=2.0)
    with pytest.raises(KeyError, match="never offered"):
        purchase_probabilities(model, {("zzz", 0): 1.0})


def test_true_parameters_match_the_simulators_choice_probabilities(price_aware_scenario):
    scenario = price_aware_scenario
    truth = true_price_aware_parameters(scenario)
    customer_type = scenario.customer_types[0]
    levels = {("croissant", 0): 1.0, ("cookie", 0): 0.7, ("sourdough", 0): 0.85, ("sourdough", 1): 0.55}
    prices = {option: level * scenario.product(option[0]).base_price for option, level in levels.items()}
    simulator_probabilities = choice_probabilities(scenario, customer_type, list(levels), prices)
    model_probabilities = purchase_probabilities(truth, levels)
    assert model_probabilities[NO_PURCHASE] == pytest.approx(simulator_probabilities[None])
    for option in levels:
        assert model_probabilities[option] == pytest.approx(simulator_probabilities[option])


def test_true_parameters_follow_the_config(price_aware_scenario):
    truth = true_price_aware_parameters(price_aware_scenario)
    customer_type = price_aware_scenario.customer_types[0]
    spread = customer_type.wtp_spread_fraction
    assert truth.alpha == pytest.approx(1 / spread)
    product = price_aware_scenario.product("sourdough")
    day_old_value = customer_type.wtp_multiplier["sourdough"] * product.appeal * customer_type.day_old_value_share
    expected_day_old = day_old_value / spread
    assert truth.mu[("sourdough", 1)] == pytest.approx(expected_day_old)
    assert ("croissant", 1) not in truth.mu  # croissants cannot be sold day-old


def test_true_parameters_need_one_type_with_a_spread_fraction(price_aware_scenario, baseline_scenario):
    with pytest.raises(ValueError, match="exactly one customer type"):
        true_price_aware_parameters(baseline_scenario)
    absolute_spread_type = dataclasses.replace(price_aware_scenario.customer_types[0], wtp_spread_fraction=None)
    with pytest.raises(ValueError, match="wtp_spread_fraction"):
        true_price_aware_parameters(price_aware_scenario.with_overrides(customer_types=[absolute_spread_type]))


def test_fit_rejects_an_empty_choices_table(price_aware_scenario):
    empty = pd.DataFrame(columns=["day_index", "options", "chosen_product_id", "chosen_age", "price_paid"])
    with pytest.raises(ValueError, match="no picks"):
        fit_price_aware_mnl(empty, price_aware_scenario)


def test_gradient_matches_finite_differences(price_aware_scenario):
    scenario = price_aware_scenario.with_overrides(n_history_days=3)
    observations = build_price_aware_observations(door_counter_choices(scenario), scenario)
    parameter_count = len(observations.copies) + 1
    parameters = np.linspace(-0.5, 2.0, parameter_count)

    def value(point):
        return price_aware_negative_log_likelihood(point, observations)[0]

    def gradient(point):
        return price_aware_negative_log_likelihood(point, observations)[1]

    assert check_grad(value, gradient, parameters) < 1e-5


def test_levels_use_the_menu_price_of_the_day(price_aware_scenario):
    scenario = price_aware_scenario
    increase_day = scenario.historical_pricing.menu_increase_day_index
    choices = pd.DataFrame(
        {
            "day_index": [0, increase_day],
            "options": [
                f"croissant@0:{current_menu_price(scenario, 'croissant', 0):.2f}",
                f"croissant@0:{current_menu_price(scenario, 'croissant', increase_day):.2f}",
            ],
            "chosen_product_id": ["croissant", NO_PURCHASE],
            "chosen_age": [0, -1],
            "price_paid": [5.0, 0.0],
        }
    )
    observations = build_price_aware_observations(choices, scenario)
    assert observations.price_level == pytest.approx([1.0, 1.0], abs=0.01)  # full menu price both days
    assert observations.chosen_entry.tolist() == [0, -1]


def test_smoke_fit_recovers_roughly_the_truth(price_aware_scenario):
    scenario = price_aware_scenario.with_overrides(n_history_days=SMOKE_DAYS)
    fitted = fit_price_aware_mnl(door_counter_choices(scenario), scenario)
    truth = true_price_aware_parameters(scenario)
    assert abs(fitted.alpha - truth.alpha) / truth.alpha < SMOKE_ALPHA_RELATIVE_ERROR
    assert set(fitted.mu) <= set(truth.mu)
    assert all(-20.0 <= value <= 20.0 for value in fitted.mu.values())


@pytest.mark.slow
def test_recovery_of_mu_and_alpha(full_history):
    scenario, choices = full_history
    fitted = fit_price_aware_mnl(choices, scenario)
    truth = true_price_aware_parameters(scenario)
    chosen_counts = (
        choices[choices["chosen_product_id"] != NO_PURCHASE].groupby(["chosen_product_id", "chosen_age"]).size()
    )
    well_observed = [copy for copy, count in chosen_counts.items() if count >= MIN_CHOSEN_COUNT]
    assert ("sourdough", 1) in well_observed  # the day-old copy must be part of the check
    for copy in well_observed:
        assert abs(fitted.mu[copy] - truth.mu[copy]) <= MAX_MU_ERROR, copy
    assert abs(fitted.alpha - truth.alpha) / truth.alpha <= MAX_ALPHA_RELATIVE_ERROR
