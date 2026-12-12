"""Warm-up days: simulate_test runs a few history days under the test policies, then drops them."""

import pytest

from bakery_sim.dataset import TABLE_NAMES
from bakery_sim.interfaces import ProductionContext
from bakery_sim.pricing import FixedPricePolicy
from bakery_sim.simulator import simulate, simulate_test

OVERBAKE_UNITS = 150


class OverbakeProduction:
    """Bakes far more than demand so day-old stock is plentiful."""

    name = "overbake"

    def bake_quantities(self, context: ProductionContext) -> dict[str, int]:
        return dict.fromkeys(context.available_product_ids, OVERBAKE_UNITS)


@pytest.fixture
def carryover_scenario(small_scenario):
    return small_scenario.with_overrides(carryover_enabled=True)


def test_returned_days_are_exactly_the_test_days_in_every_table(carryover_scenario):
    run = simulate_test(carryover_scenario, FixedPricePolicy(), OverbakeProduction(), warm_up_days=2)
    test_days = list(range(carryover_scenario.n_history_days, carryover_scenario.n_days))
    assert run.days["day_index"].tolist() == test_days
    assert set(run.days["split"]) == {"test"}
    for table_name in TABLE_NAMES:
        assert set(getattr(run, table_name)["day_index"]) == set(test_days)


def test_zero_warm_up_days_reproduces_a_plain_simulation_of_the_test_days(carryover_scenario):
    test_days = list(range(carryover_scenario.n_history_days, carryover_scenario.n_days))
    plain = simulate(carryover_scenario, FixedPricePolicy(), test_days, split="test", production_policy=None)
    run = simulate_test(carryover_scenario, FixedPricePolicy(), warm_up_days=0)
    for table_name in TABLE_NAMES:
        assert getattr(run, table_name).equals(getattr(plain, table_name))


def test_warm_up_matches_the_longer_simulation_without_its_first_days(carryover_scenario):
    warm_up_days = 2
    first_test_day = carryover_scenario.n_history_days
    longer = simulate(
        carryover_scenario,
        FixedPricePolicy(),
        list(range(first_test_day - warm_up_days, carryover_scenario.n_days)),
        split="test",
        production_policy=OverbakeProduction(),
    )
    run = simulate_test(carryover_scenario, FixedPricePolicy(), OverbakeProduction(), warm_up_days=warm_up_days)
    for table_name in TABLE_NAMES:
        longer_table = getattr(longer, table_name)
        expected = longer_table[longer_table["day_index"] >= first_test_day].reset_index(drop=True)
        assert getattr(run, table_name).equals(expected)


def test_warm_up_gives_the_first_test_day_realistic_day_old_stock(carryover_scenario):
    first_test_day = carryover_scenario.n_history_days

    def day_old_start_units(warm_up_days: int) -> int:
        run = simulate_test(carryover_scenario, FixedPricePolicy(), OverbakeProduction(), warm_up_days=warm_up_days)
        first_day = run.inventory[run.inventory["day_index"] == first_test_day]
        return int(first_day.loc[first_day["age"] > 0, "start_units"].sum())

    assert day_old_start_units(warm_up_days=0) == 0
    assert day_old_start_units(warm_up_days=2) > 0


def test_default_is_two_warm_up_days(carryover_scenario):
    default_run = simulate_test(carryover_scenario, FixedPricePolicy(), OverbakeProduction())
    explicit_run = simulate_test(carryover_scenario, FixedPricePolicy(), OverbakeProduction(), warm_up_days=2)
    assert default_run.inventory.equals(explicit_run.inventory)
