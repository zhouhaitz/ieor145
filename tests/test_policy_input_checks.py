"""Clear errors for the most likely teammate mistakes when writing pricing policies."""

import pytest

from bakery_sim.config import load_scenario
from bakery_sim.pricing import FixedPricePolicy, PriceRule
from bakery_sim.simulator import simulate_test


class NotQuiteTrueRepricing(FixedPricePolicy):
    """Test policy: sets the per-customer flag to 1 instead of True."""

    reprice_every_customer = 1


def test_reprice_flag_must_be_a_real_boolean():
    scenario = load_scenario("configs/acme.json").with_overrides(n_test_days=1)
    with pytest.raises(ValueError, match="reprice_every_customer"):
        simulate_test(scenario, NotQuiteTrueRepricing(), warm_up_days=0)


@pytest.mark.parametrize(
    "bad_rule_arguments",
    [{"hours": 15}, {"product_ids": "croissant"}, {"ages": 1}, {"hours": ["15"]}],
)
def test_price_rule_rejects_non_list_filters(bad_rule_arguments):
    with pytest.raises(ValueError):
        PriceRule(level=0.8, **bad_rule_arguments)
