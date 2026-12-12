"""Pricing policies set ladder prices with the right reasons at the right hours and days."""

import math

import pytest

from bakery_sim.interfaces import PricingContext
from bakery_sim.pricing import (
    FixedPricePolicy,
    HistoricalPricingPolicy,
    PriceRule,
    RuleBasedPricing,
    current_menu_price,
    daily_deal,
    day_old_by_age_rules,
    ladder_price,
)

MONDAY_INDEX = 0
TUESDAY_INDEX = 1


def stocked_context(scenario, day_index, day_of_week, hour, units=1):
    inventory = dict.fromkeys(scenario.option_keys(), units)
    return PricingContext(
        scenario=scenario, day_index=day_index, day_of_week=day_of_week, hour=hour, inventory=inventory
    )


def test_menu_price_rises_on_increase_day(baseline_scenario):
    historical = baseline_scenario.historical_pricing
    base_price = baseline_scenario.product("croissant").base_price
    before = current_menu_price(baseline_scenario, "croissant", historical.menu_increase_day_index - 1)
    after = current_menu_price(baseline_scenario, "croissant", historical.menu_increase_day_index)
    assert before == base_price
    assert after == pytest.approx(base_price * (1 + historical.menu_increase_fraction))


def test_ladder_price_rounds_to_cents(baseline_scenario):
    decision = ladder_price(baseline_scenario, "croissant", day_index=30, level=0.85)
    assert decision.price == 4.46  # 5.25 * 0.85 = 4.4625
    assert decision.level == 0.85
    assert decision.reason == "policy"


def test_ladder_price_rejects_off_ladder_level(baseline_scenario):
    with pytest.raises(ValueError):
        ladder_price(baseline_scenario, "croissant", day_index=0, level=0.9)


def test_fixed_policy_reasons_and_levels(baseline_scenario):
    policy = FixedPricePolicy(fresh_level=0.85, day_old_level=0.4)
    decisions = policy.prices(stocked_context(baseline_scenario, MONDAY_INDEX, "Mon", hour=10))
    for (_product_id, age), decision in decisions.items():
        if age == 0:
            assert (decision.level, decision.reason) == (0.85, "fixed_discount")
        else:
            assert (decision.level, decision.reason) == (0.4, "day_old")


def test_fixed_policy_full_price_is_base(baseline_scenario):
    decisions = FixedPricePolicy().prices(stocked_context(baseline_scenario, MONDAY_INDEX, "Mon", hour=10))
    fresh_reasons = {decision.reason for (_, age), decision in decisions.items() if age == 0}
    assert fresh_reasons == {"base"}


def test_policies_skip_unstocked_options(baseline_scenario):
    context = stocked_context(baseline_scenario, MONDAY_INDEX, "Mon", hour=10)
    context.inventory[("croissant", 0)] = 0
    for policy in (FixedPricePolicy(), HistoricalPricingPolicy(baseline_scenario)):
        decisions = policy.prices(context)
        assert ("croissant", 0) not in decisions
        assert len(decisions) == len(baseline_scenario.option_keys()) - 1


def test_historical_end_of_day_only_in_last_hours(baseline_scenario):
    policy = HistoricalPricingPolicy(baseline_scenario)
    last_hour = baseline_scenario.close_hour - 1
    end_of_day = policy.prices(stocked_context(baseline_scenario, MONDAY_INDEX, "Mon", hour=last_hour))
    earlier = policy.prices(stocked_context(baseline_scenario, MONDAY_INDEX, "Mon", hour=last_hour - 1))
    expected_level = baseline_scenario.historical_pricing.end_of_day_level
    assert {d.reason for (_, age), d in end_of_day.items() if age == 0} == {"end_of_day"}
    assert {d.level for (_, age), d in end_of_day.items() if age == 0} == {expected_level}
    assert {d.reason for (_, age), d in earlier.items() if age == 0} == {"base"}


def test_historical_day_old_level_all_day(baseline_scenario):
    policy = HistoricalPricingPolicy(baseline_scenario)
    expected_level = baseline_scenario.historical_pricing.day_old_level
    for hour in baseline_scenario.open_hours:
        decisions = policy.prices(stocked_context(baseline_scenario, MONDAY_INDEX, "Mon", hour=hour))
        for (_, age), decision in decisions.items():
            if age >= 1:
                assert (decision.reason, decision.level) == ("day_old", expected_level)


def test_historical_promo_only_on_promo_days_hours_and_product(baseline_scenario):
    historical = baseline_scenario.historical_pricing
    policy = HistoricalPricingPolicy(baseline_scenario)
    promo_hour = historical.promo_hours[0]
    promo_day = policy.prices(stocked_context(baseline_scenario, TUESDAY_INDEX, "Tue", hour=promo_hour))
    assert promo_day[(historical.promo_product_id, 0)].reason == "promo"
    assert promo_day[(historical.promo_product_id, 0)].level == historical.promo_level
    assert promo_day[("croissant", 0)].reason == "base"

    other_day = policy.prices(stocked_context(baseline_scenario, MONDAY_INDEX, "Mon", hour=promo_hour))
    assert other_day[(historical.promo_product_id, 0)].reason == "base"

    outside_hours = policy.prices(
        stocked_context(baseline_scenario, TUESDAY_INDEX, "Tue", hour=baseline_scenario.open_hour)
    )
    assert outside_hours[(historical.promo_product_id, 0)].reason == "base"


def test_end_of_day_beats_promo(baseline_scenario):
    last_hour = baseline_scenario.close_hour - 1
    historical = baseline_scenario.historical_pricing
    overlapping = baseline_scenario.with_overrides(
        historical_pricing=type(historical)(**{**historical.__dict__, "promo_hours": [last_hour]})
    )
    decisions = HistoricalPricingPolicy(overlapping).prices(
        stocked_context(overlapping, TUESDAY_INDEX, "Tue", hour=last_hour)
    )
    assert decisions[(historical.promo_product_id, 0)].reason == "end_of_day"


def test_historical_prices_follow_menu_increase(baseline_scenario):
    increase_day = baseline_scenario.historical_pricing.menu_increase_day_index
    policy = HistoricalPricingPolicy(baseline_scenario)
    before = policy.prices(stocked_context(baseline_scenario, increase_day - 1, "Mon", hour=8))
    after = policy.prices(stocked_context(baseline_scenario, increase_day, "Mon", hour=8))
    base_price = baseline_scenario.product("croissant").base_price
    assert before[("croissant", 0)].price == base_price
    assert math.isclose(after[("croissant", 0)].price, round(base_price * 1.05, 2))


def test_all_historical_levels_are_on_ladder(baseline_scenario):
    policy = HistoricalPricingPolicy(baseline_scenario)
    for hour in baseline_scenario.open_hours:
        decisions = policy.prices(stocked_context(baseline_scenario, TUESDAY_INDEX, "Tue", hour=hour))
        for decision in decisions.values():
            assert any(math.isclose(decision.level, level) for level in baseline_scenario.price_ladder)


def test_daily_deal_is_deterministic_and_avoids_end_of_day(baseline_scenario):
    historical = baseline_scenario.historical_pricing
    first_end_of_day_hour = baseline_scenario.close_hour - historical.end_of_day_hours
    deals = [daily_deal(baseline_scenario, day_index) for day_index in range(200)]
    assert deals == [daily_deal(baseline_scenario, day_index) for day_index in range(200)]
    active_deals = [deal for deal in deals if deal is not None]
    assert abs(len(active_deals) / 200 - historical.daily_deal_probability) < 0.1
    for deal in active_deals:
        assert max(deal.hours) < first_end_of_day_hour and min(deal.hours) >= baseline_scenario.open_hour
        assert set(deal.levels_by_product.values()) <= set(historical.daily_deal_levels)


def test_no_deals_when_probability_is_zero(baseline_scenario):
    historical = type(baseline_scenario.historical_pricing)(
        **{**baseline_scenario.historical_pricing.__dict__, "daily_deal_probability": 0.0}
    )
    no_deal_scenario = baseline_scenario.with_overrides(historical_pricing=historical)
    assert all(daily_deal(no_deal_scenario, day_index) is None for day_index in range(50))


def with_historical_changes(scenario, **changes):
    historical = type(scenario.historical_pricing)(**{**scenario.historical_pricing.__dict__, **changes})
    return scenario.with_overrides(historical_pricing=historical)


def test_single_item_deal_matches_the_pre_multi_item_random_draws(baseline_scenario):
    # reference draws copied from the single-item implementation: probability, start hour, product, level
    import numpy as np

    from bakery_sim.pricing import DEAL_STREAM_ID

    historical = baseline_scenario.historical_pricing
    for day_index in range(30):
        rng = np.random.default_rng(np.random.SeedSequence([baseline_scenario.seed, day_index, DEAL_STREAM_ID]))
        deal = daily_deal(baseline_scenario, day_index)
        if rng.random() >= historical.daily_deal_probability:
            assert deal is None
            continue
        last_start = baseline_scenario.close_hour - historical.end_of_day_hours - historical.daily_deal_hours
        start_hour = int(rng.choice(list(range(baseline_scenario.open_hour, last_start + 1))))
        product_id = str(rng.choice([product.product_id for product in baseline_scenario.products]))
        level = float(rng.choice(historical.daily_deal_levels))
        assert deal.hours == list(range(start_hour, start_hour + historical.daily_deal_hours))
        assert deal.levels_by_product == {product_id: level}


def test_multi_item_deal_picks_distinct_products_in_one_shared_window(baseline_scenario):
    scenario = with_historical_changes(baseline_scenario, daily_deal_probability=1.0, daily_deal_item_count=3)
    for day_index in range(20):
        deal = daily_deal(scenario, day_index)
        assert len(deal.levels_by_product) == 3
        assert len(deal.hours) == scenario.historical_pricing.daily_deal_hours
        assert set(deal.levels_by_product.values()) <= set(scenario.historical_pricing.daily_deal_levels)


def test_multi_item_deal_gives_products_independent_levels(baseline_scenario):
    scenario = with_historical_changes(
        baseline_scenario, daily_deal_probability=1.0, daily_deal_item_count=3, daily_deal_levels=[0.5, 0.7, 0.85]
    )
    level_sets = {frozenset(daily_deal(scenario, day_index).levels_by_product.values()) for day_index in range(30)}
    assert any(len(level_set) > 1 for level_set in level_sets)


def test_deal_item_count_above_product_count_is_rejected(baseline_scenario):
    too_many = len(baseline_scenario.products) + 1
    scenario = with_historical_changes(baseline_scenario, daily_deal_probability=1.0, daily_deal_item_count=too_many)
    with pytest.raises(ValueError, match="daily_deal_item_count"):
        daily_deal(scenario, 0)


def test_historical_policy_discounts_every_deal_product_during_the_window(baseline_scenario):
    scenario = with_historical_changes(baseline_scenario, daily_deal_probability=1.0, daily_deal_item_count=2)
    deal = daily_deal(scenario, MONDAY_INDEX)
    policy = HistoricalPricingPolicy(scenario)
    in_window = policy.prices(stocked_context(scenario, MONDAY_INDEX, "Mon", hour=deal.hours[0]))
    deal_options = {option for option, decision in in_window.items() if decision.reason == "deal"}
    assert deal_options == {(product_id, 0) for product_id in deal.levels_by_product}
    for product_id, level in deal.levels_by_product.items():
        assert in_window[(product_id, 0)].level == level
    after_window = policy.prices(stocked_context(scenario, MONDAY_INDEX, "Mon", hour=deal.hours[-1] + 1))
    assert "deal" not in {decision.reason for decision in after_window.values()}


def test_fixed_policy_defaults_day_old_level_to_the_bakery_historical_level(baseline_scenario):
    context = stocked_context(baseline_scenario, MONDAY_INDEX, "Mon", hour=10)
    historical_level = baseline_scenario.historical_pricing.day_old_level
    decisions = FixedPricePolicy().prices(context)
    day_old_levels = {decision.level for (_, age), decision in decisions.items() if age == 1}
    assert day_old_levels == {historical_level}


def test_fixed_policy_explicit_day_old_level_still_wins(baseline_scenario):
    context = stocked_context(baseline_scenario, MONDAY_INDEX, "Mon", hour=10)
    decisions = FixedPricePolicy(day_old_level=0.4).prices(context)
    assert {decision.level for (_, age), decision in decisions.items() if age == 1} == {0.4}


@pytest.fixture
def ten_percent_scenario(baseline_scenario):
    """Baseline with a 10%-step price ladder, like the Acme config."""
    return baseline_scenario.with_overrides(price_ladder=[1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])


def levels_of(decisions):
    return {option: decision.level for option, decision in decisions.items()}


def test_store_wide_happy_hour_discounts_everything_only_in_its_hours(ten_percent_scenario):
    policy = RuleBasedPricing([PriceRule(level=0.5, hours=[15, 16])], name="happy_hour")
    happy = levels_of(policy.prices(stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=15)))
    regular = levels_of(policy.prices(stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=12)))
    assert set(happy.values()) == {0.5}
    assert set(regular.values()) == {1.0}
    assert policy.name == "happy_hour"


def test_popular_items_only_discount(ten_percent_scenario):
    popular = [ten_percent_scenario.products[0].product_id]
    policy = RuleBasedPricing([PriceRule(level=0.8, product_ids=popular)], name="popular_discount")
    levels = levels_of(policy.prices(stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=10)))
    for (product_id, _age), level in levels.items():
        assert level == (0.8 if product_id in popular else 1.0)


def test_day_old_by_age_rules_discount_deeper_with_age(ten_percent_scenario):
    policy = RuleBasedPricing(day_old_by_age_rules(discount_per_day=0.1), name="day_old_by_age")
    levels = levels_of(policy.prices(stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=10)))
    for (_product_id, age), level in levels.items():
        assert level == pytest.approx(1 - 0.1 * age)


def test_overlapping_rules_take_the_deepest_discount(ten_percent_scenario):
    rules = [PriceRule(level=0.7), PriceRule(level=0.5, hours=[10]), PriceRule(level=0.9, hours=[10])]
    policy = RuleBasedPricing(rules, name="overlap")
    ten_oclock = policy.prices(stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=10))
    eleven_oclock = policy.prices(stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=11))
    assert set(levels_of(ten_oclock).values()) == {0.5}
    assert set(levels_of(eleven_oclock).values()) == {0.7}


def test_no_matching_rule_means_full_price(ten_percent_scenario):
    policy = RuleBasedPricing([PriceRule(level=0.5, hours=[99])], name="never")
    decisions = policy.prices(stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=10))
    assert {decision.level for decision in decisions.values()} == {1.0}
    assert RuleBasedPricing([], name="empty").prices(
        stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=10)
    )


def test_rule_based_policy_skips_unstocked_options(ten_percent_scenario):
    context = stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=10)
    context.inventory[("croissant", 0)] = 0
    decisions = RuleBasedPricing([PriceRule(level=0.5)], name="all").prices(context)
    assert ("croissant", 0) not in decisions


def test_rule_level_off_the_ladder_raises_a_clear_error(ten_percent_scenario):
    policy = RuleBasedPricing([PriceRule(level=0.123)], name="bad")
    with pytest.raises(ValueError, match="price ladder"):
        policy.prices(stocked_context(ten_percent_scenario, MONDAY_INDEX, "Mon", hour=10))
