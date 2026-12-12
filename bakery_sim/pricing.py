"""
Pricing policies.

A policy sets a price for every stocked (product_id, age) each open hour, always on the
scenario's price ladder (fractions of the item's current menu price). The historical
policy reproduces the bakery's past practice and is used only to generate the history log.
FixedPricePolicy and RuleBasedPricing are the static baselines: same prices every day,
chosen by hour, product and age.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bakery_sim.config import Scenario
from bakery_sim.interfaces import OptionKey, PriceDecision, PricingContext

DEAL_STREAM_ID = 7  # separate random stream so deals never change the customers drawn for a day


def current_menu_price(scenario: Scenario, product_id: str, day_index: int) -> float:
    """Menu price on a given day, including the historical menu price increase."""
    base_price = scenario.product(product_id).base_price
    historical = scenario.historical_pricing
    if day_index >= historical.menu_increase_day_index:
        return base_price * (1 + historical.menu_increase_fraction)
    return base_price


def ladder_price(scenario: Scenario, product_id: str, day_index: int, level: float) -> PriceDecision:
    """Price at a ladder level; raises ValueError if level is not on scenario.price_ladder."""
    if not any(math.isclose(level, ladder_level) for ladder_level in scenario.price_ladder):
        raise ValueError(f"Price level {level} is not on the price ladder {scenario.price_ladder}")
    price = round(current_menu_price(scenario, product_id, day_index) * level, 2)
    return PriceDecision(price=price, level=level, reason="policy")


def _with_reason(decision: PriceDecision, reason: str) -> PriceDecision:
    return PriceDecision(price=decision.price, level=decision.level, reason=reason)


def _stocked_options(context: PricingContext) -> list[OptionKey]:
    return [option for option, units in context.inventory.items() if units > 0]


class FixedPricePolicy:
    """Same ladder level all day: `fresh_level` for fresh items, `day_old_level` for day-old.

    day_old_level=None uses the bakery's usual day-old discount (scenario.historical_pricing.day_old_level).
    """

    def __init__(self, fresh_level: float = 1.0, day_old_level: float | None = None, name: str = "fixed_price") -> None:
        self.fresh_level = fresh_level
        self.day_old_level = day_old_level
        self.name = name

    def prices(self, context: PricingContext) -> dict[OptionKey, PriceDecision]:
        day_old_level = self.day_old_level
        if day_old_level is None:
            day_old_level = context.scenario.historical_pricing.day_old_level
        decisions: dict[OptionKey, PriceDecision] = {}
        for product_id, age in _stocked_options(context):
            if age >= 1:
                decision = _with_reason(
                    ladder_price(context.scenario, product_id, context.day_index, day_old_level), "day_old"
                )
            else:
                fresh_decision = ladder_price(context.scenario, product_id, context.day_index, self.fresh_level)
                reason = "base" if math.isclose(self.fresh_level, 1.0) else "fixed_discount"
                decision = _with_reason(fresh_decision, reason)
            decisions[(product_id, age)] = decision
        return decisions


@dataclass(frozen=True)
class DailyDeal:
    """One deal day: the hours the deal runs and the ladder level of each discounted product."""

    hours: list[int]
    levels_by_product: dict[str, float]


def daily_deal(scenario: Scenario, day_index: int) -> DailyDeal | None:
    """The day's deal (daily_deal_item_count distinct products, one shared window), or None; fixed per seed and day."""
    historical = scenario.historical_pricing
    if historical.daily_deal_probability <= 0 or not historical.daily_deal_levels:
        return None
    if not 1 <= historical.daily_deal_item_count <= len(scenario.products):
        raise ValueError(
            f"daily_deal_item_count must be between 1 and {len(scenario.products)} products, "
            f"got {historical.daily_deal_item_count}"
        )
    rng = np.random.default_rng(np.random.SeedSequence([scenario.seed, day_index, DEAL_STREAM_ID]))
    if rng.random() >= historical.daily_deal_probability:
        return None
    first_end_of_day_hour = scenario.close_hour - historical.end_of_day_hours
    possible_start_hours = list(range(scenario.open_hour, first_end_of_day_hour - historical.daily_deal_hours + 1))
    start_hour = int(rng.choice(possible_start_hours))
    remaining_product_ids = [product.product_id for product in scenario.products]
    levels_by_product: dict[str, float] = {}
    for _ in range(historical.daily_deal_item_count):
        product_id = str(rng.choice(remaining_product_ids))
        remaining_product_ids.remove(product_id)
        levels_by_product[product_id] = float(rng.choice(historical.daily_deal_levels))
    return DailyDeal(
        hours=list(range(start_hour, start_hour + historical.daily_deal_hours)), levels_by_product=levels_by_product
    )


class HistoricalPricingPolicy:
    """Menu price + end-of-day discount + weekday promo + random deal of the day + day-old level + menu increase."""

    name = "historical"

    def __init__(self, scenario: Scenario) -> None:
        self.historical = scenario.historical_pricing

    def prices(self, context: PricingContext) -> dict[OptionKey, PriceDecision]:
        historical = self.historical
        scenario = context.scenario
        first_end_of_day_hour = scenario.close_hour - historical.end_of_day_hours
        is_end_of_day = context.hour >= first_end_of_day_hour
        is_promo_time = context.day_of_week in historical.promo_days_of_week and context.hour in historical.promo_hours
        deal = daily_deal(scenario, context.day_index)
        deal_levels = deal.levels_by_product if deal and context.hour in deal.hours else {}

        decisions: dict[OptionKey, PriceDecision] = {}
        for product_id, age in _stocked_options(context):
            if age >= 1:
                level, reason = historical.day_old_level, "day_old"
            elif is_end_of_day:
                level, reason = historical.end_of_day_level, "end_of_day"
            elif product_id in deal_levels:
                level, reason = deal_levels[product_id], "deal"
            elif is_promo_time and product_id == historical.promo_product_id:
                level, reason = historical.promo_level, "promo"
            else:
                level, reason = 1.0, "base"
            decisions[(product_id, age)] = _with_reason(
                ladder_price(scenario, product_id, context.day_index, level), reason
            )
        return decisions


@dataclass(frozen=True)
class PriceRule:
    """Discount `level` for every (product, age) matching all given filters; None means "any"."""

    level: float
    hours: list[int] | None = None
    product_ids: list[str] | None = None
    ages: list[int] | None = None

    def __post_init__(self) -> None:
        for filter_name, element_type in (("hours", int), ("product_ids", str), ("ages", int)):
            values = getattr(self, filter_name)
            is_list = isinstance(values, list | tuple)
            is_list_of_type = is_list and all(isinstance(value, element_type) for value in values)
            if values is not None and not is_list_of_type:
                expected = f"None or a list of {element_type.__name__}"
                raise ValueError(f"PriceRule {filter_name} must be {expected}, got {values!r}")

    def matches(self, hour: int, product_id: str, age: int) -> bool:
        return (
            (self.hours is None or hour in self.hours)
            and (self.product_ids is None or product_id in self.product_ids)
            and (self.ages is None or age in self.ages)
        )


def day_old_by_age_rules(discount_per_day: float = 0.1, max_age: int = 3) -> list[PriceRule]:
    """One rule per age from 1 to max_age: an item of age a sells at level 1 - discount_per_day * a."""
    return [PriceRule(level=1 - discount_per_day * age, ages=[age]) for age in range(1, max_age + 1)]


class RuleBasedPricing:
    """Static rules: each stocked (product, age) gets the lowest level among matching rules, else full price."""

    def __init__(self, rules: list[PriceRule], name: str = "rule_based") -> None:
        self.rules = rules
        self.name = name

    def prices(self, context: PricingContext) -> dict[OptionKey, PriceDecision]:
        decisions: dict[OptionKey, PriceDecision] = {}
        for product_id, age in _stocked_options(context):
            matching_levels = [rule.level for rule in self.rules if rule.matches(context.hour, product_id, age)]
            level = min(matching_levels, default=1.0)
            decision = ladder_price(context.scenario, product_id, context.day_index, level)
            decisions[(product_id, age)] = _with_reason(decision, "rule" if matching_levels else "base")
        return decisions
