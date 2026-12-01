"""
Example policies (starting points for the team's own).

Production: HistoricalProduction (the bakery's past practice) and NewsvendorProduction (bake a
quantile of past daily demand). Pricing: MyopicMnlPolicy (oracle benchmark) and EstimatedMnlPricing
(the same idea using only parameters estimated from the bakery's own data).

MyopicMnlPolicy: each open hour, for each item on the shelf, pick the ladder price that
maximizes this hour's expected revenue,

    sum over types k of  lambda_k(h) * sum over items j of  p_j * P_k(j | prices),

using the true arrival rates and MNL choice probabilities (the bakery knows each type's
parameters but not who walks in). It ignores remaining inventory, so it discounts even when
stock would sell out at full price later; an inventory-aware policy (DP, LP / bid prices)
should beat it on profit.
"""

from __future__ import annotations

import math

import numpy as np

from bakery_sim.arrivals import hourly_arrival_rates
from bakery_sim.choice import choice_probabilities
from bakery_sim.config import Scenario
from bakery_sim.dataset import Dataset
from bakery_sim.interfaces import OptionKey, PriceDecision, PricingContext, ProductionContext
from bakery_sim.pricing import ladder_price


class MyopicMnlPolicy:
    """Oracle benchmark: maximizes each hour's expected revenue using the TRUE customer parameters."""

    name = "myopic_mnl"

    def prices(self, context: PricingContext) -> dict[OptionKey, PriceDecision]:
        scenario = context.scenario
        stocked_options = [option for option, units in context.inventory.items() if units > 0]
        expected_arrivals = self._expected_arrivals(scenario, context.day_of_week, context.hour)
        chosen_levels = dict.fromkeys(stocked_options, 1.0)
        for option in stocked_options:  # coordinate search: improve one item while holding the others fixed
            chosen_levels[option] = max(
                scenario.price_ladder,
                key=lambda level, option=option: self._expected_revenue(
                    context, stocked_options, {**chosen_levels, option: level}, expected_arrivals
                ),
            )
        return {
            option: PriceDecision(
                price=ladder_price(scenario, option[0], context.day_index, level).price, level=level, reason="policy"
            )
            for option, level in chosen_levels.items()
        }

    @staticmethod
    def _expected_arrivals(scenario: Scenario, day_of_week: str, hour: int) -> dict[str, float]:
        """Expected customers of each type in this hour."""
        hour_position = scenario.open_hours.index(hour)
        rates = hourly_arrival_rates(scenario, day_of_week)
        return {type_id: float(type_rates[hour_position]) for type_id, type_rates in rates.items()}

    @staticmethod
    def _expected_revenue(
        context: PricingContext,
        stocked_options: list[OptionKey],
        levels: dict[OptionKey, float],
        expected_arrivals: dict[str, float],
    ) -> float:
        """Expected revenue this hour if items are priced at the given ladder levels."""
        scenario = context.scenario
        prices = {
            option: ladder_price(scenario, option[0], context.day_index, level).price
            for option, level in levels.items()
        }
        revenue = 0.0
        for customer_type in scenario.customer_types:
            probabilities = choice_probabilities(scenario, customer_type, stocked_options, prices)
            revenue_per_customer = sum(prices[option] * probabilities[option] for option in stocked_options)
            revenue += expected_arrivals[customer_type.type_id] * revenue_per_customer
        return revenue


class HistoricalProduction:
    """Bakes the scenario's historical quantities (the bakery's past practice)."""

    name = "historical"

    def __init__(self, scenario: Scenario) -> None:
        self.bake_quantities_by_day = scenario.bake_quantities

    def bake_quantities(self, context: ProductionContext) -> dict[str, int]:
        return {
            product_id: self.bake_quantities_by_day[context.day_of_week][product_id]
            for product_id in context.available_product_ids
        }


class NewsvendorProduction:
    """
    Bakes, per product and weekday, an empirical quantile of past daily units sold (newsvendor rule).

    Default critical ratio per product = (price - unit_cost) / price, i.e. leftovers are valued at 0:
    TGTG capacity is small relative to the menu, so most leftovers are donated or wasted.
    Sales are censored on sellout days (history shows units sold, not demand), so the quantile is biased
    low when the historical bake was tight. Only fresh (age 0) sales count: they are what baking supplies.
    """

    name = "newsvendor"

    def __init__(self, scenario: Scenario, register_history: Dataset, critical_ratio: float | None = None) -> None:
        fresh_sales = register_history.inventory[register_history.inventory["age"] == 0]
        sales_by_day = fresh_sales.merge(register_history.days[["day_index", "day_of_week"]], on="day_index")
        self.quantities: dict[tuple[str, str], int] = {}
        for product in scenario.products:
            ratio = (
                critical_ratio
                if critical_ratio is not None
                else (product.base_price - product.unit_cost) / product.base_price
            )
            for day_of_week in product.available_days:
                past_sales = sales_by_day[
                    (sales_by_day["product_id"] == product.product_id) & (sales_by_day["day_of_week"] == day_of_week)
                ]["sold_units"]
                if len(past_sales) > 0:
                    self.quantities[(day_of_week, product.product_id)] = math.ceil(
                        float(np.quantile(past_sales.to_numpy(), ratio))
                    )

    def bake_quantities(self, context: ProductionContext) -> dict[str, int]:
        return {
            product_id: self.quantities.get((context.day_of_week, product_id), 0)
            for product_id in context.available_product_ids
        }


def expected_arrivals_from_history(door_counter_history: Dataset) -> dict[tuple[str, int], float]:
    """Mean visits per (day_of_week, hour) over the days of the history; hours with no visits count as 0."""
    visits = door_counter_history.visits()
    visits_per_day_and_hour = visits.groupby(["day_index", "hour"]).size()
    day_indices = door_counter_history.days["day_index"]
    hours = sorted(visits["hour"].unique())
    full_index = [(day_index, hour) for day_index in day_indices for hour in hours]
    visit_counts = visits_per_day_and_hour.reindex(full_index, fill_value=0).rename("visits").reset_index()
    visit_counts = visit_counts.merge(door_counter_history.days[["day_index", "day_of_week"]], on="day_index")
    mean_visits = visit_counts.groupby(["day_of_week", "hour"])["visits"].mean()
    return {(day_of_week, int(hour)): float(mean) for (day_of_week, hour), mean in mean_visits.items()}


class EstimatedMnlPricing:
    """
    Myopic MNL pricing from estimated, not true, parameters (the realistic version of MyopicMnlPolicy).

    One representative customer type values item j at value_scale * appeal_j * base_price_j (times
    day_old_value_share per day of age) with logistic spread spread_fraction * base_price_j; leaving has
    utility 0. Each hour, coordinate search over the ladder maximizes expected_arrivals * sum p_j P(j).
    Inventory is ignored on purpose: better policies can use stock levels and the rest of the day.
    """

    name = "estimated_mnl"

    def __init__(
        self,
        scenario: Scenario,
        value_scale: float,
        spread_fraction: float,
        expected_arrivals: dict[tuple[str, int], float],
        day_old_value_share: float = 0.65,  # not estimated here; the brief gave no day-old parameter
    ) -> None:
        self.scenario = scenario
        self.value_scale = value_scale
        self.spread_fraction = spread_fraction
        self.expected_arrivals = expected_arrivals
        self.day_old_value_share = day_old_value_share

    @classmethod
    def from_history(cls, scenario: Scenario, door_counter_history: Dataset) -> EstimatedMnlPricing:
        """Fit value_scale and spread_fraction from the history's choices; arrivals from its visit counts."""
        from bakery_sim.estimate import fit_level_mnl

        fitted = fit_level_mnl(door_counter_history.choices, scenario)
        return cls(
            scenario=scenario,
            value_scale=fitted["value_scale"],
            spread_fraction=fitted["spread_fraction"],
            expected_arrivals=expected_arrivals_from_history(door_counter_history),
        )

    def prices(self, context: PricingContext) -> dict[OptionKey, PriceDecision]:
        stocked_options = [option for option, units in context.inventory.items() if units > 0]
        arrivals = self.expected_arrivals.get((context.day_of_week, context.hour), 0.0)
        chosen_levels = dict.fromkeys(stocked_options, 1.0)
        for option in stocked_options:  # coordinate search: improve one item while holding the others fixed
            chosen_levels[option] = max(
                self.scenario.price_ladder,
                key=lambda level, option=option: (
                    self._expected_revenue(context, {**chosen_levels, option: level}, arrivals),
                    level,  # ties go to the higher price
                ),
            )
        return {
            option: ladder_price(self.scenario, option[0], context.day_index, level)
            for option, level in chosen_levels.items()
        }

    def _expected_revenue(self, context: PricingContext, levels: dict[OptionKey, float], arrivals: float) -> float:
        """Expected revenue this hour if the stocked items are priced at the given ladder levels."""
        prices = {
            option: ladder_price(self.scenario, option[0], context.day_index, level).price
            for option, level in levels.items()
        }
        utilities = []
        for (product_id, age), price in prices.items():
            product = self.scenario.product(product_id)
            value = self.value_scale * product.appeal * product.base_price * self.day_old_value_share**age
            utilities.append((value - price) / (self.spread_fraction * product.base_price))
        weights = np.exp(np.array(utilities) - max(0.0, max(utilities, default=0.0)))
        leave_weight = np.exp(-max(0.0, max(utilities, default=0.0)))
        probabilities = weights / (leave_weight + weights.sum())
        return arrivals * float(np.dot(list(prices.values()), probabilities))
