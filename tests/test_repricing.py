"""Per-customer repricing: opt-in policies are called before every customer; hourly policies are untouched."""

import math
import statistics
import time
from pathlib import Path

from bakery_sim.config import load_scenario
from bakery_sim.example_policies import HistoricalProduction
from bakery_sim.interfaces import PriceDecision, PricingContext
from bakery_sim.pricing import FixedPricePolicy, HistoricalPricingPolicy, ladder_price
from bakery_sim.simulator import simulate

DAY_INDICES = [0, 1]
ACME_PATH = Path(__file__).resolve().parents[1] / "configs" / "acme.json"
SPEED_TEST_DAYS = 5
SPEED_TEST_REPEATS = 3
MAXIMUM_SLOWDOWN = 2.5
TOGGLE_AFTER_CUSTOMERS = 10


class RecordingPerCustomerPolicy(FixedPricePolicy):
    """Menu prices, called before every customer; remembers each context it was shown."""

    name = "recording_per_customer"
    reprice_every_customer = True

    def __init__(self) -> None:
        super().__init__()
        self.contexts: list[PricingContext] = []

    def prices(self, context: PricingContext) -> dict[tuple[str, int], PriceDecision]:
        self.contexts.append(context)
        return super().prices(context)


class ToggleLevelPerCustomerPolicy(RecordingPerCustomerPolicy):
    """Full price for the first customers of the day, then the 0.85 level for every item."""

    name = "toggle_level"

    def prices(self, context: PricingContext) -> dict[tuple[str, int], PriceDecision]:
        self.contexts.append(context)
        level = 1.0 if context.customers_served_today < TOGGLE_AFTER_CUSTOMERS else 0.85
        return {
            (product_id, age): ladder_price(context.scenario, product_id, context.day_index, level)
            for (product_id, age), units in context.inventory.items()
            if units > 0
        }


def run_days(scenario, policy):
    """Both days run with everything baked at opening, so shelf contents only change through sales."""
    return simulate(scenario, policy, DAY_INDICES, split="test", production_policy=HistoricalProduction(scenario))


def stocked_options(context: PricingContext) -> set[tuple[str, int]]:
    return {option for option, units in context.inventory.items() if units > 0}


def test_flagging_an_hourly_policy_changes_no_choice_and_no_inventory(small_scenario):
    hourly_policy = HistoricalPricingPolicy(small_scenario)
    flagged_class = type("FlaggedHistorical", (HistoricalPricingPolicy,), {"reprice_every_customer": True})
    flagged_policy = flagged_class(small_scenario)
    hourly_run = run_days(small_scenario, hourly_policy)
    flagged_run = run_days(small_scenario, flagged_policy)
    assert len(hourly_run.choices) > 0
    assert hourly_run.choices.equals(flagged_run.choices)
    assert hourly_run.inventory.equals(flagged_run.inventory)


def test_per_customer_policy_sees_every_customer_in_order(small_scenario):
    policy = RecordingPerCustomerPolicy()
    dataset = run_days(small_scenario, policy)
    visits = dataset.visits()
    for day_index in DAY_INDICES:
        day_contexts = [context for context in policy.contexts if context.day_index == day_index]
        day_visits = visits[visits["day_index"] == day_index].sort_values("visit_id")
        assert len(day_contexts) == len(day_visits) > 0
        assert [context.customers_served_today for context in day_contexts] == list(range(len(day_visits)))
        minutes = [context.minute for context in day_contexts]
        assert minutes == sorted(minutes)
        assert minutes == [math.floor(arrival) for arrival in day_visits["arrival_minute"]]
        assert [context.hour for context in day_contexts] == day_visits["hour"].tolist()


def test_per_customer_policy_sees_the_shelf_after_each_previous_customer(small_scenario):
    policy = RecordingPerCustomerPolicy()
    dataset = run_days(small_scenario, policy)
    bought_by_visit = dataset.visits().set_index("visit_id")["items_bought"]
    visit_ids = dataset.visits().sort_values("visit_id")
    for day_index in DAY_INDICES:
        day_contexts = [context for context in policy.contexts if context.day_index == day_index]
        day_visit_ids = visit_ids[visit_ids["day_index"] == day_index]["visit_id"].tolist()
        shelf_totals = [sum(context.inventory.values()) for context in day_contexts]
        for previous_total, next_total, visit_id in zip(shelf_totals, shelf_totals[1:], day_visit_ids, strict=False):
            assert previous_total - next_total == bought_by_visit[visit_id]
        assert shelf_totals[0] > shelf_totals[-1]


def parse_options(options: str) -> dict[str, float]:
    """'croissant@0:5.00;cookie@0:3.00' -> {'croissant@0': 5.0, 'cookie@0': 3.0}."""
    return {item.split(":")[0]: float(item.split(":")[1]) for item in options.split(";") if item}


def test_a_customers_whole_basket_uses_the_prices_set_before_they_started(small_scenario):
    dataset = run_days(small_scenario, ToggleLevelPerCustomerPolicy())
    prices_by_visit = {}
    for visit_id, visit_choices in dataset.choices.groupby("visit_id"):
        prices_seen_in_basket = {}
        for options in visit_choices["options"]:
            for option, price in parse_options(options).items():
                assert prices_seen_in_basket.setdefault(option, price) == price
        prices_by_visit[visit_id] = prices_seen_in_basket
    for day_index in DAY_INDICES:
        day_visit_ids = sorted(visit_id for visit_id in prices_by_visit if visit_id // 100_000 == day_index)
        first_prices = prices_by_visit[day_visit_ids[0]]
        toggled_prices = prices_by_visit[day_visit_ids[TOGGLE_AFTER_CUSTOMERS]]
        assert all(
            toggled_prices[option] < first_prices[option] for option in first_prices.keys() & toggled_prices.keys()
        )


def test_per_customer_prices_log_has_only_changed_options(small_scenario):
    policy = ToggleLevelPerCustomerPolicy()
    prices = run_days(small_scenario, policy).prices
    for day_index in DAY_INDICES:
        day_contexts = [context for context in policy.contexts if context.day_index == day_index]
        first_call, toggle_call = day_contexts[0], day_contexts[TOGGLE_AFTER_CUSTOMERS]
        day_prices = prices[prices["day_index"] == day_index]
        assert sorted(day_prices["minute"].unique()) == [first_call.minute, toggle_call.minute]
        first_rows = day_prices[day_prices["minute"] == first_call.minute]
        toggle_rows = day_prices[day_prices["minute"] == toggle_call.minute]
        assert set(zip(first_rows["product_id"], first_rows["age"], strict=True)) == stocked_options(first_call)
        assert set(zip(toggle_rows["product_id"], toggle_rows["age"], strict=True)) == stocked_options(toggle_call)
        assert (first_rows["price_level"] == 1.0).all() and (toggle_rows["price_level"] == 0.85).all()
        assert (toggle_rows["hour"] == toggle_call.hour).all()


def test_unchanged_per_customer_prices_are_logged_once_per_day(small_scenario):
    policy = RecordingPerCustomerPolicy()
    prices = run_days(small_scenario, policy).prices
    for day_index in DAY_INDICES:
        first_call = next(context for context in policy.contexts if context.day_index == day_index)
        day_prices = prices[prices["day_index"] == day_index]
        assert len(day_prices) == len(stocked_options(first_call))
        assert (day_prices["minute"] == first_call.minute).all()


def test_hourly_prices_log_has_the_hours_start_minute(small_scenario):
    prices = run_days(small_scenario, HistoricalPricingPolicy(small_scenario)).prices
    assert (prices["minute"] == (prices["hour"] - small_scenario.open_hour) * 60).all()
    assert prices["hour"].nunique() == len(small_scenario.open_hours)


def run_acme_days_seconds(policy) -> float:
    scenario = load_scenario(ACME_PATH)
    start_time = time.perf_counter()
    simulate(scenario, policy, list(range(SPEED_TEST_DAYS)), split="history")
    return time.perf_counter() - start_time


def test_per_customer_repricing_is_at_most_2_5_times_slower_than_hourly_on_acme():
    per_customer_class = type("PerCustomerMenu", (FixedPricePolicy,), {"reprice_every_customer": True})
    hourly_seconds = statistics.median(run_acme_days_seconds(FixedPricePolicy()) for _ in range(SPEED_TEST_REPEATS))
    per_customer_seconds = statistics.median(
        run_acme_days_seconds(per_customer_class()) for _ in range(SPEED_TEST_REPEATS)
    )
    print(f"hourly {hourly_seconds:.2f}s, per customer {per_customer_seconds:.2f}s")
    assert per_customer_seconds <= MAXIMUM_SLOWDOWN * hourly_seconds
