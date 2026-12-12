"""Day-old stock: items carry over up to age shelf_life_days - 1, and every unit is accounted for."""

from dataclasses import replace

import pytest

from bakery_sim.interfaces import ProductionContext
from bakery_sim.pricing import FixedPricePolicy
from bakery_sim.simulator import simulate

SHELF_LIFE_DAYS = {"croissant": 1, "cookie": 2, "sourdough": 3, "baguette": 1}
DAILY_BAKE_UNITS = 150  # far above demand, so every product has leftovers to carry
DAY_INDICES = list(range(7))
DAY_OLD_LEVEL = 0.85  # high enough that day-old items often survive a second day


class FixedQuantityProduction:
    """Bakes the same quantity of every product on the menu each morning and records what it was shown."""

    name = "fixed_quantity"

    def __init__(self, units: int) -> None:
        self.units = units
        self.contexts: list[ProductionContext] = []

    def bake_quantities(self, context: ProductionContext) -> dict[str, int]:
        self.contexts.append(context)
        return dict.fromkeys(context.available_product_ids, self.units)


@pytest.fixture
def day_old_scenario(small_scenario):
    products = [
        replace(product, shelf_life_days=SHELF_LIFE_DAYS[product.product_id]) for product in small_scenario.products
    ]
    return small_scenario.with_overrides(products=products, carryover_enabled=True)


@pytest.fixture
def run(day_old_scenario):
    production_policy = FixedQuantityProduction(DAILY_BAKE_UNITS)
    dataset = simulate(
        day_old_scenario,
        FixedPricePolicy(day_old_level=DAY_OLD_LEVEL),
        DAY_INDICES,
        split="test",
        production_policy=production_policy,
    )
    return dataset, production_policy


def test_nothing_is_ever_sold_at_or_beyond_shelf_life(run):
    dataset, _ = run
    purchases = dataset.choices[dataset.choices["chosen_product_id"] != "none"]
    shelf_life = purchases["chosen_product_id"].map(SHELF_LIFE_DAYS)
    assert (purchases["chosen_age"] < shelf_life).all()
    assert (purchases["chosen_age"] > 0).any()


def test_each_product_and_age_is_its_own_inventory_row(run, day_old_scenario):
    inventory = run[0].inventory
    expected_rows_per_day = sum(SHELF_LIFE_DAYS.values())
    assert len(inventory) == expected_rows_per_day * len(DAY_INDICES)
    assert not inventory.duplicated(subset=["day_index", "product_id", "age"]).any()
    assert (inventory["age"] < inventory["product_id"].map(SHELF_LIFE_DAYS)).all()


def test_age_two_stock_exists_only_for_the_three_day_item(run):
    inventory = run[0].inventory
    age_two_stock = inventory[(inventory["age"] == 2) & (inventory["start_units"] > 0)]
    assert set(age_two_stock["product_id"]) == {"sourdough"}
    age_one_stock = inventory[(inventory["age"] == 1) & (inventory["start_units"] > 0)]
    assert set(age_one_stock["product_id"]) == {"cookie", "sourdough"}


def test_every_unit_is_accounted_for_by_day_product_and_age(run):
    inventory = run[0].inventory
    units_in = inventory["start_units"] + inventory["baked_units"]
    units_out = inventory["sold_units"] + inventory["wasted_units"] + inventory["carried_over_units"]
    assert (units_in == units_out).all()
    assert (inventory["baked_units"][inventory["age"] > 0] == 0).all()


def test_leftovers_age_by_one_day_and_the_last_sellable_age_does_not_carry_over(run):
    inventory = run[0].inventory.set_index(["day_index", "product_id", "age"])
    assert inventory["carried_over_units"].sum() > 0
    for (day_index, product_id, age), row in inventory.iterrows():
        if age == SHELF_LIFE_DAYS[product_id] - 1:
            assert row["carried_over_units"] == 0
        elif day_index + 1 in DAY_INDICES:
            assert inventory.loc[(day_index + 1, product_id, age + 1), "start_units"] == row["carried_over_units"]


def test_carryover_disabled_never_creates_day_old_stock(day_old_scenario):
    scenario = day_old_scenario.with_overrides(carryover_enabled=False)
    dataset = simulate(
        scenario, FixedPricePolicy(), DAY_INDICES, split="test", production_policy=FixedQuantityProduction(150)
    )
    assert (dataset.inventory["start_units"] == 0).all()
    assert (dataset.inventory["carried_over_units"] == 0).all()


def test_production_context_shows_yesterdays_carried_over_units_by_product_and_age(run):
    dataset, production_policy = run
    inventory = dataset.inventory
    assert production_policy.contexts[0].carried_over_stock == {}
    for day_index, context in zip(DAY_INDICES[1:], production_policy.contexts[1:], strict=True):
        yesterday = inventory[(inventory["day_index"] == day_index - 1) & (inventory["carried_over_units"] > 0)]
        expected = {(row.product_id, row.age + 1): row.carried_over_units for row in yesterday.itertuples(index=False)}
        assert expected
        assert context.carried_over_stock == expected
