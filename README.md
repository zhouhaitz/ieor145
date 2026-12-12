# IEOR 145: dynamic pricing for a bakery

A synthetic Acme Bread simulator for our IEOR 145 project. We write pricing policies and score them on the same simulated customers; production is fixed and shared (a newsvendor bake), so profit differences come from prices alone. The Too Good To Go resale bags of earlier versions were removed.

**Plan and experiment questions:** [project doc](https://claude.ai/artifact/LcG7B8nQT2kfi8N5SjYxUu)

## Quickstart
1. `pip install -r requirements.txt`, or open the notebook in [Colab](https://colab.research.google.com/github/zhouhaitz/ieor145/blob/main/notebooks/experiments.ipynb) (its first cell clones the repo).
2. Open `notebooks/experiments.ipynb` and run all (about 1 minute). It loads the history, runs the M1 baseline and three static rule examples, fits the price-aware MNL, runs a per-customer DP stub and compares everything.
3. Build your own model in your folder under [`experiments/`](experiments/README.md) (one per teammate and model); each has a `starter.ipynb` wired to the repo.
4. Compare it with M1 there (the starter does this), and save the standard tables for the report.

The notebook runs from the repo root or from `notebooks/`. Check the repo with `make check`.

## Write a pricing policy
```python
class MyPricing:
    name = "my_pricing"
    def prices(self, context) -> dict[tuple[str, int], PriceDecision]: ...
```
- **Hourly (default):** `prices` is called at the start of each open hour. `context` has `scenario`, `day_index`, `day_of_week`, `hour` and `inventory` (`{(product_id, age): units on the shelf}`).
- **Per customer:** set the class attribute `reprice_every_customer = True` (exactly `True` or `False`; anything else raises) and `prices` is called before every customer. `context` also has `minute` (since opening) and `customers_served_today`. Solve any DP once each morning and only look it up here (see section 6 of the notebook).
- Return a decision for every item in stock, built with `ladder_price(scenario, product_id, day_index, level)`. Levels are fractions of the menu price on a 10% grid (1.0, 0.9, ..., 0.1). A hand-built `PriceDecision` that does not match its level is rejected, and the error names your policy.
- **Static rules:** `RuleBasedPricing([PriceRule(level, hours, product_ids, ages)])` sets a level for matching hours, items and ages (the deepest discount wins; no match means menu price). `day_old_by_age_rules(discount_per_day)` discounts day-old items by age. `FixedPricePolicy` is the M1 baseline: menu price, day-old at the history's 50% off. Open hours are 7–16; filters must be lists. Note: 50% off day-old is deeper than the 65% value customers place on it, so any policy that discounts day-old less beats M1 on that alone; isolate the effect of other rules by also comparing a variant that only changes the day-old price.
- **Rules of the game (honor system):** use only the history (`register` = purchases; `door_counter` = purchases plus walk-outs) and the menu (`scenario.products`, `scenario.price_ladder`, `scenario.open_hours`). Never read `scenario.customer_types` or the `truth` view: those are the hidden customer parameters.
- Pass history into your class's `__init__`; the context does not carry it.
- **Compare** with `compare_policies(scenario, entries, seeds=DEFAULT_TEST_SEEDS, baseline="M1 static")` and read `profit_gain_vs_baseline` (paired by seed, far less noisy than overlapping means).

## Price-aware MNL kit
`fit_price_aware_mnl(door_counter.choices, scenario)` fits one value `mu` per (item, age) and a shared price sensitivity `alpha` by maximum likelihood. `purchase_probabilities(model, offered_levels)` gives the chance of each offered copy (and of leaving) at the given price levels. The model, the fit and how to use it in a DP are in [`docs/price_aware_mnl.md`](docs/price_aware_mnl.md).

## How the simulated bakery works
41 Acme items, about 300 customers a day on the Popular Times hourly shape, each planning 1 + Poisson(1.1) picks, each pick a price-aware MNL choice among the items in stock (fresh and day-old) or leaving. Unsold items with shelf life left are sold day-old tomorrow; the rest is waste and earns $0. Every assumption, its justification and whether it is sourced, assumed or calibrated are in [`docs/simulation_design.md`](docs/simulation_design.md), with sources in [`docs/sources.md`](docs/sources.md).

## Standard output
`run_summary(dataset, scenario)` turns one run into four tables: `purchases`, `sales_by_hour`, `inventory` and `daily_totals`. `save_run_summary(summary, directory)` writes them as CSVs; share those so everyone's results have the same format.

## Commands
```
make check        # lint + fast tests (run after every change)
make check-all    # adds slow statistical tests and runs the notebooks (a few minutes)

python -m bakery_sim generate --config configs/acme.json --out data/acme    # CSV zip of the history
python -m bakery_sim design-doc --config configs/acme.json --out docs/simulation_design.md

# Change an assumption: edit configs/acme_inputs.json (or constants in bakery_sim/acme.py), then
python -m bakery_sim build-acme --csv docs/data/acme_products_enriched.csv --base configs/baseline_inputs.json --out configs/acme_inputs.json
python -m bakery_sim calibrate --config configs/acme_inputs.json --write configs/acme.json --log docs/acme_calibration_log.csv --level-scales 0.5,0.55,0.6,0.65,0.7,0.8 --spread-scales 0.6,0.8,1.0 --basket-scales 1.0 --tune average_ticket,price_elasticity,purchase_rate   # also recorded in the _comment of configs/acme.json
python -m bakery_sim design-doc --config configs/acme.json --out docs/simulation_design.md   # then refresh the design doc
```
Never edit simulator outputs or `configs/acme.json` by hand; change inputs and rerun. `notebooks/generate_synthetic_data.ipynb` is the older 4-item baseline bakery.

## Limitations
- One customer type: no commuters versus browsers, so no price discrimination by segment.
- Substitution follows the logit model (IIA): removing an item shifts demand to the others in proportion to their shares.
- Item popularity and the day-old value share (0.65) are synthetic; there is no sales data by item.
- No within-day freshness: an item is as good at 4pm as at 7am.
- The newsvendor bake ignores day-old stock already on the shelf.
- 300 customers a day and a 30% unit cost are assumed.
- Prices are mostly Ferry Building online proxies, not Berkeley shelf prices.
- The same hours every day, including weekends.
