# IEOR 145: dynamic pricing for a bakery

A synthetic Acme Bread simulator for our IEOR 145 project. We write a production policy (Stage 1: how much to bake) and a dynamic pricing policy (Stage 2: what to charge each hour), then score them on the same simulated customers.

**Plan and experiment questions:** [project doc](https://claude.ai/artifact/LcG7B8nQT2kfi8N5SjYxUu)

## Quickstart (teammates)
1. Open `notebooks/experiments.ipynb` locally, or in [Colab](https://colab.research.google.com/github/zhouhaitz/ieor145/blob/main/notebooks/experiments.ipynb) (its first cell clones the repo and installs requirements).
2. Run all (about 3 minutes). You get baselines, two worked examples, a comparison table, a profit vs. waste plot and a stress test.
3. Edit section 6 (`MyPricingPolicy`, `MyProductionPolicy`), run all again, and copy the table and plot into the report.

Locally: `pip install -r requirements.txt`, then open the notebook in Jupyter or VS Code (it works from the repo root or `notebooks/`). Headless: `python -c "import nbformat; from nbclient import NotebookClient; nb = nbformat.read('notebooks/experiments.ipynb', 4); NotebookClient(nb, kernel_name='python3').execute()"`.

## Write a policy
```python
class MyPricingPolicy:
    name = "my_pricing"
    def prices(self, context) -> dict[tuple[str, int], PriceDecision]: ...    # called once per open hour

class MyProductionPolicy:
    name = "my_production"
    def bake_quantities(self, context) -> dict[str, int]: ...                 # called once each morning
```
- Pricing `context`: `scenario`, `day_index`, `day_of_week`, `hour`, `inventory` (`{(product_id, age): units on the shelf}`). Return a price for every item in stock via `ladder_price(scenario, product_id, day_index, level)`; levels are 1.0, 0.85, 0.70, 0.55, 0.40 of the menu price.
- Production `context`: `scenario`, `day_index`, `day_of_week`, `available_product_ids`. Return units to bake (0 for anything not available).
- **History is not on the context:** pass `register` / `door_counter` (from `simulate_history(scenario).view(...)`) into your class's `__init__`, as the notebook does.
- **Always build prices with `ladder_price`.** A hand-built `PriceDecision` whose price does not match its level is rejected; errors name your policy and the fix.
- **Rules (honor system, not enforced):** use only the history (`register` = purchases; `door_counter` = purchases plus walk-outs, rows with `chosen_product_id == "none"`) and the menu (`scenario.products`, `scenario.price_ladder`, `scenario.open_hours`). Never read `scenario.customer_types`, `scenario.type_share` or the `truth` view: those are the hidden customer parameters. `MyopicMnlPolicy` is an oracle benchmark that does exactly that; do not imitate it.
- **Terms:** `level` = fraction of today's menu price (1.0 = full). `age` is always 0 here (nothing is sold day-old), but keys stay `(product_id, age)`. `inventory` lists every item, with 0 for items not on the shelf. Menu prices rise 5% from history day 30 (`ladder_price` includes it). `register.inventory` also has `baked_units` and `sellout_minute` (useful for censored demand).
- **Comparing:** use `compare_policies(..., baseline="fixed + historical bake")` and read `profit_gain_vs_baseline` (paired by seed, so far less noisy than overlapping means). 3 seeds while iterating, 5+ for the report.

## How the simulated bakery works
- **Arrivals:** a non-homogeneous Poisson process. The hourly shape comes from Google Popular Times, scaled to about 300 customers per day, times a random daily multiplier.
- **Basket:** each customer plans 1 + Poisson(1.1) picks.
- **Choice:** each pick is a multinomial logit choice: the in-stock item with the best value minus price, or leave without buying.
- **Value and spread:** value = s x appeal x price (s = 0.6, appeal 1.0 for all items) with logistic noise of 20% of price.
- **Menu:** 41 Acme items; the 3 challahs sell Friday to Sunday only. Nothing is sold day-old.
- **Baking:** everything is baked at opening (7:00), for every policy including the historical one.
- **Leftovers:** at close they fill Too Good To Go (TGTG) bags ($18 of items sold for $5.99, of which TGTG keeps about 34%, so Acme nets about $3.95 a bag; at most 8 a day); the rest is donated and earns nothing.
- **History vs. test:** 60 history days under the historical pricing (menu price, 30% off the last hour, promos, random deals), then 30 test days where your policies decide. Profit = revenue + TGTG revenue - 30% unit cost of everything baked.

## Sourced vs. assumed
| Input | Status |
| --- | --- |
| Menu items, prices, weekday availability | Sourced (Acme menu data; mostly Ferry Building online prices as a proxy) |
| Hourly traffic shape | Sourced (Google Popular Times) |
| Basket size 1 + Poisson(1.1) | Sourced (public bakery transaction log) |
| TGTG bag value $18, price $5.99 | Sourced (Acme Berkeley listing) |
| TGTG fee about 34% of the bag price | Sourced (NJ Legislature 2025: about $1.70 of a $5 bag) |
| Value scale s, spread fraction | Calibrated to report-card bands |
| Unit cost 30%, 300 customers/day, one customer type, equal appeal, 8 bags/day | Assumed |

Full list with links: [`docs/sources.md`](docs/sources.md).

## Repo layout
| Path | What it is |
| --- | --- |
| `notebooks/experiments.ipynb` | Start here: baselines, examples, your policies, comparison |
| `notebooks/generate_synthetic_data.ipynb` | Older 4-item baseline bakery, writes CSV zips |
| `bakery_sim/simulator.py` | `simulate_history`, `simulate_test` |
| `bakery_sim/interfaces.py` | Policy contexts and `PriceDecision` |
| `bakery_sim/pricing.py`, `example_policies.py` | Baseline and example policies, `ladder_price` |
| `bakery_sim/evaluate.py` | `compare_policies`, `scenario_variant` |
| `bakery_sim/estimate.py` | Fit the choice model from history |
| `bakery_sim/acme.py`, `calibrate.py` | Build and calibrate the Acme scenario |
| `configs/acme_inputs.json` / `acme.json` | Editable inputs / calibrated scenario (do not hand-edit `acme.json`) |
| `docs/sources.md`, `docs/data/` | Where every number comes from, raw data |
| `tests/` | Fast and slow checks |

## Commands
```
make check        # fast tests + lint (run after every change)
make check-all    # adds slow statistical tests and runs the notebooks

python -m bakery_sim generate --config configs/acme.json --out data/acme   # CSV zip of the history (one dataset: Acme has no carryover)

# Change an assumption: edit configs/acme_inputs.json (or constants in bakery_sim/acme.py), then
python -m bakery_sim build-acme --csv docs/data/acme_products_enriched.csv --base configs/baseline_inputs.json --out configs/acme_inputs.json
python -m bakery_sim calibrate --config configs/acme_inputs.json --write configs/acme.json --log docs/acme_calibration_log.csv --level-scales 0.5,0.6,0.7,0.8,0.9 --spread-scales 0.4,0.6,0.8,1.0 --basket-scales 1.0 --tune average_ticket,price_elasticity,purchase_rate
```
Never edit simulator outputs; change inputs and rerun.

## Limitations
- One customer type: no commuters vs. browsers, so no price discrimination by segment.
- Substitution follows the logit model (IIA): removing an item shifts demand to the others in proportion to their shares.
- Equal appeal for all items.
- Basket size does not depend on price or time of day.
- No within-day freshness: an item is as good at 4pm as at 7am.
- All TGTG bags sell, with no cannibalization of full-price sales.
- Unit cost of 30% is assumed. After TGTG's fee a bagged item recovers about 22% of its menu value, below unit cost, so over-baking is never free. TGTG's $89 annual fee (about $0.24 a day) is ignored.
- Prices are mostly Ferry Building online proxies, not Berkeley shelf prices.
- 300 customers per day is assumed.
- The basket-size source includes drinks.
