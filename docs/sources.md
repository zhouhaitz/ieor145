# Sources for every input

Status: **SOURCED** (link), **ASSUMPTION** (reasoned; varied in experiments), **CALIBRATED** (tuned so outputs match sourced targets), **TO SOURCE**.
Rule: only CALIBRATED inputs are ever tuned, and only by changing inputs and rerunning the generator. Outputs are never edited.

## Inputs
| Input | Value | Status | Source / reasoning |
| --- | --- | --- | --- |
| Croissant price | $5.00 | SOURCED | SF bakery croissant average $5.80, range $4.00–$7.70 ([Square](https://squareup.com/us/en/menu-pricing/bakery-and-coffee-shop-prices-in-san-francisco)); East Bay neighborhood shops slightly lower |
| Cookie price | $3.50 | SOURCED | Starter Bakery salted chocolate chip $3.50 ([Toast](https://www.toasttab.com/local/order/starterbakery-rockridge/item-espresso-cappuccino_544b85bc-5948-4c55-a4be-2e235cd72b2a)); Berkeley cafés $2.50–$3.00 ([Toast](https://www.toasttab.com/local/berkeley-ca-restaurants/dish/cookies)) |
| Sourdough price | $7.00 | SOURCED | Arizmendi classic sourdough round $6.25 ([menu](https://store.arizmendibakery.com/menu-today)) |
| Baguette price | $4.50 | SOURCED | Starter Bakery baguette $4.00 ([Toast](https://www.toasttab.com/local/order/starterbakery-rockridge/item-croissant-ham-and-cheese-twice-baked_2d76d16b-fa7f-4e67-a3bd-2af45efa82f6)); Bouchon $5.50 |
| Unit cost | 30% of price | SOURCED | Toast: 30% food cost is the common bakery target ([Toast](https://pos.toasttab.com/blog/on-the-line/bakery-menu-pricing)) |
| Sourdough shelf life | 2 days (sold day-old on day 2) | SOURCED | Acme: consume within 3 days ([Acme](https://acmebread.com/contact)) |
| Pastries, baguette shelf life | 1 day | ASSUMPTION | Stale within a day |
| Hours | 7am–5pm | SOURCED | Acme Berkeley Mon–Wed & Sat 7am–4pm, Thu–Fri 7am–5pm; Arizmendi Emeryville to ~7pm; traffic falls off after 4pm in all three (Popular Times) |
| Hourly traffic shape by day | `observed_hourly_shape` | SOURCED | Google Popular Times for Acme (San Pablo), Fournée, Arizmendi Emeryville, read 2026-11-24 → `docs/data/popular_times_raw.json`, derived by `docs/data/derive_popular_times_targets.py` |
| Relative daily volume | Fri +7%, Sat +19%, Sun +1% vs. mid-week | SOURCED | Same Popular Times data (bars share one scale per bakery) |
| Customers per mid-week day | 300 | ASSUMPTION | Average successful neighborhood bakery; varied |
| Day-to-day variability (cv) | 0.15 | ASSUMPTION | Varied in experiment Q2 |
| Salvage value (4-item baseline only; Acme earns $0) | 1/3 of price | SOURCED | Discount surprise-bag apps sell leftovers at about 1/3 of retail (Axios, 2025-11-12). The Acme scenario earns nothing for waste; the resale bag channel was removed |
| Day-old value share (share of value an item keeps on day 2) | commuter 0.50, regular 0.65, bargain 0.80 | ASSUMPTION | Applies to any item sold day-old (only sourdough today); to be replaced by survey answers; varied in experiment Q5 |
| Customer-type hourly shapes | see config | ASSUMPTION | Commuter early, regular midday, bargain late; type shares are then CALIBRATED so the total matches Popular Times |
| Willingness to pay, spread, basket sizes | see config | CALIBRATED | Start from `configs/baseline_inputs.json`; scales tuned so report-card metrics land in the bands below; ties go to scales nearest 1 (log: `docs/calibration_log.csv`) |
| Past pricing: day-old | Day-old items at 50% of price | SOURCED | Same sources as above ([Star Tribune](https://www.startribune.com/bargain-bakeries-rise-again/19280494), [Baker's Journal](https://www.bakersjournal.com/the-final-proof-november-2015-6388/)) |
| Past pricing: other | End of day last hour at 70%; no weekday promo; no menu increase; a deal on 5 items for 2 hours on 40% of days at 90/80/70/60/50% | ASSUMPTION | Plausible practice; no data on the real bakery's deals |

## Report-card targets (what calibration aims for)
| Metric | Band | Status | Source / reasoning |
| --- | --- | --- | --- |
| Hourly traffic shape error (model's expected share vs. Popular Times, max abs.) | ≤ 0.02 | SOURCED | Popular Times shape above |
| Price elasticity (all fresh prices −15%, arc elasticity of units) | 0.8–2.0 | SOURCED lower bound | Category elasticity for food away from home ≈ 0.81 ([Andreyeva et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC2804646)); a single bakery is at least that elastic because customers can switch stores. Upper bound is an assumption |
| Items per purchase | 1.2–2.2 | SOURCED | Café/bakery visits: 1–2 items ([DojoBusiness](https://dojobusiness.com/blogs/news/coffee-shop-average-ticket)); bakeries skew higher (loaf + pastry) |
| Average ticket (baked goods only, no drinks) | $5–$14 | SOURCED | Coffee-shop ticket $7.81–$12 incl. drinks ([DojoBusiness](https://dojobusiness.com/blogs/news/coffee-shop-average-ticket)) |
| Purchase rate (walk-ins who buy) | 60–90% | ASSUMPTION | No public source found; varied |
| Leftover share of baked units | 5–20% | ASSUMPTION | "Typical bakery with leftovers"; a bakery that bakes for the full day always has some surplus |
| Busiest-hour customers | ≤ 60 | ASSUMPTION | About one customer per minute at a single register |
| Largest item revenue share | ≤ 50% | ASSUMPTION | Balanced four-item menu |

The Too Good To Go resale bags that earlier versions had were removed from the simulator; waste now earns $0.

## Context (not an input)
Net profit margins for food businesses run about 3–5% (range 0–15%) ([Toast](https://pos.toasttab.com/blog/on-the-line/7-critical-restaurant-benchmarks)). Our profit metric counts ingredient cost only (no labor or rent), so it is a contribution margin, much higher than net margin.

## Acme scenario (`configs/acme_inputs.json`, built by `python -m bakery_sim build-acme`)
Built from `docs/data/acme_products_enriched.csv` (101 rows; 41 used) and `configs/baseline_inputs.json`. Nothing is hand-edited.

| Input | Value | Status | Source / reasoning |
| --- | --- | --- | --- |
| Product list | 41 rows with a reference price and `PM_Order_Only` = 0 | SOURCED | The CSV; 58 rows have no price and 2 are afternoon-order-only, so they are dropped |
| Base price | `Reference_Price_USD` to the cent ($1.55–$12.70) | SOURCED | Price channel of the 41 used rows: 36 Ferry Building online (another location, so a proxy), 3 Berkeley signs (the challahs, date unverified), 2 Neon delivery (whole wheat loaf, sweet baguette; delivery proxy) |
| Weekday availability | Days whose `Catalog_*` column is 1 | SOURCED | Explicit catalog schedule in the CSV; 3 items (the challahs) are Fri–Sun only, 38 are every day |
| Unit cost | 30% of base price | ASSUMPTION | Common bakery food-cost target ([Toast](https://pos.toasttab.com/blog/on-the-line/bakery-menu-pricing)) |
| Shelf life | `Perishability_Days` from the CSV (27 items 1 day, 13 items 2 days, Hella Wet Seeded Levain 3 days) | SOURCED | The enriched CSV's perishability columns |
| Item popularity | Per-item appeal from `draw_appeals`: seeded N(0,1) draws (seed 145) scaled so the 90th-percentile item has 3.5 times the choice weight of the 10th-percentile item at menu price | ASSUMPTION | Seeded synthetic heterogeneity; no sales data by item. Ratio, seed, value scale (0.65) and spread fraction (0.2) are `build-acme` flags and recorded in the config `_comment` |
| Customer types | One type, "walk-in", all shares 1.0 | ASSUMPTION | No data on segments; the old commuter/regular/bargain split was itself an assumption |
| Willingness-to-pay multiplier (value scale) | 0.65 for every item | CALIBRATED | Calibration scales it so report-card metrics land in band (log: `docs/acme_calibration_log.csv`) |
| WTP spread fraction | 0.20 of price | CALIBRATED | Starting guess 0.25, tuned by calibration (`wtp_spread` is ignored when the fraction is set) |
| Day-old value share | 0.65 for the walk-in type | ASSUMPTION | Bakeries commonly sell day-old goods at about 50% off ([Star Tribune](https://www.startribune.com/bargain-bakeries-rise-again/19280494), [Baker's Journal](https://www.bakersjournal.com/the-final-proof-november-2015-6388/)); customers value a day-old item above its sale price |
| Price grid | 1.0, 0.9, ..., 0.1 of base price | ASSUMPTION | Ten steps of 10%, fine enough to represent every historical and optimized discount |
| Planned basket size | 1 + Poisson(1.1), mean 2.1 items | SOURCED | Real bakery transaction log: 6,614 transactions over 161 days, about 2.1 items per transaction including drinks, Sundays about 2.6 ([analysis](https://tastycanofmalk.github.io/projects/bakerySales.html), Kaggle "transactions from a bakery") |
| Items-per-purchase band | 1.5–2.6 (replaces 1.2–2.2) | SOURCED | Same transaction log: about 2.1 on weekdays, 2.6 on Sundays |
| Largest-item revenue share target | removed | ASSUMPTION | Not meaningful with 41 items |
| Hourly shapes | Mon–Fri mean and Sat/Sun mean of `observed_hourly_shape`, normalized | SOURCED | Google Popular Times (see above) |
| Bake schedule | One batch per item at opening, share 1.0 | ASSUMPTION | Simplest policy; no mid-day bakes |
| Bake quantities | 20 per available item, 0 otherwise | CALIBRATED | Placeholder; calibration replaces it |
| Carryover | On | ASSUMPTION | Items with a shelf life above one day are sold the next day at a discount; unsold items past shelf life are wasted and earn nothing (salvage 0) |
| Past pricing: day-old | Day-old items at 50% of price | SOURCED | Same sources as above ([Star Tribune](https://www.startribune.com/bargain-bakeries-rise-again/19280494), [Baker's Journal](https://www.bakersjournal.com/the-final-proof-november-2015-6388/)) |
| Past pricing: other | End of day last hour at 70%; no weekday promo; no menu increase; a deal on 5 items for 2 hours on 40% of days at 90/80/70/60/50% | ASSUMPTION | Plausible practice; no data on the real bakery's deals |
| Seed, dates, hours, daily customers, day-to-day variability, supply ratio | Copied from baseline | see baseline rows | Unchanged |
