# Simulation design: a synthetic Acme Bread bakery

## Purpose and scope

We compare pricing models for a bakery: static price rules and dynamic programs (DP) that react to stock, time and customers. Real sales data are not available, so we simulate a bakery modelled on Acme Bread and score every model on the same simulated customers. Production is held fixed and shared: every pricing model uses the same morning bake, so differences in profit come from prices alone. Profit is revenue minus the cost of everything baked.

## How a simulated day works

1. **Morning bake.** Yesterday's unsold items that are still within their shelf life move to the shelf as day-old. The production policy then sets the one bake of the day at opening (7:00): on test days the newsvendor rule below, the same for every pricing model.
2. **Arrivals.** About 300 customers come through the day as a non-homogeneous Poisson process: hourly rates follow the Popular Times shape and are scaled by a random busy-day factor. Every customer's randomness is drawn before any price is set, so two pricing models face identical people.
3. **Prices.** The pricing policy sets a price for every (item, age) on the shelf: each open hour, or before each customer if it asks to.
4. **Picks.** A customer plans 1 + Poisson(1.1) picks. Each pick is a choice among the items in stock (fresh and day-old) or leaving, from the choice model below. Leaving ends the visit.
5. **Close (17:00).** Unsold items with shelf life left become day-old tomorrow. The rest is waste, valued at 0% of menu price.
6. **Scoring.** After 60 history days, models run 30 test days (preceded by 2 unscored warm-up days so day-old stock is realistic) on 5 seeds. We report profit gain over the static baseline, paired by seed.

## Assumptions

Labels: **SOURCED** (taken from data or a public source, listed in `docs/sources.md`), **ASSUMED** (our judgment, varied in experiments), **CALIBRATED** (tuned so the report card matches sourced bands).

### Products and shop

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Menu | 41 items, $1.55 to $12.70 | Acme product sheet; mostly Ferry Building online prices | SOURCED |
| Weekday availability | 3 challahs Fri to Sun, the rest daily | Catalog columns in the sheet | SOURCED |
| Shelf life | 27 items same day; 14 can be sold day-old (one for up to 2 days old) | Perishability column in the sheet | SOURCED |
| Unit cost | 30% of menu price | Common bakery food-cost target | ASSUMED |
| Hours | 7:00 to 17:00, every day | Acme Berkeley hours, simplified | ASSUMED |

### Customers

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Customers per day | about 300 (279 to 356 by weekday) | Average neighborhood bakery; weekday ratios from Popular Times | ASSUMED |
| Hourly shape | Popular Times for Acme and two similar bakeries | Google Popular Times | SOURCED |
| Busy-day factor | Gamma, mean 1, cv 0.15 | Day-to-day variation | ASSUMED |
| Planned picks | 1 + Poisson(1.1), mean 2.1 | Public bakery transaction log | SOURCED |
| Customer types | One (walk-in) | No segment data | ASSUMED |
| Item popularity | Seeded draw (seed 145); 90th over 10th percentile item about 3.5 | No sales by item | ASSUMED |
| Day-old value | A day-old item keeps r = 0.65 of a fresh item's value (r^a at age a) | Bakeries routinely sell day-old at about 50% off, so customers must value it at more than half of fresh; 0.65 sits above that. Results should be rerun at 0.50 and 0.80 as a sensitivity check (`scenario_variant(scenario, day_old_value_share=0.5)`, then `0.8`) | ASSUMED |
| Value scale | 0.65 of menu price | Tuned to the report card | CALIBRATED |
| Price spread | 0.20 of menu price | Tuned to the report card | CALIBRATED |

### Prices

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Price grid | 10% steps from menu price down | Fine enough for every historical and optimized discount | ASSUMED |
| History: day-old | 50% off | Common bakery practice | SOURCED |
| History: last hour | 30% off in the last 1 h | Plausible practice | ASSUMED |
| History: deals | 5 items for 2 hours on about 40% of days, 10 to 50% off | Gives prices that vary, so price response can be learned | ASSUMED |

### Production

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Bake | One batch at opening, no mid-day bakes | Simplest policy | ASSUMED |
| Test-day bake | Newsvendor: the 0.70 quantile of past fresh daily sales of that item on that weekday | Standard single-period rule for perishables under uncertain demand; one shared bake isolates pricing | ASSUMED |
| History bake | 1.2 times expected full-price demand | Leaves some leftovers | CALIBRATED |
| Waste | Valued at 0% of menu price | No resale channel | ASSUMED |

**Newsvendor rule.** For item $i$ on weekday $d$, bake

$$q_{i,d} = F_{i,d}^{-1}\left(\frac{p_i - c_i}{p_i\,}\right),$$

where $F_{i,d}$ is the distribution of past fresh daily sales (from the history's register), $p_i$ the menu price and $c_i$ the unit cost. The critical ratio (p_i - c_i) / p_i is underage cost (lost margin $p_i - c_i$) over underage plus overage cost (the unit cost $c_i$ of a unit that goes unsold, valued at 0), which is 0.70 here because $c_i = 30\%$ of $p_i$.

### Calibration and scoring

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Report-card bands | See validation table | Public benchmarks (ticket, items per purchase, elasticity) | SOURCED |
| Purchase rate and leftover bands | 60 to 90% and 5 to 20% | No public source | ASSUMED |
| History | 60 days, seed 145 | Enough prices to fit the choice model | ASSUMED |
| Test | 30 days, 5 seeds | Paired comparison | ASSUMED |

## Choice model

Each pick follows the price-aware multinomial logit of Lecture 20. Write a copy as (item $i$, age $a$) and its price as a level $\ell$ (price divided by menu price). If $S$ is the set of copies on the shelf, the probability of picking copy $(i,a)$ is

$$P(i,a) = \frac{\exp(\mu_{i,a} - \alpha\,\ell_{i,a})}{1 + \sum_{(k,b)\in S} \exp(\mu_{k,b} - \alpha\,\ell_{k,b})}, \qquad \mu_{i,a} = \frac{V_i\, r^a}{\mathit{f\,}}, \qquad \alpha = \frac{1}{\mathit{f\,}},$$

where the $1$ in the denominator is leaving. Here $V_i$ is the value scale (0.65) times the item's popularity, $r = 0.65$ is the day-old value share, and $f = 0.20$ is the spread of customer values as a fraction of menu price (`wtp_spread_fraction`), so $\alpha = 1/0.20$. See `docs/price_aware_mnl.md` for fitting and use in a DP.

## Validation

All numbers below come from the simulator on the 60-day history (seed 145).

| Metric | Simulated | Band | Result |
| --- | --- | --- | --- |
| `customers_per_day` | 313 | 200 to 450 | pass |
| `purchase_rate` | 0.884 | 0.6 to 0.9 | pass |
| `items_per_purchase` | 1.93 | 1.5 to 2.6 | pass |
| `average_ticket` | 11.7 | 5 to 14 | pass |
| `leftover_share` | 0.122 | 0.05 to 0.2 | pass |
| `busiest_hour_customers` | 46.5 | 0 to 60 | pass |
| `max_item_revenue_share` | 0.0647 | none | info |
| `hourly_shape_error` | 0.00975 | 0 to 0.02 | pass |
| `realized_hourly_shape_error` | 0.0149 | none | info |
| `price_elasticity` | 0.841 | 0.8 to 2 | pass |

**Choice model recovery.** Fitting the price-aware MNL to the door-counter choices gives $\alpha$ = 4.92 against a true 5.00 (1.6% off). For the 38 copies chosen at least 300 times, the worst error in $\mu$ is 0.14.

**Popularity.** At menu prices the 90th over 10th percentile item sells 3.4 times as many units (target 3.5). **Day-old sales.** The history sells 43 day-old units a day.

## Limitations

- One customer type: no commuters versus browsers, so no price discrimination by segment.
- Substitution follows the logit model (IIA): removing an item shifts demand to the others in proportion to their shares.
- Item popularity and the day-old value share (0.65) are synthetic; no sales data by item.
- No within-day freshness: an item is as good at 4pm as at 7am.
- The newsvendor bake ignores day-old stock already on the shelf, values an unsold fresh unit at 0 even when it could sell day-old, and learns from sales, which understate demand on sellout days.
- The static baseline (M1) sells day-old at 50% off, deeper than the 0.65 value customers place on it, so any policy that discounts day-old less beats the baseline on that alone; isolate day-old effects before crediting other rules.
- 300 customers a day and a 30% unit cost are assumed.
- Prices are mostly Ferry Building online proxies, not Berkeley shelf prices.
- The same hours every day, including weekends.
