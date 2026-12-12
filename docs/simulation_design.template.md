# Simulation design: a synthetic Acme Bread bakery

## Purpose and scope

We compare pricing models for a bakery: static price rules and dynamic programs (DP) that react to stock, time and customers. Real sales data are not available, so we simulate a bakery modelled on Acme Bread and score every model on the same simulated customers. Production is held fixed and shared: every pricing model uses the same morning bake, so differences in profit come from prices alone. Profit is revenue minus the cost of everything baked.

## How a simulated day works

1. **Morning bake.** Yesterday's unsold items that are still within their shelf life move to the shelf as day-old. The production policy then sets the one bake of the day at opening ({open_hour}:00): on test days the newsvendor rule below, the same for every pricing model.
2. **Arrivals.** About {customers_per_day} customers come through the day as a non-homogeneous Poisson process: hourly rates follow the Popular Times shape and are scaled by a random busy-day factor. Every customer's randomness is drawn before any price is set, so two pricing models face identical people.
3. **Prices.** The pricing policy sets a price for every (item, age) on the shelf: each open hour, or before each customer if it asks to.
4. **Picks.** A customer plans 1 + Poisson({extra_picks_mean}) picks. Each pick is a choice among the items in stock (fresh and day-old) or leaving, from the choice model below. Leaving ends the visit.
5. **Close ({close_hour}:00).** Unsold items with shelf life left become day-old tomorrow. The rest is waste, valued at {salvage_percent}% of menu price.
6. **Scoring.** After {history_days} history days, models run {test_days} test days (preceded by {warm_up_days} unscored warm-up days so day-old stock is realistic) on {test_seed_count} seeds. We report profit gain over the static baseline, paired by seed.

## Assumptions

Labels: **SOURCED** (taken from data or a public source, listed in `docs/sources.md`), **ASSUMED** (our judgment, varied in experiments), **CALIBRATED** (tuned so the report card matches sourced bands).

### Products and shop

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Menu | {product_count} items, ${price_minimum} to ${price_maximum} | Acme product sheet; mostly Ferry Building online prices | SOURCED |
| Weekday availability | {limited_day_product_count} challahs Fri to Sun, the rest daily | Catalog columns in the sheet | SOURCED |
| Shelf life | {same_day_product_count} items same day; {day_old_product_count} can be sold day-old (one for up to {longest_day_old_age} days old) | Perishability column in the sheet | SOURCED |
| Unit cost | {unit_cost_percent}% of menu price | Common bakery food-cost target | ASSUMED |
| Hours | {open_hour}:00 to {close_hour}:00, every day | Acme Berkeley hours, simplified | ASSUMED |

### Customers

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Customers per day | about {customers_per_day} ({customers_per_day_lowest} to {customers_per_day_highest} by weekday) | Average neighborhood bakery; weekday ratios from Popular Times | ASSUMED |
| Hourly shape | Popular Times for Acme and two similar bakeries | Google Popular Times | SOURCED |
| Busy-day factor | Gamma, mean 1, cv {busy_factor_cv} | Day-to-day variation | ASSUMED |
| Planned picks | 1 + Poisson({extra_picks_mean}), mean {planned_picks_mean} | Public bakery transaction log | SOURCED |
| Customer types | One (walk-in) | No segment data | ASSUMED |
| Item popularity | Seeded draw (seed {popularity_seed}); 90th over 10th percentile item about {popularity_ratio_target} | No sales by item | ASSUMED |
| Day-old value | A day-old item keeps r = {day_old_value_share} of a fresh item's value (r^a at age a) | Bakeries routinely sell day-old at about 50% off, so customers must value it at more than half of fresh; 0.65 sits above that. Results should be rerun at 0.50 and 0.80 as a sensitivity check (`scenario_variant(scenario, day_old_value_share=0.5)`, then `0.8`) | ASSUMED |
| Value scale | {value_scale} of menu price | Tuned to the report card | CALIBRATED |
| Price spread | {spread_fraction} of menu price | Tuned to the report card | CALIBRATED |

### Prices

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Price grid | {price_step_percent}% steps from menu price down | Fine enough for every historical and optimized discount | ASSUMED |
| History: day-old | {day_old_percent_off}% off | Common bakery practice | SOURCED |
| History: last hour | {end_of_day_percent_off}% off in the last {end_of_day_hours} h | Plausible practice | ASSUMED |
| History: deals | {deal_item_count} items for {deal_hours} hours on about {deal_day_percent}% of days, {deal_smallest_percent_off} to {deal_largest_percent_off}% off | Gives prices that vary, so price response can be learned | ASSUMED |

### Production

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Bake | One batch at opening, no mid-day bakes | Simplest policy | ASSUMED |
| Test-day bake | Newsvendor: the 0.70 quantile of past fresh daily sales of that item on that weekday | Standard single-period rule for perishables under uncertain demand; one shared bake isolates pricing | ASSUMED |
| History bake | {supply_ratio} times expected full-price demand | Leaves some leftovers | CALIBRATED |
| Waste | Valued at {salvage_percent}% of menu price | No resale channel | ASSUMED |

**Newsvendor rule.** For item $i$ on weekday $d$, bake

$$q_{i,d} = F_{i,d}^{-1}\left(\frac{p_i - c_i}{p_i\,}\right),$$

where $F_{i,d}$ is the distribution of past fresh daily sales (from the history's register), $p_i$ the menu price and $c_i$ the unit cost. The critical ratio (p_i - c_i) / p_i is underage cost (lost margin $p_i - c_i$) over underage plus overage cost (the unit cost $c_i$ of a unit that goes unsold, valued at 0), which is 0.70 here because $c_i = {unit_cost_percent}\%$ of $p_i$.

### Calibration and scoring

| Assumption | Value | Why | Label |
| --- | --- | --- | --- |
| Report-card bands | See validation table | Public benchmarks (ticket, items per purchase, elasticity) | SOURCED |
| Purchase rate and leftover bands | 60 to 90% and 5 to 20% | No public source | ASSUMED |
| History | {history_days} days, seed {history_seed} | Enough prices to fit the choice model | ASSUMED |
| Test | {test_days} days, {test_seed_count} seeds | Paired comparison | ASSUMED |

## Choice model

Each pick follows the price-aware multinomial logit of Lecture 20. Write a copy as (item $i$, age $a$) and its price as a level $\ell$ (price divided by menu price). If $S$ is the set of copies on the shelf, the probability of picking copy $(i,a)$ is

$$P(i,a) = \frac{\exp(\mu_{i,a} - \alpha\,\ell_{i,a})}{1 + \sum_{(k,b)\in S} \exp(\mu_{k,b} - \alpha\,\ell_{k,b})}, \qquad \mu_{i,a} = \frac{V_i\, r^a}{\mathit{f\,}}, \qquad \alpha = \frac{1}{\mathit{f\,}},$$

where the $1$ in the denominator is leaving. Here $V_i$ is the value scale ({value_scale}) times the item's popularity, $r = {day_old_value_share}$ is the day-old value share, and $f = {spread_fraction}$ is the spread of customer values as a fraction of menu price (`wtp_spread_fraction`), so $\alpha = 1/{spread_fraction}$. See `docs/price_aware_mnl.md` for fitting and use in a DP.

## Validation

All numbers below come from the simulator on the {history_days}-day history (seed {history_seed}).

{report_card_table}

**Choice model recovery.** Fitting the price-aware MNL to the door-counter choices gives $\alpha$ = {fitted_alpha} against a true {true_alpha} ({alpha_error_percent}% off). For the {well_observed_copy_count} copies chosen at least {minimum_choices_for_mu_check} times, the worst error in $\mu$ is {worst_mu_error}.

**Popularity.** At menu prices the 90th over 10th percentile item sells {popularity_ratio_measured} times as many units (target {popularity_ratio_target}). **Day-old sales.** The history sells {day_old_units_per_day} day-old units a day.

## Limitations

- One customer type: no commuters versus browsers, so no price discrimination by segment.
- Substitution follows the logit model (IIA): removing an item shifts demand to the others in proportion to their shares.
- Item popularity and the day-old value share ({day_old_value_share}) are synthetic; no sales data by item.
- No within-day freshness: an item is as good at 4pm as at 7am.
- The newsvendor bake ignores day-old stock already on the shelf, values an unsold fresh unit at 0 even when it could sell day-old, and learns from sales, which understate demand on sellout days.
- The static baseline (M1) sells day-old at 50% off, deeper than the {day_old_value_share} value customers place on it, so any policy that discounts day-old less beats the baseline on that alone; isolate day-old effects before crediting other rules.
- {customers_per_day} customers a day and a {unit_cost_percent}% unit cost are assumed.
- Prices are mostly Ferry Building online proxies, not Berkeley shelf prices.
- The same hours every day, including weekends.
