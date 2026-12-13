## Write-up (for the report)

**Rationale:** We adapted the dynamic pricing model from Zhao & Zheng (2000), which sells a fixed stock of a perishable product over a finite day, with customers arriving as a nonhomogeneous Poisson process. This fits a bakery: the morning bake is fixed, leftovers lose value at close, and traffic changes a lot by hour and by weekday. The plain paper model prices each item on its own, so it ignores that a discount on one item steals sales from the others. In our 41-item store this made it discount too much and lose \$169/day vs M1. We added a cannibalization cost to fix this.

**Model:** For each item and age $(i,a)$ we solve once each morning, in 1-minute slots $t = 0,\dots,599$, with $x$ units left:

$$V_t(x)=\max_{\ell}\Big\{\lambda_t\,q(\ell)\,\big[p(\ell)+V_{t+1}(x-1)\big]+\big(1-\lambda_t\,q(\ell)\big)\,V_{t+1}(x)-\lambda_t\,s(\ell)\Big\}$$

- $\lambda_t$: average arrivals per minute in that weekday and hour, counted from the 60 history days
- $q(\ell) = 1-\big(1-P(i,a\mid\ell)\big)^{1.92}$: chance that one customer buys the item at level $\ell$. $P$ comes from the price-aware MNL fitted on the door counter, with every other item on the shelf at its normal price, and 1.92 is the average number of picks per customer.
- $p(\ell)$: price on the 10% ladder
- $s(\ell)$: cannibalization, the revenue the other items lose per customer when this item moves from its normal price to $\ell$ (from the same MNL)
- Terminal value: $V_{600}(x) = 0$ if the item can't be sold tomorrow; otherwise $x$ times the average revenue per day-old unit in the history

Before each customer, the policy looks up $\ell^*(t, x)$ using the current minute and stock. A realistic version changes price tags only at the top of each hour, using the same table.

**Intuition:** Each item weighs selling a unit now at price $p(\ell)$ against keeping it for later customers, which is worth $V_{t+1}(x) - V_{t+1}(x-1)$. Lots of stock late in the day makes keeping a unit worth little, so the price drops. Little stock or a busy hour ahead makes it worth more, so the price stays high. The cannibalization term stops it from treating every discount sale as new money, because many of those buyers would have bought another item at full price.

**Result (5 test seeds, same customers and same newsvendor bake as M1):**

| Model | Profit/day | Gain vs M1 | Waste (units/day) | Sell-through |
|---|---|---|---|---|
| M1 static | \$2,019.52 | — | 80.6 | 0.79 |
| Section 6 DP stub | \$2,103.31 | +\$83.79 ± 22.17 | 78.5 | 0.81 |
| Zhao–Zheng, no cannibalization | \$1,850.25 | −\$169.27 ± 10.41 | 34.2 | 0.89 |
| **Zhao–Zheng + cannibalization** | **\$2,196.89** | **+\$177.37 ± 12.00** | **78.9** | **0.79** |
| Same, hourly price changes (realistic) | \$2,193.24 | +\$173.72 ± 11.24 | 78.6 | 0.79 |

The gain comes mostly from day-old pricing. M1 always sells day-old items at 50% off, but the DP usually prices them at 80–100%, because the fitted MNL shows customers still value day-old bread. Day-old revenue went from about \$218 to \$333 per day. Fresh items stay at menu price most of the day and get small markdowns only when stock is high for the time left. Waste stays about the same as M1. Without the cannibalization term, the DP cuts waste by more than half but gives away too much margin. So in a store with many items, accounting for substitution matters more than clearing stock.

**What a static rule would lose:** Changing prices only once an hour costs just \$3.65/day, so the DP doesn't need electronic price tags to work. Since most of the gain comes from day-old pricing, we also tried a static rule that keeps fresh items at menu price and sets day-old items to a fixed level. Day-old at 90% gives +\$145.40 ± 8.12/day (70%: +\$96, 80%: +\$131, 100%: +\$130). So the best simple static rule captures about 80% of the DP's gain, and full dynamic pricing adds only about \$32/day on top of it.

**Limitations:** The cannibalization weight (1.0) was chosen on seeds 11–12, not the test seeds. Other items are assumed to be at their normal price when each item's table is solved. The day-old value is a history average, and the 2-day-old levain has no MNL estimate, so it stays at 50% off.
