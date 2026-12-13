## Write-up (for the report)

**Rationale:** We adapted the dynamic pricing model from Zhao & Zheng (2000, *Management Science* 46(3)), which sells a fixed stock of a perishable product over a finite day, with customers arriving as a nonhomogeneous Poisson process. This fits a bakery: the morning bake is fixed, leftovers lose value at close, and traffic changes a lot by hour and by weekday. The plain paper model prices each item on its own, so it ignores that a discount on one item steals sales from the others. In our 41-item store this made it discount too much and lose \$169/day vs M1. The paper itself lists batch demand and competition as missing pieces (§6), and those are exactly what we had to add. We added a cannibalization cost to fix this.

**Model:** Zhao & Zheng sell $Y$ units of one perishable product over a horizon of length $T$. Customers arrive as a nonhomogeneous Poisson process with rate $\lambda(t)$, and a customer arriving at time $t$ buys at price $p$ with probability $u(p,t)$. Their optimality equation (Eq. 1) is

$$-\frac{\partial J(y,t)}{\partial t}=\max_{p\in P}\ \lambda(t)\,u(p,t)\,\big[p-\Delta J(y,t)\big],\qquad \Delta J(y,t)=J(y,t)-J(y-1,t),$$

and §4.1 solves it on a time grid with $N \gg$ expected customers. We follow that recursion, written forward in time, with 1-minute steps ($N = 600$ steps against about 300 customers a day, so $\lambda_t \le 0.8$ per step). As a check on the paper's $N \gg$ customers guideline, 6-second steps ($N = 6{,}000$) changed profit by less than \$1/day (+\$177.64 vs +\$177.37). For each item and age $(i,a)$, once each morning:

$$V_t(x)=\max_{\ell}\Big\{\lambda_t\,q(\ell)\,\big[p(\ell)+V_{t+1}(x-1)\big]+\big(1-\lambda_t\,q(\ell)\big)\,V_{t+1}(x)-\lambda_t\,s(\ell)\Big\}$$

which is the same as $V_t(x)=V_{t+1}(x)+\max_\ell \lambda_t\big[q(\ell)\,(p(\ell)-\Delta V_{t+1}(x)) - s(\ell)\big]$, i.e., the paper's equation plus our $s(\ell)$ term.

| Paper | Our bakery |
|---|---|
| $\lambda(t)$, nonhomogeneous arrivals | Arrivals per step for each weekday and hour, counted from the 60 history days |
| $u(p,t)=1-F_t(p)$, buy probability | $q(\ell)=1-\big(1-P(i,a\mid\ell)\big)^{1.92}$ from the price-aware MNL fitted on the door counter, with other items at their normal price. 1.92 is picks per customer. |
| Discrete price set $P$ | 10% ladder, $p(\ell)=\ell\cdot$ menu price |
| Salvage value at the end (set to 0) | \$0 if the item can't be sold tomorrow, otherwise $x$ times the history's average revenue per day-old unit |
| One product, unit demand, no competition | Our additions: $s(\ell)$, the revenue other items lose per customer when this item moves to level $\ell$ (cannibalization), and 1.92 picks per customer |

Before each customer, the policy looks up $\ell^*(t, x)$. A realistic version changes price tags only at the top of each hour, using the same table. The paper itself points to restricting price changes to a few set times as common practice (§4).

**Intuition:** Each item weighs selling a unit now at price $p(\ell)$ against keeping it for later customers, which is worth $V_{t+1}(x) - V_{t+1}(x-1)$. Lots of stock late in the day makes keeping a unit worth little, so the price drops. Little stock or a busy hour ahead makes it worth more, so the price stays high. This matches the paper's Theorem 3 (the optimal price decreases with inventory). Our buy probabilities don't change over the day, so their Assumption 1 holds, and the price also falls over time for a fixed stock (Theorem 4). The cannibalization term stops it from treating every discount sale as new money, because many of those buyers would have bought another item at full price.

**Result (5 test seeds, same customers and same newsvendor bake as M1):**

| Model | Profit/day | Gain vs M1 | Waste (units/day) | Sell-through |
|---|---|---|---|---|
| M1 static | \$2,019.52 | — | 80.6 | 0.79 |
| Section 6 DP stub | \$2,103.31 | +\$83.79 ± 22.17 | 78.5 | 0.81 |
| Zhao–Zheng, no cannibalization (paper as is) | \$1,850.25 | −\$169.27 ± 10.41 | 34.2 | 0.89 |
| **Zhao–Zheng + cannibalization** | **\$2,196.89** | **+\$177.37 ± 12.00** | **78.9** | **0.79** |
| Same, hourly price changes (realistic) | \$2,193.24 | +\$173.72 ± 11.24 | 78.6 | 0.79 |

The gain comes mostly from day-old pricing. M1 always sells day-old items at 50% off, but the DP usually prices them at 80–100%, because the fitted MNL shows customers still value day-old bread. Day-old revenue went from about \$218 to \$333 per day. Fresh items stay at menu price most of the day and get small markdowns only when stock is high for the time left. Waste stays about the same as M1. Without the cannibalization term, the DP cuts waste by more than half but gives away too much margin. So in a store with many items, accounting for substitution matters more than clearing stock.

**What a static rule would lose:** Changing prices only once an hour costs just \$3.65/day, so the DP doesn't need electronic price tags to work. Since most of the gain comes from day-old pricing, we also tried a static rule that keeps fresh items at menu price and sets day-old items to a fixed level. Day-old at 90% gives +\$145.40 ± 8.12/day (70%: +\$96, 80%: +\$131, 100%: +\$130). So the best simple static rule captures about 80% of the DP's gain, and full dynamic pricing adds only about \$32/day on top of it. This agrees with the paper's point (§5.1, citing Gallego & van Ryzin) that when buyers' willingness to pay doesn't shift over time, dynamic pricing gains over the best single price are small, 2.4–7.3% in their examples.

**Limitations:** The cannibalization weight (1.0) was chosen on seeds 11–12, not the test seeds. Other items are assumed to be at their normal price when each item's table is solved. The day-old value is a history average, and the 2-day-old levain has no MNL estimate, so it stays at 50% off.
