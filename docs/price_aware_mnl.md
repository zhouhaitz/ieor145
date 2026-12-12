# Price-aware MNL for dynamic pricing

The simulator's customers follow the price-aware multinomial logit of Lecture 20 (slide 11, Udwani). This note defines it, says how it is fitted from history, and says how the dynamic program (DP) should use it. Code: `bakery_sim/estimate.py`.

## Model

Write the price of copy $(i,a)$ as a level $\ell_{i,a} = p_{i,a} / b_i$, with $b_i$ the item's menu price on that day (the Acme scenario has no menu price increase, so this is the base price). If $S$ is the set of copies on the shelf, one pick chooses copy $(i,a)$ with probability

$$
P(i,a \mid S) \;=\; \frac{\exp\!\big(\mu_{i,a} - \alpha\,\ell_{i,a}\big)}{1 + \sum_{(k,b)\in S} \exp\!\big(\mu_{k,b} - \alpha\,\ell_{k,b}\big)},
\qquad
P(\text{leave} \mid S) \;=\; \frac{1}{1 + \sum_{(k,b)\in S} \exp\!\big(\mu_{k,b} - \alpha\,\ell_{k,b}\big)}.
$$

| Symbol | Meaning |
| --- | --- |
| $i$, $a$ | product and age in days (0 fresh, 1 day-old, 2 two days old); $(i,a)$ is one "copy" |
| $\ell_{i,a}$ | price level: offered price divided by the product's current menu price |
| $\mu_{i,a}$ | popularity of the copy: its utility at level 0 (appeal, times $r^a$ for age $a$) |
| $\alpha$ | price sensitivity, shared by all copies |
| $S$ | copies on the shelf right now |
| the $1$ | leaving without buying (utility 0) |

True values in the simulator: $\mu_{i,a} = m_i \cdot \text{appeal}_i \cdot r^{a} / f$ and $\alpha = 1/f$, with $m_i$ the wtp multiplier, $r$ the day-old value share and $f$ the `wtp_spread_fraction`.

## Links to the lectures

- **Lecture 16:** one item has utility (value minus price) / spread plus logistic noise, so $P(\text{buy}) = 1/(1+e^{-(\mu-\alpha\ell)})$. The MNL is that with several items competing and leaving as the zero-utility option.
- **Lecture 20:** a price ladder is a set of (item, price) copies, each with its own $v = e^{\mu - \alpha p}$. Here the copies are (item, age) and the ladder enters through $\ell$.

## Fitting

With picks $n=1,\dots,N$, offered set $S_n$ and chosen copy $c_n$ (or leaving), maximize

$$
\max_{\mu,\,\alpha}\ \sum_{n=1}^{N} \Big[ u_{c_n} - \log\Big(1 + \sum_{(k,b)\in S_n} e^{u_{k,b}}\Big) \Big],\qquad u_{k,b} = \mu_{k,b} - \alpha\,\ell_{k,b},
$$

with $u_{c_n}=0$ when the customer left. The objective is concave; `fit_price_aware_mnl` uses an analytic gradient and L-BFGS-B, with $\mu\in[-20,20]$ (a copy never chosen would go to $-\infty$). Use the door-counter view: it keeps walk-outs. Fitting on the register view still gets $\alpha$ about right but pushes every $\mu$ to the $+20$ bound, because leaving is never observed. Prices must vary in the history, otherwise $\alpha$ is not identified.

**What the history covers.** Fresh items were offered mostly at levels 1.0 and 0.7 (last hour), and at 0.5–0.9 only on deal days; day-old items only at 0.5. So each day-old $\mu$ is pinned at 0.5, and prices below 0.5 rely on the shared $\alpha$ extrapolating. A copy never offered in the history (here the 2-day-old levain) has no $\mu$, and `purchase_probabilities` raises `KeyError` for it: price only copies in `model.mu`.

```python
from bakery_sim.estimate import fit_price_aware_mnl, purchase_probabilities
from bakery_sim.simulator import simulate_history

history = simulate_history(scenario).view("door_counter")
model = fit_price_aware_mnl(history.choices, scenario)
levels = {("croissant", 0): 1.0, ("sour-loaf", 0): 0.9, ("sour-loaf", 1): 0.5}  # levels on the 10% grid
probabilities = purchase_probabilities(model, levels)  # also has the key "none" for leaving
```

`true_price_aware_parameters(scenario)` returns the true model for recovery tests and benchmarks only, never inside a policy.

## Using it in the DP

Solve the DP once each morning into a table (state: stock and time; value and best level) and look prices up before each customer. Re-solving before every customer gives the same answer for a table indexed by customers left and stock, because the table already covers every state, and it is very slow: a test run has about 9,700 customers, versus 32 morning solves.
