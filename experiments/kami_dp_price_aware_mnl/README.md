# Kami: DP model 2 (lecture, price-aware MNL)

Fit the Lecture 20 model with `fit_price_aware_mnl(door_counter.choices, scenario)` (mu per item and age, shared alpha) and use `purchase_probabilities(model, levels)` inside the DP. Reprice before every customer; solve once each morning. Math and caveats (history only priced day-old at 50% off): `docs/price_aware_mnl.md`. Start from `starter.ipynb`.
