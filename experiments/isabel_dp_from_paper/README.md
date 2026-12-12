# Isabel: DP model 1 (from a paper)

Adapt a published perishable-pricing DP. Set `reprice_every_customer = True`, solve the DP once each morning, and look prices up before each customer. Learn demand from `door_counter` (or use `fit_price_aware_mnl`). Start from `starter.ipynb`; a worked per-item DP table is in `notebooks/experiments.ipynb`, section 6.
