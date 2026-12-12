# Experiments

One folder per teammate and model. Each has a `starter.ipynb` already wired to the repo: it loads the Acme scenario and the 60-day history, sets up the shared newsvendor bake and the M1 baseline, has a stub for your model, compares it with M1 on the 5 test seeds, and saves the standard output tables.

| Folder | Owner | Model |
| --- | --- | --- |
| `cayden_static_pricing/` | Cayden | Static rules (time-of-day, popular items, day-old by age) |
| `isabel_dp_from_paper/` | Isabel | DP from a published paper, repricing before every customer |
| `kami_dp_price_aware_mnl/` | Kami | DP on the Lecture 20 price-aware MNL fitted from history |
| `kami_cayden_statistics/` | Kami + Cayden | Paired comparison of all models, day-old sensitivity |

Rules: learn only from the history views (`register`, `door_counter`) and the menu; never read `scenario.customer_types`, `true_price_aware_parameters` or the `truth` view. Keep the shared newsvendor bake so differences come from pricing. `results/` folders are git-ignored; copy final tables or figures elsewhere in your folder to commit them. Clear notebook outputs before committing.
