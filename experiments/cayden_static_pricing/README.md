# Cayden: static pricing models

Build 2-3 static strategies with `RuleBasedPricing` / `PriceRule` (hours x items x ages -> level; deepest discount wins): happy-hour discounts (vary 10-20%), discounts on `popular_items(register)`, day-old discounts by age (`day_old_by_age_rules`). Open hours are 7-16; levels on the 10% grid. Start from `starter.ipynb`. M1 sells day-old at 50% off, so isolate day-old effects before crediting other rules.
