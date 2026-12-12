"""
MNL estimation by maximum likelihood (Lectures 14-15).

Utility (w_j * r**age - p)/sigma = beta_j * r**age - alpha * p with beta_j = w_j/sigma, alpha = 1/sigma,
and r = share of value a day-old item keeps. The log-likelihood is concave in (beta, alpha) for fixed r;
all three are fitted jointly with an analytic gradient. Fitted values are mapped back to dollars
(w, sigma) and r to compare with the scenario's true inputs (the recovery check).
fit_level_mnl is the Acme variant: one customer type, fresh items only, utility
(s * appeal_j * b_j - p) / (f * b_j) = c * appeal_j - d * (p / b_j) with c = s / f and d = 1 / f, so the
log-likelihood is concave in (c, d); picks are parsed with a vectorized, deduplicated parser to handle
hundreds of thousands of picks. Each row of choices.csv is one pick: the options on the shelf (with prices) and what was
chosen, where leaving has utility zero. A tiny ridge on beta keeps estimates finite when
the data contain no walk-outs (register view), which is exactly the case that misleads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from bakery_sim.config import Scenario
from bakery_sim.dataset import Dataset
from bakery_sim.interfaces import NO_PURCHASE, OPTION_SEPARATOR, OptionKey
from bakery_sim.pricing import current_menu_price

MIN_PRICE_COEFFICIENT = 1e-3  # alpha = 1/sigma lower bound, so sigma stays finite
BETA_RIDGE_PENALTY = 1e-5  # per-row ridge on beta; negligible when walk-outs are observed
MAX_ITERATIONS = 2000
GRADIENT_TOLERANCE = 1e-9
PARAMETERS = ["w", "sigma", "day_old_value_share"]
DAY_OLD_SHARE_BOUNDS = (0.01, 1.5)  # search range for r; true values lie in (0, 1]


def parse_options(options: str) -> dict[tuple[str, int], float]:
    """'croissant@0:5.00;sourdough@1:3.85' -> {('croissant', 0): 5.0, ('sourdough', 1): 3.85}."""
    if not options:
        return {}
    parsed = {}
    for option_text in options.split(OPTION_SEPARATOR):
        product_and_age, price_text = option_text.split(":")
        product_id, age_text = product_and_age.split("@")
        parsed[(product_id, int(age_text))] = float(price_text)
    return parsed


@dataclass(frozen=True)
class PickObservations:
    """All picks flattened: one entry per (pick, option on the shelf), with the chosen option marked."""

    product_index: np.ndarray  # per option entry: position of its product in the scenario's product list
    age: np.ndarray  # per option entry: 0 fresh, 1 day-old
    price: np.ndarray  # per option entry: dollars
    row_of_option: np.ndarray  # per option entry: which pick it belongs to
    row_starts: np.ndarray  # per pick: index of its first option entry
    chosen_entry: np.ndarray  # per pick: option entry that was chosen, -1 if the customer left
    product_count: int

    @property
    def pick_count(self) -> int:
        return len(self.row_starts)


def build_pick_observations(choices: pd.DataFrame, scenario: Scenario, type_id: str | None = None) -> PickObservations:
    """Flatten the picks that had something on the shelf (optionally only one customer type's)."""
    picks = choices[choices["options"].fillna("") != ""]
    if type_id is not None:
        if "type_id" not in choices.columns:
            raise ValueError("Per-type estimation needs the truth view (the type_id column)")
        picks = picks[picks["type_id"] == type_id]
    product_positions = {product.product_id: position for position, product in enumerate(scenario.products)}
    product_index, age, price, row_of_option, row_starts, chosen_entry = [], [], [], [], [], []
    for pick_position, (options_text, chosen_product, chosen_age) in enumerate(
        zip(picks["options"], picks["chosen_product_id"], picks["chosen_age"], strict=True)
    ):
        row_starts.append(len(product_index))
        chosen_entry.append(-1)
        for (product_id, option_age), option_price in parse_options(options_text).items():
            if chosen_product != NO_PURCHASE and (product_id, option_age) == (chosen_product, chosen_age):
                chosen_entry[-1] = len(product_index)
            product_index.append(product_positions[product_id])
            age.append(option_age)
            price.append(option_price)
            row_of_option.append(pick_position)
    return PickObservations(
        product_index=np.array(product_index),
        age=np.array(age, dtype=float),
        price=np.array(price, dtype=float),
        row_of_option=np.array(row_of_option),
        row_starts=np.array(row_starts),
        chosen_entry=np.array(chosen_entry),
        product_count=len(scenario.products),
    )


def negative_log_likelihood(parameters: np.ndarray, observations: PickObservations) -> tuple[float, np.ndarray]:
    """Average negative log-likelihood per pick and its gradient; parameters = [beta..., alpha, r]."""
    product_count = observations.product_count
    beta = parameters[:product_count]
    alpha, day_old_share = parameters[product_count], parameters[product_count + 1]
    value_multiplier = 1.0 + (day_old_share - 1.0) * observations.age  # 1 for fresh, r for day-old
    option_beta = beta[observations.product_index]
    utility = option_beta * value_multiplier - alpha * observations.price

    row_maximum = np.maximum(np.maximum.reduceat(utility, observations.row_starts), 0.0)  # 0.0 = leaving
    shifted_exponentials = np.exp(utility - row_maximum[observations.row_of_option])
    denominator = np.exp(-row_maximum) + np.bincount(
        observations.row_of_option, weights=shifted_exponentials, minlength=observations.pick_count
    )
    probability = shifted_exponentials / denominator[observations.row_of_option]

    chose_something = observations.chosen_entry >= 0
    chosen = observations.chosen_entry[chose_something]
    log_likelihood = utility[chosen].sum() - (row_maximum + np.log(denominator)).sum()

    beta_gradient = np.bincount(
        observations.product_index, weights=probability * value_multiplier, minlength=product_count
    )
    beta_gradient -= np.bincount(
        observations.product_index[chosen], weights=value_multiplier[chosen], minlength=product_count
    )
    alpha_gradient = observations.price[chosen].sum() - probability @ observations.price
    share_sensitivity = option_beta * observations.age  # d utility / d r
    share_gradient = probability @ share_sensitivity - share_sensitivity[chosen].sum()
    gradient = np.concatenate([beta_gradient, [alpha_gradient, share_gradient]])

    ridge_value = 0.5 * BETA_RIDGE_PENALTY * beta @ beta
    ridge_gradient = np.concatenate([BETA_RIDGE_PENALTY * beta, [0.0, 0.0]])
    return -log_likelihood / observations.pick_count + ridge_value, gradient / observations.pick_count + ridge_gradient


def fit_mnl(choices: pd.DataFrame, scenario: Scenario, type_id: str | None = None) -> pd.DataFrame:
    """Fit one MNL (for one type, or pooled if type_id is None); columns: parameter, product_id, estimate."""
    observations = build_pick_observations(choices, scenario, type_id=type_id)
    product_count = observations.product_count
    start = np.concatenate([np.zeros(product_count), [1.0, 1.0]])
    bounds = [(None, None)] * product_count + [(MIN_PRICE_COEFFICIENT, None), DAY_OLD_SHARE_BOUNDS]
    result = minimize(
        negative_log_likelihood,
        start,
        args=(observations,),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": MAX_ITERATIONS, "gtol": GRADIENT_TOLERANCE, "ftol": 1e-14},
    )
    beta, alpha, day_old_share = result.x[:product_count], result.x[product_count], result.x[product_count + 1]
    rows = [
        {"parameter": "w", "product_id": product.product_id, "estimate": beta[position] / alpha}
        for position, product in enumerate(scenario.products)
    ]
    rows.append({"parameter": "sigma", "product_id": None, "estimate": 1.0 / alpha})
    rows.append({"parameter": "day_old_value_share", "product_id": None, "estimate": day_old_share})
    return pd.DataFrame(rows, columns=["parameter", "product_id", "estimate"])


def recovery_table(choices: pd.DataFrame, scenario: Scenario) -> pd.DataFrame:
    """True vs. estimated w, sigma, day-old value share per type, with relative error (estimate - true) / true."""
    tables = []
    for customer_type in scenario.customer_types:
        fitted = fit_mnl(choices, scenario, type_id=customer_type.type_id)
        true_values = {
            ("w", product.product_id): customer_type.wtp_multiplier[product.product_id] * product.base_price
            for product in scenario.products
        }
        true_values[("sigma", None)] = customer_type.wtp_spread
        true_values[("day_old_value_share", None)] = customer_type.day_old_value_share
        fitted["true"] = [
            true_values[(parameter, None if pd.isna(product_id) else product_id)]
            for parameter, product_id in zip(fitted["parameter"], fitted["product_id"], strict=True)
        ]
        fitted["relative_error"] = (fitted["estimate"] - fitted["true"]) / fitted["true"]
        fitted.insert(0, "type_id", customer_type.type_id)
        tables.append(fitted)
    return pd.concat(tables, ignore_index=True)[
        ["type_id", "parameter", "product_id", "true", "estimate", "relative_error"]
    ]


def register_bias_table(dataset: Dataset, scenario: Scenario) -> pd.DataFrame:
    """Pooled MNL on door-counter vs register data (columns: parameter, product_id, <view>_estimate)."""
    door_counter_fit = fit_mnl(dataset.view("door_counter").choices, scenario)
    register_fit = fit_mnl(dataset.view("register").choices, scenario)
    table = door_counter_fit.rename(columns={"estimate": "door_counter_estimate"})
    table["register_estimate"] = register_fit["estimate"].to_numpy()
    return table


LEVEL_PARAMETERS = ["value_scale", "spread_fraction"]
OPTION_PRICE_SEPARATOR = ":"
OPTION_AGE_SEPARATOR = "@"


@dataclass(frozen=True)
class LevelObservations:
    """Picks flattened for fit_level_mnl: per option entry its appeal and price level (price / base price)."""

    appeal: np.ndarray  # per option entry
    price_level: np.ndarray  # per option entry: price / product base price
    row_of_option: np.ndarray  # per option entry: which pick it belongs to
    row_starts: np.ndarray  # per pick: index of its first option entry
    chosen_entry: np.ndarray  # per pick: option entry that was chosen, -1 if the customer left

    @property
    def pick_count(self) -> int:
        return len(self.row_starts)


def build_level_observations(choices: pd.DataFrame, scenario: Scenario) -> LevelObservations:
    """Parse every pick with something on the shelf; raises ValueError if any option is day-old."""
    picks = choices[choices["options"].fillna("") != ""]
    option_counts = picks["options"].str.count(OPTION_SEPARATOR).to_numpy() + 1
    option_texts = OPTION_SEPARATOR.join(picks["options"]).split(OPTION_SEPARATOR)
    text_codes, unique_texts = pd.factorize(pd.Series(option_texts))  # few distinct (product, age, price) texts
    parsed_ids, parsed_ages, parsed_prices = [], [], []
    for text in unique_texts:
        product_and_age, price_text = text.split(OPTION_PRICE_SEPARATOR)
        product_id, age_text = product_and_age.split(OPTION_AGE_SEPARATOR)
        parsed_ids.append(product_id)
        parsed_ages.append(int(age_text))
        parsed_prices.append(float(price_text))
    if any(age > 0 for age in parsed_ages):
        raise ValueError("fit_level_mnl handles fresh items only, but the choices contain options with age > 0")

    product_positions = {product.product_id: position for position, product in enumerate(scenario.products)}
    unique_product_positions = np.array([product_positions[product_id] for product_id in parsed_ids])
    base_prices = np.array([product.base_price for product in scenario.products])
    appeals = np.array([product.appeal for product in scenario.products])
    entry_product_position = unique_product_positions[text_codes]
    entry_price = np.array(parsed_prices)[text_codes]

    row_of_option = np.repeat(np.arange(len(picks)), option_counts)
    row_starts = np.concatenate([[0], np.cumsum(option_counts)[:-1]])
    chosen_position = picks["chosen_product_id"].map(product_positions).fillna(-1).to_numpy(dtype=int)
    is_chosen_entry = entry_product_position == chosen_position[row_of_option]
    chosen_entry = np.full(len(picks), -1)
    chosen_entry[row_of_option[is_chosen_entry]] = np.flatnonzero(is_chosen_entry)
    return LevelObservations(
        appeal=appeals[entry_product_position],
        price_level=entry_price / base_prices[entry_product_position],
        row_of_option=row_of_option,
        row_starts=row_starts,
        chosen_entry=chosen_entry,
    )


def level_negative_log_likelihood(parameters: np.ndarray, observations: LevelObservations) -> tuple[float, np.ndarray]:
    """Average negative log-likelihood per pick and its gradient; parameters = [c, d] with u = c*appeal - d*level."""
    value_coefficient, level_coefficient = parameters
    utility = value_coefficient * observations.appeal - level_coefficient * observations.price_level
    row_maximum = np.maximum(np.maximum.reduceat(utility, observations.row_starts), 0.0)  # 0.0 = leaving
    shifted_exponentials = np.exp(utility - row_maximum[observations.row_of_option])
    denominator = np.exp(-row_maximum) + np.bincount(
        observations.row_of_option, weights=shifted_exponentials, minlength=observations.pick_count
    )
    probability = shifted_exponentials / denominator[observations.row_of_option]
    chosen = observations.chosen_entry[observations.chosen_entry >= 0]
    log_likelihood = utility[chosen].sum() - (row_maximum + np.log(denominator)).sum()
    value_gradient = probability @ observations.appeal - observations.appeal[chosen].sum()
    level_gradient = observations.price_level[chosen].sum() - probability @ observations.price_level
    gradient = np.array([value_gradient, level_gradient])
    return -log_likelihood / observations.pick_count, gradient / observations.pick_count


def fit_level_mnl(choices: pd.DataFrame, scenario: Scenario) -> dict[str, float]:
    """Fit {"value_scale": s, "spread_fraction": f} for one customer type buying fresh items (leave = utility 0)."""
    observations = build_level_observations(choices, scenario)
    result = minimize(
        level_negative_log_likelihood,
        np.array([1.0, 1.0]),
        args=(observations,),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (MIN_PRICE_COEFFICIENT, None)],
        options={"maxiter": MAX_ITERATIONS, "gtol": GRADIENT_TOLERANCE, "ftol": 1e-14},
    )
    value_coefficient, level_coefficient = result.x
    return {
        "value_scale": float(value_coefficient / level_coefficient),
        "spread_fraction": float(1.0 / level_coefficient),
    }


def level_recovery_table(choices: pd.DataFrame, scenario: Scenario) -> pd.DataFrame:
    """True vs. estimated value_scale and spread_fraction (columns: parameter, true, estimate, relative_error)."""
    if len(scenario.customer_types) != 1:
        raise ValueError("level_recovery_table needs a scenario with exactly one customer type")
    customer_type = scenario.customer_types[0]
    multipliers = set(customer_type.wtp_multiplier.values())
    if len(multipliers) != 1 or customer_type.wtp_spread_fraction is None:
        raise ValueError("level_recovery_table needs one wtp_multiplier for all products and a wtp_spread_fraction")
    true_values = {"value_scale": multipliers.pop(), "spread_fraction": customer_type.wtp_spread_fraction}
    estimates = fit_level_mnl(choices, scenario)
    rows = [
        {
            "parameter": parameter,
            "true": true_values[parameter],
            "estimate": estimates[parameter],
            "relative_error": (estimates[parameter] - true_values[parameter]) / true_values[parameter],
        }
        for parameter in LEVEL_PARAMETERS
    ]
    return pd.DataFrame(rows, columns=["parameter", "true", "estimate", "relative_error"])


# Price-aware MNL (Lecture 20): one mu per (product, age) copy and one shared alpha on the price level
# l = price / current menu price, so P(i, a) = exp(mu_ia - alpha * l_ia) / (1 + sum over offered copies).
# See docs/price_aware_mnl.md. Fitted by maximum likelihood on the door-counter choices (walk-outs included).
MU_BOUNDS = (-20.0, 20.0)  # keeps mu finite for copies that were offered but never chosen


@dataclass(frozen=True)
class PriceAwareMnl:
    """mu[(product_id, age)] is the copy's value at price level zero; alpha is the shared price sensitivity."""

    mu: dict[OptionKey, float]
    alpha: float


@dataclass(frozen=True)
class PriceAwareObservations:
    """Picks flattened for the price-aware fit: per option entry its copy and price level."""

    copies: list[OptionKey]  # every (product, age) that was ever offered; mu is estimated in this order
    copy_index: np.ndarray  # per option entry: position of its copy in `copies`
    price_level: np.ndarray  # per option entry: offered price / that day's menu price of the product
    row_of_option: np.ndarray  # per option entry: which pick it belongs to
    row_starts: np.ndarray  # per pick: index of its first option entry
    chosen_entry: np.ndarray  # per pick: option entry that was chosen, -1 if the customer left

    @property
    def pick_count(self) -> int:
        return len(self.row_starts)


def build_price_aware_observations(choices: pd.DataFrame, scenario: Scenario) -> PriceAwareObservations:
    """Parse every pick with something on the shelf; raises ValueError if there are none."""
    picks = choices[choices["options"].fillna("") != ""]
    if picks.empty:
        raise ValueError("Cannot fit the price-aware MNL: the choices table has no picks with items on the shelf")
    option_counts = picks["options"].str.count(OPTION_SEPARATOR).to_numpy() + 1
    option_texts = OPTION_SEPARATOR.join(picks["options"]).split(OPTION_SEPARATOR)
    text_codes, unique_texts = pd.factorize(pd.Series(option_texts))  # few distinct (product, age, price) texts
    text_copies, text_prices = [], []
    for text in unique_texts:
        product_and_age, price_text = text.split(OPTION_PRICE_SEPARATOR)
        product_id, age_text = product_and_age.split(OPTION_AGE_SEPARATOR)
        text_copies.append((product_id, int(age_text)))
        text_prices.append(float(price_text))
    copies = sorted(set(text_copies))
    copy_positions = {copy: position for position, copy in enumerate(copies)}
    entry_copy = np.array([copy_positions[copy] for copy in text_copies])[text_codes]
    entry_price = np.array(text_prices)[text_codes]

    row_of_option = np.repeat(np.arange(len(picks)), option_counts)
    day_positions, unique_days = pd.factorize(picks["day_index"])
    menu_price_by_day_and_copy = np.array(
        [
            [current_menu_price(scenario, product_id, int(day_index)) for product_id, _ in copies]
            for day_index in unique_days
        ]
    )
    entry_menu_price = menu_price_by_day_and_copy[day_positions[row_of_option], entry_copy]
    chosen_copy = np.array(
        [
            copy_positions.get((product_id, int(age)), -1)
            for product_id, age in zip(picks["chosen_product_id"], picks["chosen_age"], strict=True)
        ]
    )
    is_chosen_entry = entry_copy == chosen_copy[row_of_option]
    chosen_entry = np.full(len(picks), -1)
    chosen_entry[row_of_option[is_chosen_entry]] = np.flatnonzero(is_chosen_entry)
    return PriceAwareObservations(
        copies=copies,
        copy_index=entry_copy,
        price_level=entry_price / entry_menu_price,
        row_of_option=row_of_option,
        row_starts=np.concatenate([[0], np.cumsum(option_counts)[:-1]]),
        chosen_entry=chosen_entry,
    )


def price_aware_negative_log_likelihood(
    parameters: np.ndarray, observations: PriceAwareObservations
) -> tuple[float, np.ndarray]:
    """Average negative log-likelihood per pick and its gradient; parameters = [mu per copy..., alpha]."""
    copy_count = len(observations.copies)
    mu, alpha = parameters[:copy_count], parameters[copy_count]
    utility = mu[observations.copy_index] - alpha * observations.price_level
    row_maximum = np.maximum(np.maximum.reduceat(utility, observations.row_starts), 0.0)  # 0.0 = leaving
    shifted_exponentials = np.exp(utility - row_maximum[observations.row_of_option])
    denominator = np.exp(-row_maximum) + np.bincount(
        observations.row_of_option, weights=shifted_exponentials, minlength=observations.pick_count
    )
    probability = shifted_exponentials / denominator[observations.row_of_option]
    chosen = observations.chosen_entry[observations.chosen_entry >= 0]
    log_likelihood = utility[chosen].sum() - (row_maximum + np.log(denominator)).sum()
    mu_gradient = np.bincount(observations.copy_index, weights=probability, minlength=copy_count)
    mu_gradient -= np.bincount(observations.copy_index[chosen], minlength=copy_count)
    alpha_gradient = observations.price_level[chosen].sum() - probability @ observations.price_level
    gradient = np.concatenate([mu_gradient, [alpha_gradient]])
    return -log_likelihood / observations.pick_count, gradient / observations.pick_count


def fit_price_aware_mnl(choices: pd.DataFrame, scenario: Scenario) -> PriceAwareMnl:
    """
    Maximum-likelihood price-aware MNL from a door-counter choices table (walk-outs included).

    Price levels divide each offered price by that day's menu price, so a menu increase is handled.
    A copy that was offered but never chosen would have mu -> -infinity, so every mu is bounded to [-20, 20].
    """
    observations = build_price_aware_observations(choices, scenario)
    copy_count = len(observations.copies)
    result = minimize(
        price_aware_negative_log_likelihood,
        np.concatenate([np.zeros(copy_count), [1.0]]),
        args=(observations,),
        jac=True,
        method="L-BFGS-B",
        bounds=[MU_BOUNDS] * copy_count + [(MIN_PRICE_COEFFICIENT, None)],
        options={"maxiter": MAX_ITERATIONS, "gtol": GRADIENT_TOLERANCE, "ftol": 1e-14},
    )
    mu = {copy: float(value) for copy, value in zip(observations.copies, result.x[:copy_count], strict=True)}
    return PriceAwareMnl(mu=mu, alpha=float(result.x[copy_count]))


def purchase_probabilities(
    model: PriceAwareMnl, offered_levels: dict[OptionKey, float]
) -> dict[OptionKey | str, float]:
    """Probability of each offered (product, age) at its price level, plus NO_PURCHASE for leaving; sums to 1."""
    unknown_copies = [copy for copy in offered_levels if copy not in model.mu]
    if unknown_copies:
        raise KeyError(f"Copies {unknown_copies} were never offered in the history, so the model has no mu for them")
    utilities = {copy: model.mu[copy] - model.alpha * level for copy, level in offered_levels.items()}
    maximum_utility = max([0.0, *utilities.values()])  # 0.0 = leaving; subtracting the maximum keeps exp stable
    weights = {copy: float(np.exp(utility - maximum_utility)) for copy, utility in utilities.items()}
    weights[NO_PURCHASE] = float(np.exp(-maximum_utility))
    total_weight = sum(weights.values())
    return {option: weight / total_weight for option, weight in weights.items()}


def true_price_aware_parameters(scenario: Scenario) -> PriceAwareMnl:
    """True simulator parameters; for recovery tests and benchmarks only, never inside a policy."""
    if len(scenario.customer_types) != 1:
        raise ValueError("True price-aware parameters need exactly one customer type")
    customer_type = scenario.customer_types[0]
    spread_fraction = customer_type.wtp_spread_fraction
    if spread_fraction is None:
        raise ValueError("True price-aware parameters need wtp_spread_fraction to be set on the customer type")
    mu = {}
    for product_id, age in scenario.option_keys():
        value_at_menu_price = customer_type.wtp_multiplier[product_id] * scenario.product(product_id).appeal
        mu[(product_id, age)] = value_at_menu_price * customer_type.day_old_value_share**age / spread_fraction
    return PriceAwareMnl(mu=mu, alpha=1.0 / spread_fraction)
