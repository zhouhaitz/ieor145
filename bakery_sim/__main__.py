"""
Command line: `python -m bakery_sim generate`, `calibrate`, `build-acme` and `design-doc`.

generate writes the with/without-carryover dataset pair (one dataset if the config has carryover off)
and prints each report card;
calibrate fits the unobservable inputs, optionally writes them back to a config file, and
saves the full candidate log; design-doc fills docs/simulation_design.template.md from the config.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from bakery_sim.acme import (
    DEFAULT_POPULARITY_RATIO,
    DEFAULT_POPULARITY_SEED,
    DEFAULT_SPREAD_FRACTION,
    DEFAULT_VALUE_SCALE,
    build_acme_inputs,
)
from bakery_sim.calibrate import calibrate
from bakery_sim.config import Scenario, load_scenario
from bakery_sim.design_doc import DEFAULT_TEMPLATE_PATH, run_design_doc
from bakery_sim.generate import generate_datasets
from bakery_sim.report_card import format_report_card, report_card
from bakery_sim.simulator import simulate_history


def write_config(scenario: Scenario, path: Path) -> None:
    """Save a scenario as JSON, keeping the original file's _comment line if it had one."""
    comment = json.loads(path.read_text()).get("_comment") if path.exists() else None
    payload = {"_comment": comment, **asdict(scenario)} if comment else asdict(scenario)
    path.write_text(json.dumps(payload, indent=2))


def run_generate(config_path: Path, output_directory: Path) -> None:
    scenario = load_scenario(config_path)
    for suffix, (_, card) in generate_datasets(scenario, output_directory).items():
        dataset_name = scenario.scenario_id if suffix == "single" else f"{scenario.scenario_id}_{suffix}"
        print(f"\n{dataset_name} -> {output_directory / dataset_name}.zip")
        print(format_report_card(card))


def parse_floats(text: str | None) -> tuple[float, ...] | None:
    """'0.9,1.1' -> (0.9, 1.1); None stays None."""
    return None if text is None else tuple(float(item) for item in text.split(","))


def run_calibrate(arguments: argparse.Namespace) -> None:
    scenario = load_scenario(arguments.config)
    grids = {
        name: scales
        for name, scales in [
            ("wtp_level_scales", parse_floats(arguments.level_scales)),
            ("wtp_spread_scales", parse_floats(arguments.spread_scales)),
            ("basket_scales", parse_floats(arguments.basket_scales)),
        ]
        if scales is not None
    }
    tuned_metrics = None if arguments.tune is None else arguments.tune.split(",")
    calibrated, log = calibrate(scenario, tuned_metrics=tuned_metrics, **grids)
    chosen = log[log["chosen"]].iloc[0]
    print(
        f"Chosen scales: wtp_level={chosen['wtp_level_scale']}, wtp_spread={chosen['wtp_spread_scale']}, "
        f"basket={chosen['basket_scale']} ({len(log)} candidates)"
    )
    print(format_report_card(report_card(simulate_history(calibrated), calibrated)))
    if arguments.log is not None:
        arguments.log.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(arguments.log, index=False)
    if arguments.write is not None:
        write_config(calibrated, arguments.write)


def run_build_acme(arguments: argparse.Namespace) -> None:
    output_path = arguments.out
    acme_inputs = build_acme_inputs(
        csv_path=arguments.csv,
        baseline_inputs_path=arguments.base,
        popularity_ratio=arguments.popularity_ratio,
        popularity_seed=arguments.popularity_seed,
        value_scale=arguments.value_scale,
        spread_fraction=arguments.spread_fraction,
    )
    output_path.write_text(json.dumps(acme_inputs, indent=2) + "\n")
    print(f"Wrote {len(acme_inputs['products'])} products to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m bakery_sim", description="Synthetic bakery data generator")
    subcommands = parser.add_subparsers(dest="command", required=True)

    generate_parser = subcommands.add_parser(
        "generate", help="write the dataset (a carryover on/off pair if the config has carryover enabled)"
    )
    generate_parser.add_argument("--config", type=Path, required=True, help="scenario JSON")
    generate_parser.add_argument("--out", type=Path, required=True, help="output directory")

    calibrate_parser = subcommands.add_parser("calibrate", help="fit unobservable inputs to the report-card bands")
    calibrate_parser.add_argument("--config", type=Path, required=True, help="scenario JSON to calibrate")
    calibrate_parser.add_argument("--write", type=Path, default=None, help="write calibrated scenario JSON here")
    calibrate_parser.add_argument("--log", type=Path, default=None, help="write the candidate log CSV here")
    calibrate_parser.add_argument("--level-scales", default=None, help="comma-separated wtp level scales to try")
    calibrate_parser.add_argument("--spread-scales", default=None, help="comma-separated wtp spread scales to try")
    calibrate_parser.add_argument("--basket-scales", default=None, help="comma-separated basket scales to try")
    calibrate_parser.add_argument("--tune", default=None, help="comma-separated metrics to tune (default all)")

    build_acme_parser = subcommands.add_parser("build-acme", help="build Acme scenario inputs from the product CSV")
    build_acme_parser.add_argument("--csv", type=Path, required=True, help="enriched Acme products CSV")
    build_acme_parser.add_argument("--base", type=Path, required=True, help="baseline inputs JSON to copy from")
    build_acme_parser.add_argument("--out", type=Path, required=True, help="where to write the Acme inputs JSON")
    build_acme_parser.add_argument("--popularity-ratio", type=float, default=DEFAULT_POPULARITY_RATIO)
    build_acme_parser.add_argument("--popularity-seed", type=int, default=DEFAULT_POPULARITY_SEED)
    build_acme_parser.add_argument("--value-scale", type=float, default=DEFAULT_VALUE_SCALE)
    build_acme_parser.add_argument("--spread-fraction", type=float, default=DEFAULT_SPREAD_FRACTION)

    design_doc_parser = subcommands.add_parser(
        "design-doc", help="write the simulation design document with numbers filled from the config and simulator"
    )
    design_doc_parser.add_argument("--config", type=Path, required=True, help="scenario JSON")
    design_doc_parser.add_argument("--out", type=Path, required=True, help="where to write the finished document")
    design_doc_parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE_PATH, help="template markdown")

    arguments = parser.parse_args()
    if arguments.command == "generate":
        run_generate(arguments.config, arguments.out)
    elif arguments.command == "build-acme":
        run_build_acme(arguments)
    elif arguments.command == "design-doc":
        run_design_doc(config_path=arguments.config, template_path=arguments.template, output_path=arguments.out)
    else:
        run_calibrate(arguments)


if __name__ == "__main__":
    main()
