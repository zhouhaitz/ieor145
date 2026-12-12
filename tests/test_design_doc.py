"""The simulation design write-up: template filling, the values it reports, and that the committed copy is fresh."""

import re
from pathlib import Path

import pytest

from bakery_sim.config import load_scenario
from bakery_sim.design_doc import (
    config_values,
    render_template,
    run_design_doc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "acme.json"
TEMPLATE_PATH = REPO_ROOT / "docs" / "simulation_design.template.md"
DESIGN_PATH = REPO_ROOT / "docs" / "simulation_design.md"


def test_render_template_fills_placeholders_and_leaves_latex_braces_alone():
    template = r"scale {value_scale}, mu_{i,a} and \frac{1}{2}"
    assert render_template(template, {"value_scale": "0.65"}) == r"scale 0.65, mu_{i,a} and \frac{1}{2}"


def test_render_template_rejects_a_placeholder_with_no_value():
    with pytest.raises(KeyError, match="missing_name"):
        render_template("uses {missing_name}", {"value_scale": "0.65"})


def test_config_values_come_from_the_scenario():
    values = config_values(load_scenario(CONFIG_PATH))
    assert values["value_scale"] == "0.65"
    assert values["spread_fraction"] == "0.20"
    assert values["day_old_value_share"] == "0.65"
    assert values["product_count"] == "41"
    assert values["same_day_product_count"] == "27"
    assert values["day_old_product_count"] == "14"
    assert values["history_days"] == "60"
    assert values["price_step_percent"] == "10"


def test_template_has_the_required_sections_and_labels():
    template = TEMPLATE_PATH.read_text()
    for heading in [
        "Purpose and scope",
        "How a simulated day works",
        "Assumptions",
        "Products and shop",
        "Customers",
        "Prices",
        "Production",
        "Calibration and scoring",
        "Choice model",
        "Validation",
        "Limitations",
    ]:
        assert re.search(rf"^#+ .*{heading}", template, flags=re.MULTILINE), heading
    for label in ["SOURCED", "ASSUMED", "CALIBRATED"]:
        assert label in template


def test_design_doc_does_not_mention_the_removed_resale_app():
    assert not re.search(r"tgtg|too good", DESIGN_PATH.read_text() + TEMPLATE_PATH.read_text(), flags=re.IGNORECASE)


@pytest.mark.slow
def test_committed_design_doc_equals_a_fresh_render(tmp_path):
    fresh_path = tmp_path / "simulation_design.md"
    run_design_doc(config_path=CONFIG_PATH, template_path=TEMPLATE_PATH, output_path=fresh_path)
    assert DESIGN_PATH.read_text() == fresh_path.read_text()
    assert not re.search(r"\{[a-z][a-z0-9_]*\}", fresh_path.read_text()), "an unfilled placeholder is left"


def test_template_covers_the_test_bake_the_m1_caveat_and_the_day_old_argument():
    template_text = (Path(__file__).parents[1] / "docs" / "simulation_design.template.md").read_text()
    assert "| Test-day bake | Newsvendor" in template_text
    assert "deeper than the" in template_text and "M1" in template_text
    assert "more than half" in template_text and "0.50 and 0.80" in template_text
