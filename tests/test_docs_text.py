"""The README and sources list must not describe the removed Too Good To Go bags (one note saying so is fine)."""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RESALE_APP_PATTERN = re.compile(r"tgtg|too[ -]good|toogood", flags=re.IGNORECASE)


@pytest.mark.parametrize("relative_path", ["README.md", "docs/sources.md"])
def test_only_a_removal_note_mentions_the_resale_app(relative_path):
    lines = (REPO_ROOT / relative_path).read_text().splitlines()
    mentions = [line for line in lines if RESALE_APP_PATTERN.search(line)]
    assert len(mentions) <= 1
    assert all("removed" in line.lower() for line in mentions)


def test_readme_links_the_design_doc_and_the_mnl_note():
    readme = (REPO_ROOT / "README.md").read_text()
    assert "docs/simulation_design.md" in readme
    assert "docs/price_aware_mnl.md" in readme
    assert "design-doc" in readme
