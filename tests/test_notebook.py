"""Run the teammate notebooks top to bottom from the repo root and check they raise no errors."""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "generate_synthetic_data.ipynb"
EXPERIMENTS_PATH = REPO_ROOT / "notebooks" / "experiments.ipynb"

pytestmark = pytest.mark.slow


def execute_notebook(notebook_path: Path) -> nbformat.NotebookNode:
    notebook = nbformat.read(notebook_path, as_version=4)
    NotebookClient(notebook, kernel_name="python3", resources={"metadata": {"path": str(REPO_ROOT)}}).execute()
    return notebook


def test_notebook_runs_without_errors():
    notebook = execute_notebook(NOTEBOOK_PATH)
    printed_text = "".join(
        output.get("text", "") for cell in notebook.cells if cell.cell_type == "code" for output in cell.outputs
    )
    assert "customers_per_day" in printed_text


def test_experiments_notebook_runs_and_compares_every_entry():
    notebook = execute_notebook(EXPERIMENTS_PATH)
    displayed_text = "".join(
        str(output.get("data", {}).get("text/plain", ""))
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.outputs
    )
    entry_names = [
        "fixed + historical bake",
        "historical pricing + historical bake",
        "estimated MNL + historical bake",
        "fixed + newsvendor",
        "estimated MNL + newsvendor",
        "my pricing + my production",
    ]
    assert all(entry_name in displayed_text for entry_name in entry_names)


@pytest.mark.parametrize("notebook_path", [NOTEBOOK_PATH, EXPERIMENTS_PATH])
def test_notebook_is_saved_with_cleared_outputs(notebook_path):
    notebook = nbformat.read(notebook_path, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(not cell.outputs and cell.execution_count is None for cell in code_cells)
