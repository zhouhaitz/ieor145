"""Each teammate's experiment folder has a README and a starter notebook that runs top to bottom."""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_FOLDERS = [
    "cayden_static_pricing",
    "isabel_dp_from_paper",
    "kami_dp_price_aware_mnl",
    "kami_cayden_statistics",
]


@pytest.mark.parametrize("folder_name", EXPERIMENT_FOLDERS)
def test_folder_has_readme_and_cleared_starter_notebook(folder_name):
    folder = REPO_ROOT / "experiments" / folder_name
    assert (folder / "README.md").exists()
    notebook = nbformat.read(folder / "starter.ipynb", as_version=4)
    assert all(not cell.get("outputs") for cell in notebook.cells if cell.cell_type == "code")


@pytest.mark.slow
@pytest.mark.parametrize("folder_name", EXPERIMENT_FOLDERS)
def test_starter_notebook_runs(folder_name, tmp_path):
    folder = REPO_ROOT / "experiments" / folder_name
    notebook = nbformat.read(folder / "starter.ipynb", as_version=4)
    NotebookClient(
        notebook, kernel_name="python3", timeout=600, resources={"metadata": {"path": str(folder)}}
    ).execute()
