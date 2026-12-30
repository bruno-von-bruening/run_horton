"""Configure the shared Git hooks for the HORTON runner."""

from pathlib import Path
import sys


if __name__ == "__main__":
    # Load the hook from the repository's Conda environment.
    try:
        from qcp_global_utils.git_hooks import run_hook
        from qcp_global_utils.pre_commit import find_conda_recipe
    except ImportError as error:
        raise ImportError(
            "Could not import the qcp_global_utils Git hooks. Activate the repository's "
            "Conda environment with `conda activate run_horton` and retry."
        ) from error

    # Supply the recipe and exporter for this project.
    root = Path(__file__).resolve().parents[1]
    run_hook(
        recipe=find_conda_recipe(root).relative_to(root),
        exporter=(sys.executable, "-B", "-m", "qcp_run_horton", "export"),
        packages=("qcp_global_utils", "qcp_objects"),
        project_distribution="qcp_run_horton",
        git_distributions={"density_operations": "qcp_density_operations"},
        # Let Conda solve the OpenBLAS build selector and test the installed native kernel.
        pre_push_test=("python", "-B", "-I", "-m", "pytest", "-o", "pythonpath=", "tests"),
    )
