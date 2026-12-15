"""Prepare and execute the standalone HORTON job used by both entry points."""
from pathlib import Path
import runpy

from qcp_run_horton.parse.controller import horton_wpart_controller

from .generate_script import prepare_script
from .postprocess import postprocess


def _prepare_job(controller, script_name):
    # Resolve wavefunctions relative to the YAML, including for a previously loaded model.
    if not isinstance(controller, horton_wpart_controller):
        controller = horton_wpart_controller(input=str(controller))
    directory = Path(controller.directory or Path.cwd())
    if script_name is None:
        stem = Path(controller.filename or "horton").stem.removesuffix("_controller")
        script_name = directory / f"{stem}_script.py"

    script, checkpoint = prepare_script(controller, script_name, input_directory=directory)
    return controller, script, checkpoint


def run_horton(controller: str | Path | horton_wpart_controller, *, script_name=None) -> Path:
    """Run a YAML file or controller, export its results in the working directory and return its script."""
    model, script, checkpoint = _prepare_job(controller, script_name)

    # The generated script applies the configured hardware limits during partitioning.
    runpy.run_path(str(script))
    postprocess(model, generated_density=checkpoint)
    return script
