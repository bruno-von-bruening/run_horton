"""Prepare and execute the standalone HORTON job used by both entry points."""
from pathlib import Path
import runpy
import sys

from qcp_run_horton.parse.controller import horton_wpart_controller

from .function_for_import_in_script import Timer, report_progress
from .run_logging import run_logging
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

    with Timer().time("Generating HORTON-Part script"):
        script, checkpoint = prepare_script(controller, script_name, input_directory=directory)
    report_progress(f"Wrote HORTON-Part script to {script}")
    return controller, script, checkpoint


def run_horton(controller: str | Path | horton_wpart_controller, *, script_name=None) -> Path:
    """Run a YAML file or controller, export its results in the working directory and return its script."""
    with run_logging():
        model, script, checkpoint = _prepare_job(controller, script_name)

        # The generated script applies the configured hardware limits during partitioning.
        if model.hardware_setup.memory_limit is None:
            runpy.run_path(str(script))
        else:
            from qcp_global_utils.shell_processes.memory_scope import run_in_memory_scope
            run_in_memory_scope([sys.executable, "-m", "qcp_run_horton.execution.run_logging", str(script)],
                                model.hardware_setup.memory_limit)
        with Timer().time(f"Postprocessing {model.method} results"):
            postprocess(model, generated_density=checkpoint)
        report_progress(f"Output files are listed in {model.output.results_file}")
    return script
