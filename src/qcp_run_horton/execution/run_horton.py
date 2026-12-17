"""Prepare and execute the standalone HORTON job used by both entry points."""
from pathlib import Path
import runpy
import sys

from ruamel.yaml import YAML
from qcp_global_utils.shell_processes.resource_report import ProcessResourceUsage

from qcp_run_horton.parse.controller import horton_wpart_controller

from .function_for_import_in_script import Timer, report_progress
from .run_logging import run_logging
from .generate_script import prepare_script
from .memory_limit import run_with_memory_limit
from .postprocess import postprocess
from .resource_reports import HORTON_REPORT, WHOLE_RUN_REPORT, monitor_run_resources


def _prepare_job(controller, script_name, *, density_usage=None, temporary_files=None):
    # Resolve wavefunctions relative to the YAML, including for a previously loaded model.
    if not isinstance(controller, horton_wpart_controller):
        controller = horton_wpart_controller(input=str(controller))
    directory = Path(controller.directory or Path.cwd())
    if script_name is None:
        stem = Path(controller.filename or "horton").stem.removesuffix("_controller")
        script_name = directory / f"{stem}_script.py"

    with Timer().time("Generating HORTON-Part script"):
        script, checkpoint = prepare_script(controller, script_name, input_directory=directory, density_usage=density_usage,
                                            temporary_files=temporary_files)
    report_progress(f"Wrote HORTON-Part script to {script}")
    return controller, script, checkpoint


def run_horton(controller: str | Path | horton_wpart_controller, *, script_name=None) -> Path:
    """Run a YAML file or controller, export its results in the working directory and return its script."""
    with run_logging(), monitor_run_resources(WHOLE_RUN_REPORT) as whole_run:
        density_usage = {}
        temporary_files = []
        model, script, checkpoint = _prepare_job(controller, script_name, density_usage=density_usage, temporary_files=temporary_files)

        # The generated script applies the configured hardware limits during partitioning.
        with monitor_run_resources(HORTON_REPORT, interval=2.0) as horton_usage:
            if model.hardware_setup.memory_limit is None:
                runpy.run_path(str(script))
            else:
                run_with_memory_limit([sys.executable, "-m", "qcp_run_horton.execution.run_logging", str(script)],
                                      model.hardware_setup.memory_limit)
        with Timer().time(f"Postprocessing {model.method} results"):
            postprocess(model, generated_density=checkpoint, density_usage=density_usage, horton_usage=horton_usage)
        # Release the unpacked wavefunction only after all exports have succeeded.
        for filename in temporary_files:
            filename.unlink()
        input_area = script.resolve().parent / "tmp.files"
        if input_area.is_dir() and not any(input_area.iterdir()):
            input_area.rmdir()
        report_progress(f"Output files are listed in {model.output.results_file}")
    # Persist the whole-run monitor separately from the phase and cached-density metadata.
    path = Path(model.output.results_file)
    storage = YAML()
    storage.indent(mapping=4, sequence=4, offset=2)
    storage.width = 2**31 - 1
    report = storage.load(path)
    report["files"]["whole_run_resources"] = str(WHOLE_RUN_REPORT)
    report["resource_usage"]["whole_run"] = ProcessResourceUsage.model_validate(whole_run).model_dump(mode="json")
    storage.dump(report, path)
    return script
