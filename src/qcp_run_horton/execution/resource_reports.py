"""Persist the wrapper's sampled resource usage when each monitored phase exits."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from qcp_global_utils.shell_processes.process_resources import monitor_process_resources

from .run_logging import logger


DENSITY_REPORT = Path("results_supp/density_resources.yml")
HORTON_REPORT = Path("results_supp/main-run_ressources.yml")
WHOLE_RUN_REPORT = Path("results_supp/whole_run_resources.yml")


def write_resource_report(path, usage):
    # Replace the previous report only after serializing the complete measurement.
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False)
    staged = Path(stream.name)
    try:
        with stream:
            yaml.safe_dump(usage, stream, sort_keys=False)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


@contextmanager
def monitor_run_resources(path, *, interval=0.1, **metadata):
    # The shared monitor fills the measurement on exit, including on exceptions.
    with_error = False
    usage = {}
    try:
        with monitor_process_resources(interval=interval) as usage:
            yield usage
    except BaseException:
        with_error = True
        raise
    finally:
        # Preserve the calculation error if writing its diagnostic report also fails.
        if path is not None and usage:
            try:
                write_resource_report(path, {**metadata, **usage})
            except Exception:
                if not with_error:
                    raise
                logger.exception("Could not write resource report %s", path)
