"""Report failures from the runner's process-tree memory limit."""
from signal import SIGKILL
from subprocess import CalledProcessError

from qcp_global_utils.shell_processes import memory_scope


def run_with_memory_limit(argv, limit):
    # Keep enforcement in the shared systemd scope helper.
    try:
        return memory_scope.run_in_memory_scope(argv, limit)
    except CalledProcessError as error:
        # A SIGKILL from a capped scope can indicate an OOM kill.
        if error.returncode in (-SIGKILL, 128 + SIGKILL):
            raise RuntimeError(
                f"The job was killed while running under the {limit} memory ceiling. "
                "It may have exceeded the limit."
            ) from error
        raise
