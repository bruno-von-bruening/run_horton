"""Mirror one wrapper run to the terminal and its working-directory logs."""
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import logging
import os
import runpy
import sys
import warnings


logger = logging.getLogger("qcp_run_horton")


class _Tee:
    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        return self.console.write(text)

    def flush(self):
        self.log.flush()
        self.console.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def _already_redirected(stream, target):
    try:
        return os.path.samestat(os.fstat(stream.fileno()), os.fstat(target.fileno()))
    except (AttributeError, OSError):
        return False


@contextmanager
def run_logging(*, append=False):
    """Capture progress, warnings and errors, respecting existing shell redirection."""
    with ExitStack() as stack:
        # Mirror Python streams unless the shell already writes to the same file.
        for stream, filename, redirect in ((sys.stdout, "shell_output.out", redirect_stdout),
                                           (sys.stderr, "shell_output.err", redirect_stderr)):
            log = stack.enter_context(open(filename, "a", encoding="utf-8"))
            if not _already_redirected(stream, log):
                if not append:
                    log.truncate(0)
                stack.enter_context(redirect(_Tee(stream, log)))

        # Route HORTON records by severity and restore the caller's logging setup on exit.
        progress = logging.StreamHandler(sys.stdout)
        progress.addFilter(lambda record: record.levelno < logging.WARNING)
        diagnostics = logging.StreamHandler(sys.stderr)
        diagnostics.setLevel(logging.WARNING)
        diagnostics.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        for source in (logger, logging.getLogger("horton_part")):
            stack.callback(setattr, source, "handlers", source.handlers)
            stack.callback(setattr, source, "propagate", source.propagate)
            stack.callback(source.setLevel, source.level)
            source.handlers = [progress, diagnostics]
            source.propagate = False
            source.setLevel(logging.INFO)

        # Preserve warning filters while forwarding numerical diagnostics to the error log.
        stack.enter_context(warnings.catch_warnings())

        def show_warning(message, category, filename, lineno, file=None, line=None):
            logger.warning("%s:%d: %s: %s", filename, lineno, category.__name__, message)

        warnings.showwarning = show_warning
        try:
            yield
        except Exception as error:
            logger.error("HORTON calculation failed: %s", error)
            raise


if __name__ == "__main__":
    # Memory-scoped workers append to the log files opened by the parent runner.
    with run_logging(append=True):
        if sys.argv[1] == "-m":
            module = sys.argv[2]
            sys.argv = sys.argv[2:]
            runpy.run_module(module, run_name="__main__", alter_sys=True)
        else:
            runpy.run_path(sys.argv[1], init_globals={"memory_scoped": True})
