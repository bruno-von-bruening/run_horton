"""Run HORTON partitioning calculations."""

try:
    from . import _version
except ImportError:
    # Allow imports directly from a checkout before its first build.
    __version__ = "unknown"
    __commit_id__ = None
else:
    __version__ = _version.__version__
    __commit_id__ = getattr(_version, "__commit_id__", None)


def __getattr__(name):
    # Expose the runner without importing numerical libraries for version queries.
    if name == "run_horton":
        from .execution.run_horton import run_horton
        return run_horton
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
