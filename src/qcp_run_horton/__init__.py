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
