"""Partitioning methods supported by the controller and calculation scripts."""

PARTITION_METHODS = ("MBIS", "LISA", "GISA")


def partition_method(value: str) -> str:
    """Return the canonical HORTON method name."""
    method = value.upper()
    if method not in PARTITION_METHODS:
        raise ValueError(f"Unsupported partitioning method {value!r}. Choose from {', '.join(PARTITION_METHODS)}.")
    return method
