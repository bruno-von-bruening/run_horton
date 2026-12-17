"""Partitioning methods supported by the controller and calculation scripts."""

PARTITION_METHODS = ("MBIS", "LISA", "GISA", "ISA")
DEFAULT_LISA_SOLVER = "cvxopt"
# Tags without a suffix dispatch directly to HORTON-Part.
HORTON_GLOBAL_SOLVERS = {
    f"global-{name}": name for name in ("cvxopt", "sc", "diis", "quasi-newton", "m-newton")
}
CUSTOM_GLOBAL_SOLVERS = {
    **{f"{tag}_custom": name for tag, name in HORTON_GLOBAL_SOLVERS.items()},
    "global-sc-cvxopt_custom": "sc-cvxopt",
    "global-m-newton-positive_custom": "m-newton-positive",
}
GLOBAL_LISA_SOLVERS = {**HORTON_GLOBAL_SOLVERS, **CUSTOM_GLOBAL_SOLVERS}
DEFAULT_SOLVER_BLOCK_SIZE = 8192


def uses_blocked_solver(solver, block_size):
    """Return whether the solver factory selects the bounded-grid implementation."""
    return solver in CUSTOM_GLOBAL_SOLVERS and (
        block_size is not None or solver in ("global-sc-cvxopt_custom", "global-m-newton-positive_custom")
    )


def partition_method(value: str) -> str:
    """Return the canonical HORTON method name."""
    method = value.upper()
    if method not in PARTITION_METHODS:
        raise ValueError(f"Unsupported partitioning method {value!r}. Choose from {', '.join(PARTITION_METHODS)}.")
    return method
