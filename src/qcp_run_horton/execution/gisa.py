"""Gaussian pro-atom basis selection for HORTON-Part GISA."""
import numpy as np


def set_gisa_basis(partition, basis):
    # GISA's analytical overlap matrix assumes Gaussian primitives.
    for number in np.unique(partition.numbers):
        if not np.all(np.asarray(basis.orders[number]) == 2):
            raise ValueError(f"GISA requires Gaussian primitives for atomic number {number}")
        exponents = np.asarray(basis.exponents[number])
        if not np.isfinite(exponents).all() or np.any(exponents <= 0):
            raise ValueError(f"GISA requires finite positive exponents for atomic number {number}")

    # HORTON-Part 1.2 initializes this helper lazily and exposes no basis argument.
    partition._bs_helper = basis
