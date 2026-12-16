"""Check that packed components reproduce full Cartesian Frobenius errors."""
from itertools import product

import numpy as np
import pytest

from fixtures.molecular_moments.tensor_errors import frobenius_error


@pytest.mark.parametrize("rank", range(5))
def test_frobenius_error(rank):
    # Construct full symmetric tensors independently of the packed multiplicities.
    axes = list(product("xyz", repeat=rank))
    labels = ["".join(sorted(item)) or "0" for item in axes]
    reference = {key: index + 0.5 for index, key in enumerate(sorted(set(labels)))}
    observed = {key: (-1)**i * v for i, (key, v) in enumerate(reference.items())}
    reference_full = np.array([reference[k] for k in labels])
    difference_full = np.array([observed[k] - reference[k] for k in labels])
    errors = frobenius_error(observed, reference, rank)
    assert errors["absolute_error"] == pytest.approx(np.linalg.norm(difference_full))
    assert errors["relative_error"] == pytest.approx(np.linalg.norm(difference_full) / np.linalg.norm(reference_full))

    # A zero reference still has a well-defined absolute error.
    zeros = dict.fromkeys(reference, 0.)
    errors = frobenius_error(observed, zeros, rank)
    assert errors["reference_norm"] == 0. and errors["relative_error"] is None
