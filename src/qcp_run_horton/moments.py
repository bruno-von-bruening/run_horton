"""Integrate fitted stockholder atoms on the sampled molecular quadrature."""
from math import comb

import numpy as np
from qcp_density_operations.moments import eval_moments
from qcp_objects import DEFAULT_CONVENTION
from qcp_objects.convention.multipolar_ordering import CartesianComponentOrder


def eval_aim_moments(points, weights, density, partition, nuclear_charges, *, max_rank=4,
                     convention=DEFAULT_CONVENTION):
    """Return one row of primitive Cartesian charge moments per stockholder site.

    Points and partition centers are in bohr. Give the sampled electron number
    density, signed quadrature weights, and effective nuclear charges in site
    order. Each row uses its site's center and the requested Cartesian ordering
    (QCP lower-triangular by default), from net charge through max_rank.
    """
    # Match each sample to its quadrature weight and each nucleus to its fitted site.
    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float)
    density = np.asarray(density, dtype=float)
    centers = np.asarray(partition.centers, dtype=float)
    nuclei = np.asarray(nuclear_charges, dtype=float)
    if density.ndim != 1 or weights.shape != density.shape or points.shape != (density.size, 3):
        raise ValueError("Expected points (N, 3), weights (N,) and density (N,) on the same grid")
    if nuclei.ndim != 1 or centers.shape != (nuclei.size, 3):
        raise ValueError("Expected one nuclear charge for each stockholder center")
    if not isinstance(max_rank, (int, np.integer)) or isinstance(max_rank, bool) or max_rank < 0:
        raise ValueError("max_rank must be a nonnegative integer")

    convention = CartesianComponentOrder(convention)
    convention.labels(max_rank)

    # The analytic partition integrates a tile at a time and flags any underflowed samples.
    integrate = getattr(partition, "_integrate_electronic_moments", None)
    result = integrate(points, weights, density, max_rank, convention) if integrate is not None else None
    if result is None:
        moments = np.zeros((len(centers), comb(max_rank + 3, 3)))
    else:
        moments, tails = result
        points, weights, density = points[tails], weights[tails], density[tails]

    # Use the NumPy reference for other partitions and any samples needing tail rescaling.
    for start in range(0, density.size, 8192):
        block = slice(start, start + 8192)
        active = (density[block] != 0) & (weights[block] != 0)
        if not active.any():
            continue
        xyz = points[block][active]
        quadrature = weights[block][active]
        electrons = -density[block][active]
        fractions = partition.partition_weights(xyz)
        for site, (center, fraction) in enumerate(zip(centers, fractions.T, strict=True)):
            aim_density = electrons * fraction
            moments[site] += eval_moments(xyz, quadrature, aim_density, center, max_rank=max_rank, convention=convention)

    # Each point nucleus contributes only to rank zero at its own center.
    moments[:, 0] += nuclei
    return moments
