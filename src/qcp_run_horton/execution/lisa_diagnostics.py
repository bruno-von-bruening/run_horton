"""Molecular-grid diagnostics for a fitted LISA basis."""
import logging
from pathlib import Path

import horton_part
import numpy as np
import yaml
from grid.basegrid import Grid

from .stockholder import BlockedGlobalLinearISAWPart


def write_coefficient_history(filename, initial, iterations, final):
    """Write the initial vector, HORTON's ordered history and the exact returned fit."""
    # Keep one coefficient vector per line and stream disk-backed optimizer histories.
    def vector(row):
        return yaml.safe_dump(np.asarray(row).tolist(), default_flow_style=True, width=float("inf")).strip()

    with open(filename, "w", encoding="utf-8") as stream:
        stream.write("# Atom order, then radial shell order, as in the fitted weights.\n")
        stream.write(f"initial_coefficients: {vector(initial)}\n")
        stream.write("iteration_coefficients:" + ("\n" if len(iterations) else " []\n"))
        for row in iterations:
            stream.write(f"    - {vector(row)}\n")
        stream.write(f"final_coefficients: {vector(final)}\n")


def write_kld_derivatives(filename, weights_file, sample, settings):
    """Evaluate the unscaled global KLD derivatives and shell integrals at the saved fit."""
    # Rebuild the radial basis in the order used by the optimizer.
    fitted = yaml.safe_load(Path(weights_file).read_text())
    numbers = np.asarray(fitted["numbers"])
    if not np.array_equal(numbers, sample["atnums"]) or not np.array_equal(fitted["coordinates"], sample["atcoords"]):
        raise ValueError("Fitted atoms differ from the molecular density checkpoint")
    shells = [np.asarray(fitted[f"bs_info_{index}"]) for index in range(len(numbers))]
    basis = horton_part.ExpBasisFuncHelper(
        exponents_orders={z: rows[:, 0] for z, rows in zip(numbers, shells, strict=True)},
        exponents={z: rows[:, 1] for z, rows in zip(numbers, shells, strict=True)},
        initials={z: np.ones(len(rows)) for z, rows in zip(numbers, shells, strict=True)},
    )
    coefficients = np.concatenate([rows[:, 2] for rows in shells])

    # Evaluate on the original quadrature with all Hessian pairs enabled.
    grid = Grid(sample["points"], sample["weights"])
    density = sample["density"]
    kernel = settings.get("kernel_settings", {})
    part = BlockedGlobalLinearISAWPart(
        coordinates=np.asarray(fitted["coordinates"]), numbers=numbers, pseudo_numbers=sample["atcorenums"],
        grid=grid, grid_type=3, moldens=density, basis_func=basis, overlap_screening_cutoff=0.,
        solver_block_size=kernel.get("solver_block_size") or 8192, solver_tile_size=kernel.get("solver_tile_size", 512),
        solver_workers=settings.get("hardware_setup", {}).get("num_threads") or 1, logger=logging.getLogger(__name__),
    )
    part._init_propars()
    terms = part._cvxopt_terms(coefficients, density >= part.density_cutoff, 2)
    if terms is None:
        raise ValueError("The fitted density is outside the molecular KLD domain")
    value, gradient, hessian = terms

    # Integrate each unit-population function on the full grid, including the density tails.
    def shell_integrals(block):
        return grid.weights[block] @ part._basis_block(grid.points[block])

    integrals = sum(part._map_blocks(shell_integrals), start=np.zeros_like(coefficients))
    document = dict(solver=settings["solver"], objective="global molecular KLD", density_cutoff=float(part.density_cutoff),
                    atomic_numbers=numbers.tolist(), atom_shell_offsets=part._ranges,
                    coefficients=coefficients.tolist(), kld=float(value), gradient=gradient.tolist(),
                    basis_integrals=integrals.tolist(), gradient_plus_basis_integrals=(gradient + integrals).tolist(),
                    hessian=hessian.tolist())
    with Path(filename).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(document, stream, sort_keys=False, default_flow_style=None, width=120, indent=4)
