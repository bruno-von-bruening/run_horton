import horton_part
import numpy as np
import pytest
from grid.basegrid import Grid

from qcp_run_horton.execution.stockholder import BlockedGlobalLinearISAWPart


def test_density_cutoff_screens_small_weighted_shell_on_tile():
    # The tight shell at two bohr is nonzero but far below the amplitude cutoff.
    grid = Grid(np.array([[2., 0., 0.]]), np.array([.2]))
    rho = np.array([.03])
    basis = horton_part.ExpBasisFuncHelper({1: [2., 2.]}, {1: [.5, 12.]}, {1: [.5, .5]})
    part = BlockedGlobalLinearISAWPart(coordinates=np.zeros((1, 3)), numbers=np.array([1]),
                                      pseudo_numbers=np.ones(1), grid=grid, grid_type=3, moldens=rho,
                                      solver_block_size=1, basis_func=basis)
    native = part._native_grid
    if native is None:
        pytest.skip("Requires the compiled Fortran grid evaluator")
    assert native.amplitude_cutoff == part.density_cutoff

    # Compare the same retained pairs and coefficients under both tile masks.
    part._init_propars()
    coeff = np.ones(2)
    screened = part._cvxopt_terms(coeff, rho > 0, 2)
    native.amplitude_cutoff = 0.
    exact = part._cvxopt_terms(coeff, rho > 0, 2)
    assert exact[2][0, 1] > 0 and exact[2][1, 1] > 0
    np.testing.assert_array_equal(screened[0], exact[0])
    np.testing.assert_array_equal(screened[1], exact[1])
    assert screened[2][0, 0] == exact[2][0, 0]
    np.testing.assert_array_equal(screened[2][1, :], 0.)
    np.testing.assert_array_equal(screened[2][:, 1], 0.)
