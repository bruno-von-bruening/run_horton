"""Regression cases for stockholder divisions and underflowed density tails."""
from types import SimpleNamespace
from unittest.mock import Mock

import horton_part
import numpy as np
import pytest
from grid.basegrid import Grid
from horton_part.gisa import evaluate_basis_functions

from qcp_run_horton.execution.function_for_import_in_script import cvxopt_rescaled, make_lisa_partition
from qcp_run_horton.execution.gisa import set_gisa_basis
from qcp_run_horton.execution.stockholder import GaussianOverlapScreen


def gaussian_basis(*exponents):
    # Use one element with independent unit-population Gaussian primitives.
    return horton_part.ExpBasisFuncHelper({1: [2.] * len(exponents)}, {1: list(exponents)},
                                         {1: [1.] * len(exponents)})


def partition(native, solver="global-m-newton-positive_custom", exponent=1., **kwargs):
    # Include a resolved center, a resolved tail and an unresolved tail.
    grid = Grid(np.array([[0., 0., 0.], [50., 0., 0.], [60., 0., 0.]]), np.ones(3))
    part = make_lisa_partition(
        solver, coordinates=np.zeros((1, 3)), numbers=np.array([1]), pseudo_numbers=np.ones(1),
        grid=grid, grid_type=3, moldens=np.array([1., 1e-15, 1e-16]), basis_func=gaussian_basis(exponent),
        solver_block_size=1, solver_workers=2, **kwargs)

    # Force both the worker pool and OpenMP paths in the same test suite.
    if not native:
        part._native_grid = None
    elif part._native_grid is None:
        pytest.skip("Requires the compiled Fortran grid evaluator")
    part._init_propars()
    return part


@pytest.mark.parametrize("cutoff", [0., -1., np.inf, np.nan])
def test_invalid_density_cutoff(cutoff):
    # A zero cutoff includes zero-valued points in both masks.
    with pytest.raises(ValueError, match="density_cutoff"):
        partition(False, density_cutoff=cutoff)


@pytest.mark.parametrize("exponent", [0., -1., np.inf, np.nan])
def test_invalid_exponents(exponent):
    # Disabling overlap screening must not bypass input validation.
    with pytest.raises(ValueError, match="positive exponents"):
        partition(False, exponent=exponent, overlap_screening_cutoff=0.)
    with pytest.raises(ValueError, match="positive exponents"):
        set_gisa_basis(SimpleNamespace(numbers=[1]), gaussian_basis(exponent))


def test_overlap_survives_underflowed_exponent_ratio():
    # The ratio rounds to zero but the normalized overlap is about 2.8e-255.
    basis = gaussian_basis(1e-180, 1e160)
    with np.errstate(all="raise"):
        assert GaussianOverlapScreen.build(basis, [1], np.zeros((1, 3)), 1e-260) is None


@pytest.mark.parametrize(("old", "target"), [(1e-320, 1.), (10., 5e-324)])
def test_rescaling_extreme_totals(monkeypatch, old, target):
    # The scale alone is unrepresentable, but the single population is exact.
    solver = Mock(return_value=np.array([target]))
    monkeypatch.setattr(horton_part, "solver_cvxopt", solver)
    with np.errstate(all="raise"):
        cvxopt_rescaled(np.eye(1), np.array([target]), np.array([old]), np.ones(1), np.ones(1), 1e-8, None)
    np.testing.assert_array_equal(solver.call_args.args[2], [target])


def test_rescaling_rejects_lost_population(monkeypatch):
    # Two equal populations cannot share the smallest subnormal float.
    solver = Mock()
    monkeypatch.setattr(horton_part, "solver_cvxopt", solver)
    with pytest.raises(ValueError, match="Cannot represent"):
        cvxopt_rescaled(np.ones((2, 1)), np.array([5e-324]), np.ones(2), np.ones(1), np.ones(1), 1e-8, None)
    solver.assert_not_called()


@pytest.mark.parametrize("native", [False, True])
def test_positive_newton_rejects_invalid_terms(native):
    # A supplied zero model must not reach the logarithm or the basis division.
    part = partition(native)
    rho = part._moldens
    with pytest.raises(FloatingPointError, match="model density"):
        part._working_matrix(rho, np.zeros_like(rho), 1, 2)

    # A very small positive model can have a finite gradient but an overflowing Hessian.
    center = np.array([True, False, False])
    with np.errstate(all="raise"):
        assert part._positive_terms(np.zeros(1), center, 1) is None
        assert part._positive_terms(np.array([1e-160]), center, 1) is not None
        assert part._positive_terms(np.array([1e-160]), center, 2) is None
        assert part._positive_terms(np.array([1e-310]), center, 1) is None
        assert part._positive_terms(np.array([1e-100]), center, 2) is not None


@pytest.mark.parametrize("native", [False, True])
def test_sc_warns_once_for_resolved_target_with_vanished_model(native):
    # Only the point at exactly the target cutoff should be counted.
    part = partition(native, "global-sc-cvxopt_custom")
    with pytest.warns(RuntimeWarning, match="Global SC cutoff omitted 1 grid point") as caught:
        for _ in range(2):
            updated, model = part._sc_update_with_model(np.ones(1))
            np.testing.assert_allclose(updated, [1.])
            np.testing.assert_array_equal(model[1:], 0.)
    assert len(caught) == 1

    # Non-finite inputs must not be mistaken for small but finite tails.
    with pytest.raises(FloatingPointError):
        part._sc_update_with_model(np.array([np.nan]))


def test_dense_sc_warns_for_the_same_omission():
    # HORTON constructs the dense promolecule inside its own population update.
    grid = Grid(np.array([[0., 0., 0.], [50., 0., 0.]]), np.ones(2))
    part = make_lisa_partition(
        "global-sc_custom", coordinates=np.zeros((1, 3)), numbers=np.array([1]), pseudo_numbers=np.ones(1),
        grid=grid, grid_type=3, moldens=np.array([1., 1e-15]), basis_func=gaussian_basis(1.))
    part._init_propars()
    evaluate_basis_functions(part, force_on_molgrid=True)
    with pytest.warns(RuntimeWarning, match="Global SC cutoff omitted 1 grid point"):
        np.testing.assert_allclose(part.function_g(np.ones(1)), [1.])
