import numpy as np
import pytest
import yaml

from qcp_run_horton.execution.lisa_diagnostics import write_coefficient_history, write_kld_derivatives


@pytest.mark.parametrize("native", [True, False])
def test_grid_derivatives_at_returned_fit(tmp_path, monkeypatch, native):
    # Two distinct atom-centered Gaussian shells on a signed quadrature with a density tail.
    if not native:
        monkeypatch.setattr("qcp_run_horton.execution.fortran_grid._load_kernel", lambda: None)
    xyz = np.array([[0., 0., 0.], [1., 0., 0.]])
    points = np.array([[0., .1, 0.], [1., 0., 0.], [.5, .4, 0.], [.5, 1., 0.]])
    weights = np.array([.2, .4, -.05, .3])
    density = np.array([.3, .14, .05, 0.])
    exponents = np.array([.8, 1.2])
    coeff = np.array([1.3, 0.8])
    basis = (exponents / np.pi)**1.5 * np.exp(-exponents * np.sum((points[:, None] - xyz)**2, axis=2))
    fitted = dict(numbers=[1, 2], coordinates=xyz.tolist(), bs_info_0=[[2., .8, 1.3]], bs_info_1=[[2., 1.2, .8]])
    weights_path = tmp_path / "weights.yml"
    weights_path.write_text(yaml.safe_dump(fitted))
    sample = dict(points=points, weights=weights, density=density, atnums=[1, 2], atcoords=xyz,
                  atcorenums=np.array([1., 2.]))

    # Compare the saved full Hessian, both gradients and unmasked basis integrals to NumPy.
    path = tmp_path / "kld_derivatives.yml"
    write_kld_derivatives(path, weights_path, sample, {"solver": "sc"})
    result = yaml.safe_load(path.read_text())
    model = basis @ coeff
    factor = weights * density / model
    integral = weights @ basis
    grad = -factor @ basis
    np.testing.assert_allclose(result["gradient"], grad)
    np.testing.assert_allclose(result["basis_integrals"], integral)
    np.testing.assert_allclose(result["gradient_plus_basis_integrals"], grad + integral)
    np.testing.assert_allclose(result["hessian"], basis.T @ ((factor / model)[:, None] * basis))
    np.testing.assert_allclose(result["kld"], (weights * density)[:-1] @ np.log(density[:-1] / model[:-1]))
    np.testing.assert_array_equal(result["coefficients"], coeff)
    assert result["atom_shell_offsets"] == [0, 1, 2]


def test_coefficient_history_preserves_returned_point(tmp_path):
    # HORTON can return a final point different from its last recorded callback.
    path = tmp_path / "coefficient_history.yml"
    write_coefficient_history(path, [1., 2.], [[2., 1.]], [2.01, .99])
    assert yaml.safe_load(path.read_text()) == dict(initial_coefficients=[1., 2.],
                                                     iteration_coefficients=[[2., 1.]], final_coefficients=[2.01, .99])
