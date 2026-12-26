import numpy as np
import pytest
from qcp_density_operations.moments import eval_moments
from qcp_objects.convention.multipolar_ordering import CartesianComponentOrder
from qcp_objects.objects.isa import Stockholder_Partitioning

from qcp_run_horton.execution.fortran_grid import FortranStockholderPartition, _load_partition_kernel
from qcp_run_horton.moments import eval_aim_moments


def stockholder_models():
    # Mix radial orders and populations so the two sites contribute differently.
    data = dict(method="glisa", coordinate_unit="bohr", coordinates=[[0., 0., 0.], [1., 2., 0.]],
                numbers=[6, 1], bs_info_columns=["order", "exponent", "population"],
                bs_info_0=[[2., 1.5, 4.8], [1., 0.9, 1.2]], bs_info_1=[[2., 1.6, 0.35], [2., 0.8, 0.65]])
    reference = Stockholder_Partitioning.from_horton_output(data)
    native = FortranStockholderPartition.from_horton_output(data)
    return reference, native


def test_partition_weights_preserve_point_order_and_underflowed_tails():
    if _load_partition_kernel() is None:
        pytest.skip("Native partition weight kernel is unavailable")
    reference, native = stockholder_models()
    native.num_threads = 4

    # Exercise several OpenMP tiles, a short tail, and a point where all primitives vanish.
    points = np.random.default_rng(73).normal(size=(1541, 3))
    points[-1] = [2000., 0., 0.]
    expected = reference.partition_weights(points)
    np.testing.assert_allclose(native.partition_weights(points), expected, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(native.partition_weights(points[0]), expected[0], rtol=1e-13)
    assert native.model_dump() == reference.model_dump()


@pytest.mark.parametrize("convention", list(CartesianComponentOrder))
def test_fused_aim_moments_against_numpy(convention, monkeypatch):
    # Mix signed weights, random density, zero contributions and one active underflowed tail.
    if _load_partition_kernel(moments=True) is None:
        pytest.skip("Native AIM moment kernel is unavailable")
    rng = np.random.default_rng(73)
    points = rng.normal(size=(2053, 3))
    density = rng.random(len(points))
    weights = rng.uniform(-0.5, 1, len(points)) / len(points)
    density[:512] = 0
    weights[::11] = 0
    points[-1] = [2000., 0., 0.]
    density[-1] = 1e-16
    nuclei = np.array([6., 1.])
    reference, native = stockholder_models()

    # Compute independent NumPy integrals in the requested convention about each site's center.
    fractions = reference.partition_weights(points)
    expected = np.array([eval_moments(points, weights, -density * fraction, center, max_rank=5, convention=convention)
                         for center, fraction in zip(reference.centers, fractions.T, strict=True)])
    expected[:, 0] += nuclei

    # Confirm only the tail reaches Python and threading preserves every component.
    def tail_weights(self, xyz):
        np.testing.assert_array_equal(xyz, points[-1:])
        return reference.partition_weights(xyz)

    monkeypatch.setattr(FortranStockholderPartition, "partition_weights", tail_weights)
    results = []
    for workers in (1, 4):
        native.num_threads = workers
        actual = eval_aim_moments(points, weights, density, native, nuclei, max_rank=5, convention=convention)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        results.append(actual)
    np.testing.assert_array_equal(*results)


def test_negative_coefficients_warn_once_before_moment_fallback(monkeypatch):
    # Exercise the native eligibility check even on installations without the library.
    monkeypatch.setattr("qcp_run_horton.execution.fortran_grid._load_partition_kernel",
                        lambda **kwargs: object())
    reference, native = stockholder_models()
    for model in (reference, native):
        model.basis_expansions[0].coefficients[0] = -1e-19
        model.basis_expansions[1].coefficients[0] = -2e-14

    # Span two NumPy blocks with the original signed coefficients.
    points = np.zeros((8193, 3))
    values = np.ones(len(points))
    expected = eval_aim_moments(points, values, values, reference, [6., 1.], max_rank=0)
    with pytest.warns(RuntimeWarning, match="2 of 4.*most negative -2e-14.*NumPy") as caught:
        actual = eval_aim_moments(points, values, values, native, [6., 1.], max_rank=0)
    assert len(caught) == 1
    assert native.model_dump() == reference.model_dump()
    np.testing.assert_array_equal(actual, expected)


def test_round_negative_populations_only_for_native_integration():
    # Include the exact cutoff and preserve a small positive coefficient.
    if _load_partition_kernel(moments=True) is None:
        pytest.skip("Native AIM moment kernel is unavailable")
    reference, native = stockholder_models()
    native.basis_expansions[0].coefficients[0] = -1e-14
    reference.basis_expansions[0].coefficients[0] = 0.
    for model in (native, reference):
        model.basis_expansions[1].coefficients[0] = 1e-16

    # Compare against explicitly zeroed inputs without changing the saved fit.
    points = np.zeros((2, 3))
    values = np.ones(2)
    np.testing.assert_array_equal(native._native_parameters(points)[-2], [0., 1.2, 1e-16, 0.65])
    expected = eval_aim_moments(points, values, values, reference, [6., 1.])
    with pytest.warns(RuntimeWarning, match="1 of 4.*most negative -1e-14.*Rounding.*Fortran") as caught:
        actual = eval_aim_moments(points, values, values, native, [6., 1.])
    assert len(caught) == 1
    assert native.basis_expansions[0].coefficients[0] == -1e-14
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_aim_tile_screen_on_exponential_density():
    # Sample the sum of two normalized Slater densities on a seeded grid near the first site.
    if _load_partition_kernel(moments=True) is None:
        pytest.skip("Native AIM moment kernel is unavailable")
    centers = np.array([[0., 0., 0.], [55., 0., 0.]])
    data = dict(method="glisa", coordinate_unit="bohr", coordinates=centers.tolist(),
                numbers=[1, 1], bs_info_columns=["order", "exponent", "population"],
                bs_info_0=[[1., 1., 1.]], bs_info_1=[[1., 1., 1.]])
    partition = FortranStockholderPartition.from_horton_output(data)
    partition.num_threads = 4
    rng = np.random.default_rng(73)
    points = rng.normal(size=(1025, 3))
    distances = np.linalg.norm(points[:, None] - centers, axis=2)
    atomic_density = np.exp(-distances) / (8 * np.pi)
    density = atomic_density.sum(axis=1)
    weights = rng.uniform(-0.25, 1, len(points))
    assert atomic_density[:, 1].max() < 1e-20 < atomic_density[:, 0].min()

    # Both jobs integrate the identical density. The far site's weighted moment controls screening.
    for scale in (1e-8, 100.):
        quadrature = weights * scale
        expected = np.array([eval_moments(points, quadrature, -rho, center, max_rank=4)
                             for center, rho in zip(centers, atomic_density.T, strict=True)])
        actual = eval_aim_moments(points, quadrature, density, partition, [0., 0.], max_rank=4)
        np.testing.assert_allclose(actual[0], expected[0], rtol=1e-12, atol=1e-15)
        if scale == 1e-8:
            assert 0 < np.max(np.abs(expected[1])) < np.finfo(float).eps
            np.testing.assert_array_equal(actual[1], np.zeros_like(expected[1]))
        else:
            assert np.max(np.abs(expected[1, 20:])) > 1e-14
            np.testing.assert_allclose(actual[1], expected[1], rtol=1e-12, atol=np.finfo(float).eps)
