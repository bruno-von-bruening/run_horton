import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from horton_part.utils import DENSITY_CUTOFF

from qcp_run_horton.execution.function_for_import_in_script import warn_radial_density_tails
from qcp_run_horton.execution.stockholder import StockholderTailCheck


class TwoShellBasis:
    def get_nshell(self, number):
        return 2

    def compute_proshell_dens(self, number, shell, population, radii):
        # Only the second shell is significant away from the atomic center.
        assert population == 1.0
        return np.where(radii < (2 if shell else 0.1), DENSITY_CUTOFF, 0.0)


def test_counts_each_tail_point_once_across_atoms_shells_and_blocks():
    # Two coincident centers force overlap. The last sample lies in the next block.
    partition = SimpleNamespace(bs_helper=TwoShellBasis(), numbers=[1, 1],
                                coordinates=np.zeros((2, 3)), density_cutoff=DENSITY_CUTOFF)
    points = np.zeros((8193, 3))
    rho = np.full(len(points), DENSITY_CUTOFF)
    rho[[0, 1, 2, -1]] = [0, 0, 0, DENSITY_CUTOFF / 2]
    points[1, 0] = 3
    points[-1, 0] = 1
    with pytest.warns(RuntimeWarning, match="3 of 8193 molecular grid points") as found:
        warn_radial_density_tails(partition, points, rho)
    assert len(found) == 1


def test_silent_when_both_tails_are_negligible():
    # The molecule and both primitives are below HORTON's cutoff at the distant point.
    partition = SimpleNamespace(bs_helper=TwoShellBasis(), numbers=[1], coordinates=[[0, 0, 0]],
                                density_cutoff=DENSITY_CUTOFF)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_radial_density_tails(partition, np.array([[3., 0., 0.]]), np.array([0.]))


@pytest.mark.parametrize("force_on_molgrid", [False, True])
def test_stockholder_warning_uses_updated_weights_and_their_grid(force_on_molgrid):
    # Observe an atomic-only mismatch that first appears on the second normalized weight update.
    class Weights:
        def update_at_weights(self, force_on_molgrid=False):
            self.weights = self.next_weights.copy()

    class Partition(StockholderTailCheck, Weights):
        natom = 1
        numbers = [1]
        coordinates = np.zeros((1, 3))
        on_molgrid = False
        density_cutoff = DENSITY_CUTOFF
        bs_helper = TwoShellBasis()

        def get_moldens(self, index):
            return np.ones(3 if index is None else 2)

        def get_grid(self, index):
            return SimpleNamespace(points=np.zeros((3 if index is None else 2, 3)))

    partition = Partition()
    partition.cache = SimpleNamespace(load=lambda key: partition.weights)
    size = 3 if force_on_molgrid else 2
    partition.next_weights = np.ones(size)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        partition.update_at_weights(force_on_molgrid)
    partition.next_weights[0] = 0.0
    with pytest.warns(RuntimeWarning, match=f"atom 1 .* on 1 of {size} grid points") as matched:
        partition.update_at_weights(force_on_molgrid)
    assert "On 1 of these points the molecular density reaches the cutoff" in str(matched[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        partition.update_at_weights(force_on_molgrid)
