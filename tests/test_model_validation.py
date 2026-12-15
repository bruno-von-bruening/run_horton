import pytest
from pydantic import ValidationError

from qcp_run_horton.basis.my_basis_set import basis_set_data
from qcp_run_horton.parse.controller import horton_wpart_controller


@pytest.mark.parametrize("density", [
    {"wave_function": "molecule.fchk", "keep_densitty": True},
    {"density": {"wave_function": {"wfn_file": "molecule.fchk", "formatt": "fchk"}}},
])
def test_density_options_reject_typos(density):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        horton_wpart_controller(method="LISA", density=density)


def test_basis_model_rejects_typos():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        basis_set_data(basis_set=[], basis_sets=[])
