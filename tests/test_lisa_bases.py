import yaml
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import horton_part
import numpy as np
import pytest

from qcp_run_horton.basis.load_basis import load_basis
from qcp_run_horton.basis.load_camcasp_basis import load_camcasp_basis
from qcp_run_horton.execution.function_for_import_in_script import cvxopt_rescaled


BASIS_NAME = "set2-11-ravqz"


def test_rescaled_cvxopt_start(monkeypatch):
    # Use unequal populations so a uniform restart would give a different vector.
    previous = np.array([0.25, 0.75])
    rho = np.array([0.75, 0.25])
    weights = np.array([2.0, 4.0])
    basis = np.eye(2)
    points = np.array([1.0, 2.0])
    solver = Mock(return_value=np.array([0.5, 2.0]))
    monkeypatch.setattr(horton_part, "solver_cvxopt", solver)

    # HORTON receives the population-conserving starting vector and its usual fit options.
    fitted = cvxopt_rescaled(basis, rho, previous, points, weights, 1e-8, None, density_cutoff=1e-15)
    args, options = solver.call_args
    np.testing.assert_allclose(args[2], [0.625, 1.875])
    np.testing.assert_array_equal(previous, [0.25, 0.75])
    assert args[0] is basis and args[1] is rho and args[3] is points and args[4] is weights
    assert args[5:] == (1e-8, None) and options == {"density_cutoff": 1e-15}
    assert fitted is solver.return_value


@pytest.mark.parametrize("result", [None, np.array([np.nan])])
def test_rescaled_cvxopt_failed_fit(monkeypatch, result):
    # A failed inner fit must stop before HORTON updates the pro-atom densities.
    monkeypatch.setattr(horton_part, "solver_cvxopt", Mock(return_value=result))
    vector = np.ones(1)
    with pytest.raises(RuntimeError, match="assigned atomic population"):
        cvxopt_rescaled(np.eye(1), vector, vector, vector, vector, 1e-8, None)


def test_load_bundled_basis(monkeypatch):
    # Exercise the same loader as LISA with only the package data available.
    monkeypatch.delenv("CAMCASP", raising=False)
    monkeypatch.delenv("RUN_HORTON_HOME", raising=False)
    basis = load_basis(BASIS_NAME)
    for number in (1, 3, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 35):
        assert basis.get_nshell(number) > 0


def test_bundled_basis_matches_camcasp(tmp_path, monkeypatch):
    # CamCASP is optional. An available installation must reproduce the snapshot.
    camcasp = os.environ.get("CAMCASP")
    if not camcasp or not Path(camcasp).is_dir():
        pytest.skip("CAMCASP not locally available (set CAMCASP to its installation directory)")
    camcasp_root = Path(camcasp).resolve()
    bundled = Path(__file__).resolve().parents[1] / "src/qcp_run_horton/basis/data" / BASIS_NAME

    # Regenerate in isolation so the reference files cannot be overwritten.
    monkeypatch.chdir(tmp_path)
    load_camcasp_basis(BASIS_NAME, camcasp_path=str(camcasp_root))
    generated = tmp_path / BASIS_NAME

    # Check the full inventory before comparing each element byte for byte.
    names = {path.name for path in bundled.iterdir()}
    assert names == {path.name for path in generated.iterdir()}
    for name in sorted(names):
        assert (generated / name).read_bytes() == (bundled / name).read_bytes(), name


@pytest.mark.parametrize(("basis", "shell_count"), [(BASIS_NAME, 9), ("gbasis0", 4)])
def test_lisa_basis_calculation(basis, shell_count, tmp_path, monkeypatch):
    # Run the CLI on the bundled hydrogen molecule in an empty directory.
    root = Path(__file__).resolve().parents[1]
    script = root / "bin/run_horton_wpart.py"
    wavefunction = root / "tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RUN_HORTON_HOME", raising=False)
    monkeypatch.setattr(sys, "argv", [str(script), "--example", "--method", "LISA", "--basis", basis,
                                      "--wfn", str(wavefunction)])
    runpy.run_path(str(script), run_name="__main__")
    monkeypatch.setattr(sys, "argv", [str(script), "horton_wpart_controller.yml", "--exc"])
    runpy.run_path(str(script), run_name="__main__")

    # Verify the default solver and the requested radial expansion for both atoms.
    manifest = yaml.safe_load((tmp_path / "store_results.yml").read_text())
    assert manifest["settings"]["solver"] == "cvxopt"
    solution = yaml.safe_load((tmp_path / "results_supp/solution.yml").read_text())
    assert solution["atom_types"] == ["H", "H"]
    assert [len(site["final_coefficients"]) for site in solution["basis_expansions"]] == [shell_count] * 2
