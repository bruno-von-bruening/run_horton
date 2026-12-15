import yaml
import os
import runpy
import sys
from pathlib import Path

import pytest

from qcp_run_horton.basis.load_basis import load_basis
from qcp_run_horton.basis.load_camcasp_basis import load_camcasp_basis


BASIS_NAME = "set2-11-ravqz"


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

    # Verify that both fitted atoms used the requested radial expansion.
    solution = yaml.safe_load((tmp_path / "solution.yml").read_text())
    assert solution["atom_types"] == ["H", "H"]
    assert [len(site["final_coefficients"]) for site in solution["basis_expansions"]] == [shell_count] * 2
