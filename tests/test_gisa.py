import runpy
import sys
from pathlib import Path

import numpy as np
import yaml


def test_gisa_cli(tmp_path, monkeypatch):
    # Run the native GISA fit on the hydrogen fixture with its default solver.
    root = Path(__file__).resolve().parents[1]
    script = root / "bin/run_horton_wpart.py"
    wavefunction = root / "tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    dipoles = {}
    for basis, shells in [("gbasis0", 4), ("set2-11-ravqz", 9)]:
        # Keep each CLI run and its result files in a separate directory.
        directory = tmp_path / basis
        directory.mkdir()
        monkeypatch.chdir(directory)
        monkeypatch.delenv("RUN_HORTON_HOME", raising=False)
        args = [str(script), "--example", "--method", "GISA", "--basis", basis, "--wfn", str(wavefunction)]
        monkeypatch.setattr(sys, "argv", args)
        runpy.run_path(str(script), run_name="__main__")
        monkeypatch.setattr(sys, "argv", [str(script), "horton_wpart_controller.yml", "--exc"])
        runpy.run_path(str(script), run_name="__main__")

        # Verify the basis size, default solver and one electron on each H atom.
        config = yaml.safe_load(Path("horton_wpart_controller.yml").read_text())
        assert config["solver"] == "quadprog"
        solution = yaml.safe_load(Path("results_supp/solution.yml").read_text())
        populations = np.array([site["final_coefficients"] for site in solution["basis_expansions"]])
        assert populations.shape == (2, shells)
        np.testing.assert_allclose(populations.sum(axis=1), 1, atol=1e-4)

        # Read Q10 on the first hydrogen from the rank-one row of the ORIENT export.
        lines = Path("moment.mom").read_text().splitlines()
        headers = [i for i, line in enumerate(lines) if line.split()[-2:] == ["Rank", "4"]]
        assert len(headers) == 2
        dipoles[basis] = float(lines[headers[0] + 2].split()[0])

    # The basis effect must exceed the six-decimal precision of the moment file.
    assert abs(dipoles["gbasis0"] - dipoles["set2-11-ravqz"]) > 1e-5
