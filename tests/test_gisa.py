import json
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
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--method", "GISA", "--wfn", str(wavefunction), "--exc"])
    runpy.run_path(str(script), run_name="__main__")

    # Check the effective solver, fitted electron populations and multipole export.
    config = yaml.safe_load(Path("horton_wpart_controller_example.yaml").read_text())
    assert config["solver"] == "quadprog"
    solution = json.loads(Path("solution.json").read_text())
    populations = np.array([site["coefficients"] for site in solution["basis_expansions"]])
    assert populations.shape == (2, 4)
    np.testing.assert_allclose(populations.sum(axis=1), 1, atol=1e-4)
    assert Path("moment.mom").read_text().count("Rank 4\n") == 2
