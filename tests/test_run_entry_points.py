"""Exercise the CLI and Python API from outside the controller directory."""
from pathlib import Path
import re
from shutil import copyfile
import subprocess
import sys

import numpy as np
import pytest
import yaml

from qcp_run_horton import run_horton
from qcp_run_horton.parse.controller import horton_wpart_controller


@pytest.mark.parametrize("keep", [False, True])
def test_entry_points_run_the_same_job(tmp_path, monkeypatch, keep):
    root = Path(__file__).resolve().parents[1]
    config = dict(method="LISA", basis="gbasis0", hardware_setup={"num_threads": 1},
                  output={"horton_atomic_moments": True}, density={"wave_function": "molecule.fchk", "keep_density": keep})
    results = []
    for caller in ("cli", "python", "model"):
        # Resolve the relative FCHK and script name against each controller.
        work = tmp_path / caller
        inputs = work / "inputs"
        inputs.mkdir(parents=True)
        file = inputs / "h2_controller.yaml"
        file.write_text(yaml.safe_dump(config))
        copyfile(root / "tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk", inputs / "molecule.fchk")
        monkeypatch.chdir(work)
        script = inputs / "h2_script.py"
        if caller == "cli":
            subprocess.run([sys.executable, root / "bin/run_horton_wpart.py", file, "--exc"], check=True)
        else:
            argument = str(file) if caller == "python" else horton_wpart_controller(file)
            assert run_horton(argument) == script

        # Verify the same exports, checkpoint policy and validated settings.
        assert script.is_file()
        manifest = yaml.safe_load(Path("store_results.yml").read_text())
        files = manifest["files"]
        assert ("density" in files) == keep
        assert len(list(inputs.rglob("*.npz"))) == int(keep)
        moments = yaml.safe_load(Path(files["multipoles"]).read_text())
        results.append((Path(files["moments"]).read_bytes(), yaml.safe_load(Path(files["solution"]).read_text()),
                        moments["sites"], manifest["hash_of_config_file"]))

    reference = results[0]
    for orient, solution, sites, config_hash in results[1:]:
        # The writer preserves the sign of components that round to zero.
        negative_zero = rb"-(0\.0+)\b"
        assert re.sub(negative_zero, rb" \1", orient) == re.sub(negative_zero, rb" \1", reference[0])
        assert solution == reference[1]
        assert config_hash == reference[3]
        assert len(sites) == len(reference[2]) == 2
        for site, expected in zip(sites, reference[2], strict=True):
            for key in ("charge", "spherical", "cartesian"):
                np.testing.assert_allclose(site[key], expected[key], rtol=0, atol=1e-12)
