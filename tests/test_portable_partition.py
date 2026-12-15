"""Execute the standalone reproduction file for a small molecular calculation."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml


@pytest.mark.parametrize("method", ["LISA", "GISA", "MBIS"])
def test_portable_partition(tmp_path, method):
    root = Path(__file__).resolve().parents[1]
    wfn = root / "tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    config = dict(method=method, wfn_file=str(wfn), hardware_setup={"num_threads": 1},
                  solver_settings={"maxiter": 400, "threshold": 1e-6})
    if method != "MBIS":
        config["basis"] = "gbasis0"
    (tmp_path / "input.yml").write_text(yaml.safe_dump(config))
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    subprocess.run([sys.executable, str(root / "bin/run_horton_wpart.py"), "input.yml", "--script-name", "partition.py"],
                   cwd=tmp_path, env=env, check=True)

    # Replay the generated job with both QCP packages explicitly unavailable.
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "import sys\nclass Block:\n"
        "    def find_spec(self, name, *args):\n"
        "        if name.split('.')[0] in ('qcp_run_horton', 'qcp_density_operations'):\n"
        "            raise ImportError(name)\nsys.meta_path.insert(0, Block())\n")
    subprocess.run([sys.executable, "partition.py"], cwd=tmp_path, env=dict(env, PYTHONPATH=str(guard)), check=True)
    results = yaml.safe_load((tmp_path / "store_results.yml").read_text())
    moments = yaml.safe_load((tmp_path / results["files"]["multipoles"]).read_text())
    assert len(moments["sites"]) == 2
    np.testing.assert_allclose([site["charge"] for site in moments["sites"]], 0, atol=1e-4)
