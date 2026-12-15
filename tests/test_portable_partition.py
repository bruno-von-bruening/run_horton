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
        config["basis"] = "set2-11-ravqz" if method == "GISA" else "gbasis0"
    (tmp_path / "input.yml").write_text(yaml.safe_dump(config))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root / "src"), os.environ.get("PYTHONPATH", ""))))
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

    # Loading the archive and recomputing from the FCHK reproduce the same multipoles.
    archive = Path(results["files"]["density"])
    assert archive.is_file()
    script = (tmp_path / "partition.py").read_text()
    script = "\n".join("density_drop = None" if line.startswith("density_drop =") else line
                       for line in script.splitlines())
    (tmp_path / "fallback.py").write_text(script)
    subprocess.run([sys.executable, "fallback.py"], cwd=tmp_path, env=dict(env, PYTHONPATH=str(guard)), check=True)
    fallback = yaml.safe_load((tmp_path / results["files"]["multipoles"]).read_text())
    for saved, regenerated in zip(moments["sites"], fallback["sites"]):
        for key in ("spherical", "cartesian"):
            np.testing.assert_allclose(saved[key], regenerated[key], atol=1e-10, rtol=0)
        assert saved["charge"] == pytest.approx(regenerated["charge"], abs=1e-10)
    assert archive.is_file()


def test_provided_density_is_reused(tmp_path, monkeypatch):
    from qcp_run_horton.execution import density_checkpoint
    from qcp_run_horton.execution.generate_script import write_script
    from qcp_run_horton.parse.controller import horton_wpart_controller

    # Use a small, nondefault grid so the supplied archive determines the replay settings.
    wfn = Path(__file__).parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    settings = {"angular": {"scheme": "fixed", "points": 50}, "radial": {"scheme": "becke", "points": 20}}
    job = horton_wpart_controller(method="GISA", wfn_file=str(wfn), grid=settings)
    archive = density_checkpoint.prepare_job_density(job, wfn, tmp_path)
    before = archive.read_bytes()
    density = {"wave_function": str(wfn), "density_file": str(archive)}

    # A supplied archive never needs to be sampled again.
    def unexpected(*args, **kwargs):
        pytest.fail("Supplied density was recomputed")
    monkeypatch.setattr(density_checkpoint, "prepare_density_checkpoint", unexpected)
    reuse = horton_wpart_controller(method="GISA", density=density)
    script = write_script(reuse, tmp_path / "reuse.py")
    assert archive.name in script.read_text()
    assert archive.read_bytes() == before

    # An explicit, incompatible grid must fail before publishing a script.
    mismatch = horton_wpart_controller(method="GISA", density=density, grid={})
    with pytest.raises(ValueError, match="Grid configuration"):
        write_script(mismatch, tmp_path / "mismatch.py")
    assert not (tmp_path / "mismatch.py").exists()
