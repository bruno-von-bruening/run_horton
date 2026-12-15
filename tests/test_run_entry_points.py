"""Exercise the CLI and Python API from outside the controller directory."""
from pathlib import Path
import re
import runpy
from shutil import copyfile
import subprocess
import sys

import numpy as np
import pytest
import yaml

from qcp_run_horton import run_horton
from qcp_run_horton.parse.controller import horton_wpart_controller


def test_export_subcommand_uses_shared_parser(tmp_path, monkeypatch):
    from qcp_versioning import package_docu

    # Exercise the shared parser while recording the requested exporter action.
    calls = []
    monkeypatch.setattr(package_docu, "main", lambda *args, **kwargs: calls.append((args, kwargs)))
    script = Path(__file__).resolve().parents[1] / "bin/run_horton_wpart.py"
    recipe = tmp_path / "run_horton_env.yml"
    arguments = [str(script), "export", "--in-place", "-f", str(recipe)]
    monkeypatch.setattr(sys, "argv", arguments)
    runpy.run_path(str(script), run_name="__main__")

    # Forward exporter options and restore the caller's argument list.
    [(packages, options)] = calls
    assert packages == ("qcp_run_horton", ("qcp_global_utils", "qcp_objects"))
    assert options["in_place"] and options["conda_env_file"] == str(recipe)
    assert sys.argv is arguments


@pytest.mark.parametrize("in_place", [False, True])
def test_export_keeps_long_git_pins_valid(tmp_path, monkeypatch, in_place):
    from qcp_versioning import package_docu

    # Export the real recipe with stable dependency versions.
    root = Path(__file__).resolve().parents[1]
    recipe = tmp_path / "run_horton_env.yml"
    copyfile(root / "install/run_horton_env.yml", recipe)
    original = yaml.safe_load(recipe.read_text())
    monkeypatch.setattr(package_docu, "make_versions", lambda packages: {
        package: "0.1.0+g123456789" for package in packages
    })
    monkeypatch.chdir(tmp_path)
    command = [str(root / "bin/run_horton_wpart.py"), "export", "-f", str(recipe)]
    monkeypatch.setattr(sys, "argv", [*command, "--in-place"] if in_place else command)
    runpy.run_path(command[0], run_name="__main__")

    # Both modes must keep the untouched density-provider pin and update the others.
    output = recipe if in_place else tmp_path / f"test_{recipe.name}"
    pip = yaml.safe_load(output.read_text())["dependencies"][-1]["pip"]
    provider = next(pin for pin in original["dependencies"][-1]["pip"] if "density_operations.git@" in pin)
    assert provider in pip
    assert all(any(pin.endswith(f"/{package}.git@123456789") for pin in pip)
               for package in ("qcp_global_utils", "qcp_objects"))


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
