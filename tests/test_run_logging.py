import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
import numpy as np
from qcp_objects.file_readers.camcasp_reader import read_mom_file
from qcp_objects.objects.properties import DistributedMultipoleMoments

from qcp_run_horton.parse.controller import horton_wpart_controller

ROOT = Path(__file__).resolve().parents[1]


def run_cli(directory, config, filename="input.yml", extra_args=(), **streams):
    # Exercise the checkout with the installed numerical dependencies.
    (directory / filename).write_text(yaml.safe_dump(config))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-m", "qcp_run_horton", filename, "--exc", *extra_args],
                          cwd=directory, env=env, text=True, **streams)


@pytest.mark.parametrize(("method", "solver"), [
    ("ISA", None), ("MBIS", None), ("GISA", None), ("LISA", "sc"), ("LISA", "global-cvxopt_custom"),
])
def test_weights_only(tmp_path, method, solver):
    # Explicit null suppresses both common-grid and optional atomic-grid moments.
    wave = ROOT / "tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    config = dict(method=method, solver=solver, lmax=None, hardware_setup={"num_threads": 1},
                  density={"wave_function": {"wfn_file": str(wave)}},
                  output={"horton_atomic_moments": True})
    result = run_cli(tmp_path, config, capture_output=True)
    assert result.returncode == 0, result.stderr
    manifest = yaml.safe_load((tmp_path / "store_results.yml").read_text())
    assert manifest["settings"]["lmax"] is None
    assert not {"moments", "aim_moments", "multipoles"}.intersection(manifest["files"])
    assert (tmp_path / manifest["files"]["solution"]).is_file()
    assert not (tmp_path / "moment.mom").exists()
    assert not (tmp_path / "own_eval_mom.yml").exists()
    assert "partition.do_moments()" not in (tmp_path / "input_script.py").read_text()

    # The final LISA objective is independent of the optional moment integration.
    if method == "LISA":
        diagnostics = yaml.safe_load((tmp_path / manifest["files"]["kld_derivatives"]).read_text())
        assert np.isfinite(diagnostics["kld"])
        assert diagnostics["solver"] == solver


@pytest.mark.parametrize("lmax", [4, 5])
def test_horton_config_loads_after_run(tmp_path, lmax):
    # Execute a hydrogen calculation with the named controller file.
    wavefunction = ROOT / "tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    config = dict(method="MBIS", lmax=lmax, hardware_setup={"num_threads": 1},
                  density={"wave_function": {"wfn_file": str(wavefunction)}},
                  output={"horton_atomic_moments": True})
    decimals = 8
    if lmax == 4:
        decimals = 4
        config["output"]["mom_file_decimals"] = decimals
    result = run_cli(tmp_path, config, filename="horton_config.yml", capture_output=True)
    assert result.returncode == 0, result.stderr

    # Parse the actual ORIENT export and compare every component at its written precision.
    moment_file = tmp_path / "moment.mom"
    lines = moment_file.read_text().splitlines()
    assert "! Coordinates use fixed-point notation with 10 decimal places." in lines
    assert any(line.startswith(f"! For readability, moments use fixed-point notation with {decimals} decimal places")
               for line in lines)
    for line in lines:
        if line and not line.startswith("!"):
            tokens = line.split()[1:4] if "Rank" in line else line.split()
            precision = 10 if "Rank" in line else decimals
            assert all(re.fullmatch(rf"-?\d+\.\d{{{precision}}}", token) for token in tokens)
    moments = read_mom_file(str(moment_file))
    manifest = yaml.safe_load((tmp_path / "store_results.yml").read_text())
    aim = DistributedMultipoleMoments(**yaml.safe_load((tmp_path / manifest["files"]["aim_moments"]).read_text()))
    assert moments.atom_types == aim.atom_types
    np.testing.assert_array_equal(moments.atom_coordinates, np.round(aim.atom_coordinates, 10))
    for parsed, site in zip(moments.site_dmp_di, aim.spherical_moments, strict=True):
        for rank in range(lmax + 1):
            tag = moments.tag_to_rank[rank]
            np.testing.assert_array_equal(parsed[tag], [round(value, decimals) for value in site[tag]])

    # Reload the original input from disk after partitioning and postprocessing.
    restored = horton_wpart_controller(str(tmp_path / "horton_config.yml"))
    assert isinstance(restored, horton_wpart_controller)
    assert restored.model_dump() == horton_wpart_controller(**config).model_dump()


@pytest.mark.parametrize("redirected", [False, True])
def test_live_partition_logs(tmp_path, redirected):
    # The coarse hydrogen grid triggers the runner's electron-count accuracy warning.
    config = dict(method="MBIS", hardware_setup={"num_threads": 1}, kernel_settings={"density_block_size": 193 if redirected else 512}, density={"wave_function": {"wfn_file": str(ROOT / "tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk")}},
                  grid={"radial": {"scheme": "becke", "points": 12}, "angular": {"scheme": "fixed", "points": 26}})
    out = tmp_path / "shell_output.out"
    err = tmp_path / "shell_output.err"
    if redirected:
        with out.open("w") as stdout, err.open("w") as stderr:
            result = run_cli(tmp_path, config, stdout=stdout, stderr=stderr)
    else:
        # Stale progress and errors from the previous invocation should disappear.
        out.write_text("previous run\n")
        err.write_text("previous run\n")
        result = run_cli(tmp_path, config, capture_output=True)
    assert result.returncode == 0, err.read_text()

    # Each stage appears once and the same records reach the appropriate console stream.
    progress = out.read_text()
    assert "previous run" not in progress
    assert "previous run" not in err.read_text()
    stages = ("Generating HORTON-Part script", "Loading wavefunction", "Hashing wavefunction input",
              "Loading evaluated density and molecular grid", "Optimizing MBIS partition weights",
              "Writing partition outputs", "Postprocessing MBIS results")
    markers = [line for line in progress.splitlines() if line.startswith(("START SECTION:", "DONE SECTION:"))]
    assert len(markers) == 2 * len(stages)
    for index, stage in enumerate(stages):
        assert markers[2 * index].startswith("START SECTION: " + stage)
        assert re.fullmatch(r"DONE SECTION: took \d+\.\d \[s\]!", markers[2 * index + 1])
    block_size = 193 if redirected else 512
    assert progress.count(f"Evaluated the first density batch ({block_size} grid points).") == 1
    assert "Grid size of molecular grid" in progress
    assert "RuntimeWarning: Electron count: integrated" in err.read_text()
    if not redirected:
        assert all(line in result.stdout for line in progress.splitlines())
        assert err.read_text() == result.stderr
    assert "Output files are listed in store_results.yml" in progress
    manifest = yaml.safe_load((tmp_path / "store_results.yml").read_text())
    assert manifest["settings"]["kernel_settings"]["density_block_size"] == block_size
    version = subprocess.check_output([sys.executable, "-m", "qcp_run_horton", "--version"],
                                      cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT / "src")), text=True)
    assert manifest["qcp_run_horton_version"] == version.strip()
    assert manifest["files"]["moments"] == "moment.mom"
    assert manifest["files"]["solution"] == "results_supp/solution.yml"
    assert not (tmp_path / "results.json").exists()


def test_cli_error_mirrored(tmp_path):
    # Input errors occur before grid construction and must also reach the error log.
    result = run_cli(tmp_path, {"method": "invalid"}, capture_output=True)
    assert result.returncode != 0
    diagnostic = "ERROR HORTON calculation failed"
    assert diagnostic in result.stderr and diagnostic in (tmp_path / "shell_output.err").read_text()
