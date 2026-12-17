import runpy
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from threadpoolctl import threadpool_info

from qcp_run_horton.execution import run_horton
from qcp_run_horton.execution.main import main
from qcp_run_horton.parse.controller import KernelSettings, horton_wpart_controller


def test_job_memory_scope(tmp_path, monkeypatch):
    import subprocess
    from qcp_global_utils.shell_processes import memory_scope

    # Run each real worker command while substituting only the systemd boundary.
    wfn = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(dict(method="MBIS", density={"wave_function": {"wfn_file": str(wfn)}},
                                        hardware_setup={"memory_limit": "512m"})))
    calls = []

    def capture(argv, limit):
        calls.append((argv, limit))
        return subprocess.run(argv, check=True)

    monkeypatch.setattr(memory_scope, "run_in_memory_scope", capture)
    run_horton.run_horton(path)
    assert [limit for _, limit in calls] == ["512M", "512M"]
    assert "qcp_density_operations.density_checkpoint" in calls[0][0]
    assert Path(calls[1][0][-1]) == tmp_path / "input_script.py"
    assert Path("moment.mom").is_file()


def test_generated_thread_setting(tmp_path, monkeypatch):
    # Exercise argument parsing and template serialization together.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["qcp_run_horton", "--example"])
    runpy.run_module("qcp_run_horton", run_name="__main__")
    config = yaml.safe_load(next(tmp_path.glob("*.yml")).read_text())
    assert config["hardware_setup"] == {"num_threads": None, "memory_limit": None}


def test_partition_thread_limit(tmp_path, monkeypatch):
    # Run a small MBIS job with a thread limit from YAML.
    wfn = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    grid = {"radial": {"scheme": "exponential", "points": 80}, "angular": {"scheme": "fixed", "points": 110}}
    config = dict(method="MBIS", density={"wave_function": {"wfn_file": str(wfn)}}, hardware_setup={"num_threads": 2}, grid=grid)
    monkeypatch.chdir(tmp_path)
    input_path = Path("input.yml")
    original_yaml = "# Keep this input comment\n" + yaml.safe_dump(config)
    input_path.write_text(original_yaml)
    original_hash = horton_wpart_controller(str(input_path)).results_metadata()["hash_of_config_file"]

    # Inspect the numerical libraries while the partition is being calculated.
    expected = 2
    from horton_part import MBISWPart
    partition = MBISWPart.do_partitioning
    observed = []

    def inspect_partition(*args, **kwargs):
        observed.append({pool["num_threads"] for pool in threadpool_info()})
        return partition(*args, **kwargs)

    monkeypatch.setattr(MBISWPart, "do_partitioning", inspect_partition)
    previous = {p["filepath"]: p["num_threads"] for p in threadpool_info()}
    main("input.yml")

    assert observed and all(counts == {expected} for counts in observed)

    # Verify the run metadata and the calling process's restored thread limits.
    manifest = yaml.safe_load(Path("store_results.yml").read_text())
    assert manifest["settings"]["hardware_setup"]["num_threads"] == expected
    assert manifest["hash_of_config_file"] == original_hash
    assert input_path.read_text() == original_yaml
    current = {p["filepath"]: p["num_threads"] for p in threadpool_info()}
    assert previous.items() <= current.items()


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True])
def test_invalid_thread_limit(invalid):
    # Only positive integer limits can be passed to the runtime libraries.
    with pytest.raises(ValidationError, match="num_threads"):
        horton_wpart_controller(method="MBIS", density={"wave_function": {"wfn_file": "example.fchk"}}, hardware_setup={"num_threads": invalid})


def test_top_level_thread_limit_is_rejected():
    # Require the hardware section even for an otherwise valid thread count.
    with pytest.raises(ValidationError) as error:
        horton_wpart_controller(method="MBIS", density={"wave_function": {"wfn_file": "example.fchk"}}, num_threads=2)
    assert any(issue["loc"] == ("num_threads",) and issue["type"] == "extra_forbidden"
               for issue in error.value.errors())


@pytest.mark.parametrize(("flag", "value", "field"), [
    ("--method", "ISA", "method"), ("--basis", "none", "basis"),
    ("--wfn", "new.fchk", "density.wave_function.wfn_file"), ("--lmax", "5", "lmax"),
    ("--num_threads", "1", "unrecognized arguments"),
    ("--density-block-size", "512", "unrecognized arguments"), ("--memory-limit", "8G", "unrecognized arguments"),
])
def test_existing_controller_rejects_options(tmp_path, monkeypatch, capsys, flag, value, field):
    # Reject overrides before reading or modifying any job file.
    monkeypatch.chdir(tmp_path)
    path = Path("input.yml")
    path.write_bytes(b"# controller input\n")
    monkeypatch.setattr(sys, "argv", ["qcp_run_horton", str(path), flag, value, "--exc"])
    with pytest.raises(SystemExit) as error:
        runpy.run_module("qcp_run_horton", run_name="__main__")
    assert error.value.code == 2
    assert field in capsys.readouterr().err
    assert path.read_bytes() == b"# controller input\n"
    assert list(tmp_path.iterdir()) == [path.resolve()]


def test_global_cvxopt_block_default_in_edited_example(tmp_path):
    # The schema and a newly constructed settings model advertise the same default.
    assert KernelSettings.model_json_schema()["properties"]["solver_block_size"]["default"] == 8192
    assert KernelSettings().solver_block_size == 8192

    # Changing the solver in an ordinary LISA example picks up its block default.
    path = tmp_path / "settings.yml"
    horton_wpart_controller.write_example(path, method="LISA", density={"wave_function": "sample.fchk"})
    values = yaml.safe_load(path.read_text())
    assert "solver_block_size" not in values["kernel_settings"]
    values["solver"] = "global-cvxopt_custom"
    path.write_text(yaml.safe_dump(values))
    assert horton_wpart_controller(path).kernel_settings.solver_block_size == 8192


def test_nested_execution_settings(tmp_path):
    # Resource limits and computational kernel sizes have separate YAML sections.
    base = dict(method="MBIS", density={"wave_function": {"wfn_file": "sample.fchk"}})
    nested = horton_wpart_controller(**base, hardware_setup={"num_threads": 2, "memory_limit": "512m"},
                                     kernel_settings={"solver_tile_size": 64})
    path = tmp_path / "settings.yml"
    nested.write(path)
    config = yaml.safe_load(path.read_text())
    assert config["hardware_setup"] == {"memory_limit": "512M", "num_threads": 2}
    assert config["kernel_settings"] == {"density_block_size": None,
                                         "solver_tile_size": 64, "require_native": False}
    assert not {"num_threads", "memory_limit", "solver_tile_size"}.intersection(config)

    # Reject conflicting declarations and invalid limits before starting a job.
    with pytest.raises(ValidationError, match="memory_limit"):
        horton_wpart_controller(**base, memory_limit="512m")
    with pytest.raises(ValidationError, match="num_threads"):
        horton_wpart_controller(**base, num_threads=1, hardware_setup={"num_threads": 2})
    with pytest.raises(ValidationError, match="memory_limit"):
        horton_wpart_controller(**base, hardware_setup={"memory_limit": "0G"})
    with pytest.raises(ValidationError, match="solver_tile_size"):
        horton_wpart_controller(**base, solver_tile_size=64)
    with pytest.raises(ValidationError, match="solver_tile_size"):
        horton_wpart_controller(**base, kernel_settings={"solver_tile_size": 0})
