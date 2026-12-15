import runpy
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from threadpoolctl import threadpool_info

from qcp_run_horton.execution import run_horton
from qcp_run_horton.execution.main import main
from qcp_run_horton.parse.controller import horton_wpart_controller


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
    script = Path(__file__).resolve().parents[1] / "bin/run_horton_wpart.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--example"])
    runpy.run_path(str(script), run_name="__main__")
    config = yaml.safe_load(next(tmp_path.glob("*.yml")).read_text())
    assert config["hardware_setup"] == {"num_threads": None, "memory_limit": None}


@pytest.mark.parametrize("threads", [2, 1])
def test_partition_thread_limit(tmp_path, monkeypatch, threads):
    # Run a small MBIS job with the configured number of threads.
    wfn = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    grid = {"radial": {"scheme": "exponential", "points": 80}, "angular": {"scheme": "fixed", "points": 110}}
    config = dict(method="MBIS", density={"wave_function": {"wfn_file": str(wfn)}}, hardware_setup={"num_threads": threads}, grid=grid)
    monkeypatch.chdir(tmp_path)
    Path("input.yaml").write_text(yaml.safe_dump(config))
    unrelated = Path("tmp.other-job")
    unrelated.write_text("unrelated")

    # Inspect the numerical libraries while the partition is being calculated.
    expected = threads
    from horton_part import MBISWPart
    partition = MBISWPart.do_partitioning
    observed = []

    def inspect_partition(*args, **kwargs):
        observed.append({pool["num_threads"] for pool in threadpool_info()})
        return partition(*args, **kwargs)

    monkeypatch.setattr(MBISWPart, "do_partitioning", inspect_partition)
    previous = {p["filepath"]: p["num_threads"] for p in threadpool_info()}
    main("input.yaml")

    assert observed and all(counts == {expected} for counts in observed)

    # Verify the run metadata and the calling process's restored thread limits.
    assert yaml.safe_load(Path("store_results.yml").read_text())["settings"]["hardware_setup"]["num_threads"] == expected
    assert yaml.safe_load(Path("input.yaml").read_text())["hardware_setup"]["num_threads"] == expected
    assert unrelated.read_text() == "unrelated"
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
