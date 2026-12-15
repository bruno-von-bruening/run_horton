import json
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
    from qcp_global_utils.shell_processes import memory_scope

    # Exercise direct calls without requiring a systemd user session.
    path = tmp_path / "input.yaml"
    path.write_text("method: MBIS\nwfn_file: example.fchk\nhardware_setup:\n  memory_limit: 512m\n")
    controller = horton_wpart_controller(str(path))
    calls = []

    def capture(argv, limit):
        assert argv[:3] == [sys.executable, "-m", "qcp_run_horton.execution.run_horton"]
        calls.append((json.loads(Path(argv[3]).read_text()), limit))

    monkeypatch.setattr(memory_scope, "run_in_memory_scope", capture)
    run_horton.run_horton(controller)
    assert len(calls) == 1
    assert calls[0][0]["method"] == "MBIS"
    assert calls[0][1] == "512M"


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
    config = dict(method="MBIS", wfn_file=str(wfn), hardware_setup={"num_threads": threads}, grid=grid)
    monkeypatch.chdir(tmp_path)
    Path("input.yaml").write_text(yaml.safe_dump(config))
    unrelated = Path("tmp.other-job")
    unrelated.write_text("unrelated")

    # Inspect the numerical libraries while the partition is being calculated.
    expected = threads
    partition = run_horton.exc_partition

    def inspect_partition(*args, **kwargs):
        assert {pool["num_threads"] for pool in threadpool_info()} == {expected}
        return partition(*args, **kwargs)

    monkeypatch.setattr(run_horton, "exc_partition", inspect_partition)
    previous = {p["filepath"]: p["num_threads"] for p in threadpool_info()}
    main("input.yaml")

    # Verify the run metadata and the calling process's restored thread limits.
    assert yaml.safe_load(Path("results.yml").read_text())["num_threads"] == expected
    assert yaml.safe_load(Path("input.yaml").read_text())["hardware_setup"]["num_threads"] == expected
    assert unrelated.read_text() == "unrelated"
    current = {p["filepath"]: p["num_threads"] for p in threadpool_info()}
    assert previous.items() <= current.items()


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True])
def test_invalid_thread_limit(invalid):
    # Only positive integer limits can be passed to the runtime libraries.
    with pytest.raises(ValidationError, match="num_threads"):
        horton_wpart_controller(method="MBIS", wfn_file="example.fchk", hardware_setup={"num_threads": invalid})


def test_top_level_thread_limit_is_rejected():
    # Require the hardware section even for an otherwise valid thread count.
    with pytest.raises(ValidationError) as error:
        horton_wpart_controller(method="MBIS", wfn_file="example.fchk", num_threads=2)
    assert any(issue["loc"] == ("num_threads",) and issue["type"] == "extra_forbidden"
               for issue in error.value.errors())
