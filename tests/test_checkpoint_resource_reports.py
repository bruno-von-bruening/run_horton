from pathlib import Path
import signal
import subprocess
import sys

import pytest
import yaml
from qcp_global_utils.shell_processes.resource_report import ProcessResourceUsage

from qcp_run_horton import run_horton


def test_relocated_density_resources(tmp_path, monkeypatch):
    # Run two separate H2 jobs with only the checkpoint transferred between them.
    wfn = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    shared = tmp_path / "registry.npz"
    original_cost = None
    for reused in (False, True):
        work = tmp_path / ("reuse" if reused else "fresh")
        work.mkdir()
        monkeypatch.chdir(work)
        density = {"wave_function": str(wfn), "keep_density": not reused}
        if reused:
            density["density_file"] = str(shared)
        config = dict(method="MBIS", hardware_setup={"num_threads": 1}, density=density)
        Path("job.yml").write_text(yaml.safe_dump(config))
        run_horton("job.yml")

        # Verify the typed whole-run measurement and both registered phase reports.
        manifest = yaml.safe_load(Path("store_results.yml").read_text())
        usage = manifest["resource_usage"]
        whole = ProcessResourceUsage.model_validate(usage["whole_run"])
        assert whole.wall_seconds >= usage["horton"]["wall_seconds"] > 0
        assert yaml.safe_load(Path(manifest["files"]["whole_run_resources"]).read_text()) == usage["whole_run"]
        assert yaml.safe_load(Path(manifest["files"]["main_run_resources"]).read_text()) == usage["horton"]
        report = yaml.safe_load(Path(manifest["files"]["density_resources"]).read_text())
        assert report == usage["density_evaluation"]
        assert report.pop("reused") is reused
        assert not list(work.rglob("*.resources.yml"))

        # A caller-owned, renamed checkpoint retains its measurement without a sibling file.
        if reused:
            assert shared.is_file() and report == original_cost
            assert manifest["timings"]["density_evaluation"] == 0.0
        else:
            original_cost = report
            assert report["wall_seconds"] == manifest["timings"]["density_evaluation"] > 0
            Path(manifest["files"]["density"]).rename(shared)


@pytest.mark.parametrize("phase", ["density", "horton"])
def test_killed_child_leaves_resource_reports(tmp_path, monkeypatch, phase):
    from qcp_global_utils.shell_processes import memory_scope

    # Kill a child at the same boundary where the systemd memory scope reports SIGKILL.
    def run_child(argv, limit):
        if phase == "density" or "qcp_density_operations.density_checkpoint" not in argv:
            return subprocess.run([sys.executable, "-c", f"import os; os.kill(os.getpid(), {int(signal.SIGKILL)})"], check=True)
        return subprocess.run(argv, check=True)

    monkeypatch.setattr(memory_scope, "run_in_memory_scope", run_child)
    monkeypatch.chdir(tmp_path)
    wave = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    job = dict(method="MBIS", density={"wave_function": str(wave)}, hardware_setup={"memory_limit": "1G", "num_threads": 1})
    Path("job.yml").write_text(yaml.safe_dump(job))

    # The parent publishes completed samples and propagates the original kill.
    with pytest.raises(RuntimeError, match="killed while running under") as failure:
        run_horton("job.yml")
    assert failure.value.__cause__.returncode == -signal.SIGKILL
    reports = Path("results_supp")
    whole = ProcessResourceUsage.model_validate(yaml.safe_load((reports / "whole_run_resources.yml").read_text()))
    density = yaml.safe_load((reports / "density_resources.yml").read_text())
    assert density.pop("reused") is False
    assert whole.wall_seconds >= ProcessResourceUsage.model_validate(density).wall_seconds > 0
    main_report = reports / "main-run_ressources.yml"
    assert main_report.exists() == (phase == "horton")
    if phase == "horton":
        fit = ProcessResourceUsage.model_validate(yaml.safe_load(main_report.read_text()))
        assert fit.peak_rss_bytes > 0 and whole.wall_seconds >= fit.wall_seconds > 0
    assert not Path("store_results.yml").exists()
