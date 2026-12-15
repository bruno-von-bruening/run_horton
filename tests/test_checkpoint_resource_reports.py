from pathlib import Path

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
