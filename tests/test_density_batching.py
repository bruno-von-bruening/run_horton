"""Check that the provider's batch boundaries preserve a LISA calculation."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from qcp_run_horton.execution import density_checkpoint
from qcp_run_horton.execution.generate_script import write_script
from qcp_run_horton.parse.controller import horton_wpart_controller


def test_lisa_density_batches(tmp_path, monkeypatch, capsys):
    # Exercise both batch policies on separate checkpoints for the same H2 job.
    wave = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    grid = {"angular": {"scheme": "fixed", "points": 50}, "radial": {"scheme": "becke", "points": 40}}
    prepare = density_checkpoint.prepare_density_checkpoint
    calls = []

    def record_settings(*args, **kwargs):
        calls.append((kwargs["block_size"], kwargs["max_threads"]))
        return prepare(*args, **kwargs)

    monkeypatch.setattr(density_checkpoint, "prepare_density_checkpoint", record_settings)
    results = []
    for block in (None, 257):
        directory = tmp_path / str(block)
        directory.mkdir()

        # Use the reference self-consistent solver so CVXOPT does not amplify batch roundoff.
        job = horton_wpart_controller(method="LISA", solver="sc", basis="gbasis0", grid=grid,
                                      density={"wave_function": {"wfn_file": str(wave)}},
                                      output={"horton_atomic_moments": True},
                                      kernel_settings={"density_block_size": block}, hardware_setup={"num_threads": 1})
        script = write_script(job, directory / "partition.py")
        with np.load(next(directory.rglob("*.npz")), allow_pickle=False) as archive:
            samples = {key: archive[key] for key in ("points", "weights", "density")}
            metadata = yaml.safe_load(archive["provenance_yaml"].item())
            evaluator = metadata["evaluator"]
            assert evaluator["max_threads"] == 1
            assert evaluator["block_size"] > 0
            if block:
                assert evaluator["block_size"] == block
                assert evaluator["block_count"] == 16
                assert len(samples["density"]) % block == 145

        # Run the actual partition script against each provider-produced checkpoint.
        subprocess.run([sys.executable, script], cwd=directory, check=True, capture_output=True)
        manifest = yaml.safe_load((directory / "store_results.yml").read_text())
        moments = yaml.safe_load((directory / manifest["files"]["multipoles"]).read_text())
        results.append((samples, moments["sites"]))

    # Compare every ordered sample and every component, including the tail batch.
    assert calls == [(None, 1), (257, 1)]
    assert capsys.readouterr().out.count("Evaluated the first density batch") == 2
    (auto, auto_sites), (fixed, fixed_sites) = results
    np.testing.assert_array_equal(auto["points"], fixed["points"])
    np.testing.assert_array_equal(auto["weights"], fixed["weights"])
    np.testing.assert_allclose(auto["density"], fixed["density"], rtol=1e-13, atol=1e-15)
    assert len(auto_sites) == len(fixed_sites) == 2
    for a, b in zip(auto_sites, fixed_sites):
        for field in ("charge", "spherical", "cartesian"):
            np.testing.assert_allclose(a[field], b[field], rtol=0, atol=1e-10)


def test_memory_scoped_checkpoint_uses_job_limits(tmp_path, monkeypatch):
    from qcp_global_utils.shell_processes import memory_scope

    # Run the real provider CLI at the memory-scope boundary without requiring systemd.
    wave = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    job = horton_wpart_controller(method="LISA", density={"wave_function": {"wfn_file": str(wave)}}, kernel_settings={"density_block_size": 257},
                                  grid={"radial": {"scheme": "becke", "points": 20},
                                        "angular": {"scheme": "fixed", "points": 50}},
                                  hardware_setup={"num_threads": 2, "memory_limit": "1G"})
    calls = []
    def run_provider(argv, limit):
        calls.append((argv, limit))
        return subprocess.run(argv, check=True, capture_output=True)

    monkeypatch.setattr(memory_scope, "run_in_memory_scope", run_provider)
    output = density_checkpoint.prepare_job_density(job, wave, tmp_path)
    (argv, limit), = calls
    assert limit == job.hardware_setup.memory_limit
    assert argv[argv.index("--max-threads") + 1] == "2"
    assert argv[argv.index("--block-size") + 1] == "257"
    staged = Path(argv[argv.index("--output") + 1])
    assert staged.name == output.name and staged.parent.parent == output.parent
    assert not staged.parent.exists()
    with np.load(output) as archive:
        assert archive["density"].shape == (2000,)
        evaluator = yaml.safe_load(archive["provenance_yaml"].item())["evaluator"]
        assert (evaluator["block_size"], evaluator["block_count"], evaluator["max_threads"]) == (257, 8, 2)


def test_kernel_settings_round_trip():
    import pytest
    from pydantic import ValidationError

    # Only the nested, positive integer option is accepted and round-tripped.
    base = dict(method="LISA", density={"wave_function": {"wfn_file": "hydrogen.fchk"}})
    job = horton_wpart_controller(**base, kernel_settings={"density_block_size": 257})
    saved = job.model_dump()
    assert saved["kernel_settings"]["density_block_size"] == 257
    assert "density_block_size" not in saved
    assert horton_wpart_controller(**saved).kernel_settings == job.kernel_settings
    assert horton_wpart_controller(**base).kernel_settings.density_block_size is None
    for invalid in (0, -1, True, 2.5):
        with pytest.raises(ValidationError, match="density_block_size"):
            horton_wpart_controller(**base, kernel_settings={"density_block_size": invalid})
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        horton_wpart_controller(**base, density_block_size=257)
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        horton_wpart_controller(**base, density_block_size=257, kernel_settings={"density_block_size": 128})
