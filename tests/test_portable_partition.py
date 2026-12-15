"""Execute the standalone reproduction file for a small molecular calculation."""
import lzma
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
    config = dict(method=method, density={"wave_function": {"wfn_file": str(wfn)}}, output={"horton_atomic_moments": True}, hardware_setup={"num_threads": 1},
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
    assert not (tmp_path / "moment.mom").exists()
    assert not (tmp_path / "results_supp/solution.yml").exists()
    results = yaml.safe_load((tmp_path / "store_results.yml").read_text())
    moments = yaml.safe_load((tmp_path / results["files"]["multipoles"]).read_text())
    assert len(moments["sites"]) == 2
    np.testing.assert_allclose([site["charge"] for site in moments["sites"]], 0, atol=1e-4)

    # Import both native files through QCP and compare the physical site data.
    from qcp_objects.objects.properties import DistributedMultipoleMoments
    from qcp_objects.objects.isa import Stockholder_Partitioning

    distribution = DistributedMultipoleMoments.from_horton_output(moments)
    weights = yaml.safe_load((tmp_path / results["files"]["weights"]).read_text())
    fitted = Stockholder_Partitioning.from_horton_output(weights)
    assert fitted.atom_types == ["H", "H"]
    np.testing.assert_allclose(fitted.centers, weights["coordinates"])
    for index, site in enumerate(moments["sites"]):
        expected = site["spherical"]
        for rank, tag in distribution.tag_to_rank.items():
            if rank <= moments["lmax"]:
                np.testing.assert_array_equal(distribution.spherical_moments[index][tag],
                                              expected[rank ** 2:(rank + 1) ** 2])
        rows = np.asarray(weights[f"bs_info_{index}"])
        basis = fitted.basis_expansions[index]
        np.testing.assert_allclose(basis.coefficients, rows[:, 2])
        np.testing.assert_allclose(np.ravel(basis.exponent_scales), rows[:, 1])
        np.testing.assert_allclose(np.ravel(basis.exponent_orders), rows[:, 0])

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
    job = horton_wpart_controller(method="GISA", density={"wave_function": {"wfn_file": str(wfn)}}, grid=settings)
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

    # A wrapper run with the default cleanup policy preserves the supplied archive.
    config = {"method": "GISA", "density": density}
    (tmp_path / "reuse.yml").write_text(yaml.safe_dump(config))
    cli = Path(__file__).resolve().parents[1] / "bin/run_horton_wpart.py"
    subprocess.run([sys.executable, cli, "reuse.yml", "--exc"], cwd=tmp_path, check=True)
    assert archive.read_bytes() == before
    manifest = yaml.safe_load((tmp_path / "store_results.yml").read_text())
    assert Path(manifest["files"]["density"]) == archive

    # An explicit, incompatible grid must fail before publishing a script.
    mismatch = horton_wpart_controller(method="GISA", density=density, grid={})
    with pytest.raises(ValueError, match="Grid configuration"):
        write_script(mismatch, tmp_path / "mismatch.py")
    assert not (tmp_path / "mismatch.py").exists()


@pytest.mark.parametrize("keep", [False, True])
def test_wrapper_exports_from_saved_results(tmp_path, keep):
    from shutil import copyfile
    from qcp_objects.objects.isa import Stockholder_Partitioning
    from qcp_objects.objects.properties import DistributedMultipoleMoments

    # The wrapper publishes both QCP exports after the generated job finishes.
    root = Path(__file__).resolve().parents[1]
    wave = tmp_path / "hydrogen.fchk"
    copyfile(root / "tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk", wave)
    if not keep:
        archive = tmp_path / "H2 example.fchk.xz"
        archive.write_bytes(lzma.compress(wave.read_bytes()))
        wave.unlink()
        wave = archive
    config = dict(method="LISA", basis="gbasis0", lmax=5, density={"wave_function": {"wfn_file": wave.name}}, output={"horton_atomic_moments": True},
                  hardware_setup={"num_threads": 1})
    config["density"]["keep_density"] = keep
    (tmp_path / "job.yml").write_text(yaml.safe_dump(config))
    cli = [sys.executable, str(root / "bin/run_horton_wpart.py"), "job.yml"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root / "src"), os.environ.get("PYTHONPATH", ""))))
    subprocess.run([*cli, "--exc"], cwd=tmp_path, env=env, check=True)
    files = yaml.safe_load((tmp_path / "store_results.yml").read_text())["files"]
    assert (files["moments"], files["solution"]) == ("moment.mom", "results_supp/solution.yml")
    orient = DistributedMultipoleMoments(tmp_path / files["moments"])
    assert orient.max_rank == 5 and len(orient.atom_types) == 2
    stockholder = Stockholder_Partitioning.from_file(tmp_path / files["solution"])
    assert isinstance(stockholder, Stockholder_Partitioning)
    assert stockholder.atom_types == ["H", "H"]
    midpoint = np.mean(stockholder.centers, axis=0)
    np.testing.assert_allclose(stockholder.partition_weights(midpoint), [0.5, 0.5], atol=1e-5)

    # The original input survives cleanup. Replay can restore its plain copy from the archive.
    archives = list((tmp_path / "tmp.files").glob("*.npz"))
    assert len(archives) == int(keep)
    assert ("density" in files) == keep
    if keep:
        assert archives == [Path(files["density"])]
    else:
        assert wave.is_file()
        assert not (tmp_path / "tmp.files").exists()
        header = (tmp_path / "job_script.py").read_text().splitlines()
        restore = next(line.removeprefix("# ") for line in header if line.startswith("# mkdir -p tmp.files"))
        subprocess.run(["sh", "-c", restore], cwd=tmp_path, check=True)
        replay = tmp_path / "replay"
        replay.mkdir()
        subprocess.run([sys.executable, tmp_path / "job_script.py"], cwd=replay, env=env, check=True)
        reference = yaml.safe_load((tmp_path / files["multipoles"]).read_text())
        actual = yaml.safe_load((replay / files["multipoles"]).read_text())
        for saved, regenerated in zip(reference["sites"], actual["sites"], strict=True):
            np.testing.assert_allclose(saved["spherical"], regenerated["spherical"], rtol=0, atol=1e-10)

    # Replay the exports from raw results after the job and its inputs have been removed.
    exports = [tmp_path / files[name] for name in ("moments", "solution")]
    expected = [path.read_bytes() for path in exports]
    for path in [*exports, wave, *archives, tmp_path / files["multipoles"], tmp_path / "job_script.py"]:
        path.unlink()
    subprocess.run([*cli, "--postprocess"], cwd=tmp_path, env=env, check=True)
    assert [path.read_bytes() for path in exports] == expected
