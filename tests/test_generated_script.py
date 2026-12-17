import ast
import os
import json
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from horton_part.core.basis import evaluate_function
from qcp_objects.objects.isa import Stockholder_Partitioning
import yaml

from qcp_run_horton.execution.main import main
from qcp_run_horton.execution.function_for_import_in_script import make_pro_atom_basis
from qcp_run_horton.execution.postprocess import postprocess
from qcp_run_horton.parse.controller import horton_wpart_controller


@pytest.mark.parametrize("initials, oxygen", [(0.1, [0.1, 0.1]), ({1: 0.1, 8: [0.2, 0.3]}, [0.2, 0.3])])
def test_shared_initial_population(initials, oxygen):
    # Each atom type has its own number of radial functions.
    data = {"exponents": {1: [1.0], 8: [1.0, 2.0]}, "initials": initials}
    basis = make_pro_atom_basis(data)
    assert basis["initials"] == {1: [0.1], 8: oxygen}


def test_config_hash_uses_validated_options(tmp_path):
    # Reorder keys, change comments, and spell out a default in a second input.
    path = tmp_path / "input.yml"
    path.write_text("method: ISA\ndensity: {wave_function: {wfn_file: h2.fchk}}  # input\n")
    original = horton_wpart_controller(str(path)).results_metadata()["hash_of_config_file"]
    path.write_text("# hydrogen\noutput: {mom_file_decimals: 8}\ndensity:\n  wave_function:\n    wfn_file: h2.fchk\nmethod: ISA\n")
    assert horton_wpart_controller(str(path)).results_metadata()["hash_of_config_file"] == original

    # A change to an output option must change the input's digest.
    path.write_text(path.read_text().replace("mom_file_decimals: 8", "mom_file_decimals: 6"))
    assert horton_wpart_controller(str(path)).results_metadata()["hash_of_config_file"] != original


def test_horton_atomic_moments_opt_in(tmp_path, monkeypatch):
    # Compare the same H2 fit with the default exports and with the independent HORTON evaluation.
    wave = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    config = dict(method="LISA", solver="global-cvxopt_custom", basis="gbasis0", density={"wave_function": {"wfn_file": str(wave)}},
                  hardware_setup={"num_threads": 1})
    exports = []
    for label in ("default", "opt_in"):
        directory = tmp_path / label
        directory.mkdir()
        monkeypatch.chdir(directory)
        config["kernel_settings"] = {"solver_block_size": 256}
        enabled = label == "opt_in"
        if enabled:
            config["output"] = {"horton_atomic_moments": True}
        Path("input.yml").write_text(yaml.safe_dump(config))
        script = main("input.yml", execute=True).read_text()
        manifest = yaml.safe_load(Path("store_results.yml").read_text())
        files = manifest["files"]

        # Only the opt-in standalone script computes and advertises atomic-grid moments.
        for call in ("partition.do_charges()", "partition.do_moments()"):
            assert (call in script) == enabled
        assert ("partition.fit_coefficients()" in script) == (not enabled)
        assert ("partition.do_partitioning()" in script) == enabled
        assert ("multipoles" in files) == enabled
        assert Path("results_supp/LISA_Hortons_atomic_grid_evaluation.yml").is_file() == enabled
        assert ("Computing atomic charges and moments" in manifest["timings"]) == enabled
        exports.append([Path(files[key]).read_bytes() for key in ("aim_moments", "moments", "solution")])
    assert exports[0] == exports[1]


@pytest.mark.parametrize("solver", ["cvxopt-rescaled", "global-cvxopt_custom", "global-sc", "global-sc_custom", "global-sc-cvxopt_custom", "global-m-newton_custom",
                                    "global-m-newton-positive_custom"])
def test_lisa_solver_generated_job(tmp_path, monkeypatch, solver):
    # Exercise each opt-in solver in a generated H2 job with HORTON's four-function H basis.
    wfn = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    settings = dict(method="LISA", basis="gbasis0", solver=solver, hardware_setup={"num_threads": 1}, density={"wave_function": {"wfn_file": str(wfn)}})
    monkeypatch.chdir(tmp_path)
    Path("input.yml").write_text(yaml.safe_dump(settings))
    script = main("input.yml", execute=True)

    # Check that the generated job resolves custom solvers through the package.
    source = script.read_text()
    package_import = "from qcp_run_horton.execution.function_for_import_in_script import "
    if solver == "global-sc":
        assert package_import not in source
        assert "partition = horton_part.GlobalLinearISAWPart(" in source
    else:
        implementation = "cvxopt_rescaled" if solver == "cvxopt-rescaled" else "make_lisa_partition"
        assert package_import + implementation in source

    # Record the solver choice in the manifest and check the fitted populations.
    manifest = yaml.safe_load(Path("store_results.yml").read_text())
    assert manifest["settings"]["solver"] == solver
    if solver == "global-cvxopt_custom":
        assert manifest["settings"]["kernel_settings"]["solver_block_size"] == 8192
        assert "partition.fit_coefficients()" in source
    weights = yaml.safe_load(Path(manifest["files"]["weights"]).read_text())
    assert weights["method"] == ("glisa" if solver.startswith("global-") else "lisa")
    solution = yaml.safe_load(Path(manifest["files"]["solution"]).read_text())
    assert solution["converged"]
    assert all(np.isfinite(site["final_coefficients"]).all() for site in solution["basis_expansions"])
    if solver == "global-m-newton-positive_custom":
        assert all(np.all(np.asarray(site["final_coefficients"]) > 0) for site in solution["basis_expansions"])


@pytest.mark.parametrize("backend", ["native", "fallback", "required_missing", "dense"])
def test_generated_blocked_lisa_backend(tmp_path, monkeypatch, backend):
    from qcp_run_horton.execution import fortran_grid

    # Use the built library when available and simulate an unavailable kernel for the other cases.
    if backend == "native":
        if fortran_grid._load_kernel() is None:
            pytest.skip("Fortran OpenMP library was not built")
    else:
        monkeypatch.setattr(fortran_grid, "_load_kernel", lambda: None)

    # Exercise the setting through a generated H2 job.
    wfn = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    settings = dict(method="LISA", basis="gbasis0", solver="global-cvxopt_custom", density={"wave_function": {"wfn_file": str(wfn)}},
                    hardware_setup={"num_threads": 1},
                    kernel_settings={"require_native": backend in ("native", "required_missing")})
    if backend == "dense":
        settings["kernel_settings"]["solver_block_size"] = None
    monkeypatch.chdir(tmp_path)
    Path("input.yml").write_text(yaml.safe_dump(settings))

    if backend == "required_missing":
        with pytest.raises(RuntimeError, match="requires the Fortran/OpenMP global LISA evaluator"):
            main("input.yml", execute=True)
        assert not Path("solution.yml").exists()
        return

    script = main("input.yml", execute=True)
    if backend == "dense":
        assert "partition.do_partitioning()" in script.read_text()
        assert yaml.safe_load(Path("store_results.yml").read_text())["settings"]["kernel_settings"]["solver_block_size"] is None
        return
    log = Path("shell_output.out").read_text() + Path("shell_output.err").read_text()
    expected = "Fortran global LISA grid evaluator" if backend == "native" else "Python global LISA block evaluator"
    assert expected in log


@pytest.mark.parametrize("status", [-9, 137, 1])
def test_memory_scope_error_reports_killed_job(monkeypatch, status):
    from qcp_global_utils.shell_processes import memory_scope
    from qcp_run_horton.execution.memory_limit import run_with_memory_limit

    # Simulate both ways a killed process can be reported and an ordinary error.
    failure = subprocess.CalledProcessError(status, ["systemd-run"])

    def fail(argv, limit):
        assert limit == "8G"
        raise failure

    monkeypatch.setattr(memory_scope, "run_in_memory_scope", fail)
    if status == 1:
        with pytest.raises(subprocess.CalledProcessError) as error:
            run_with_memory_limit(["python", "input_script.py"], "8G")
        assert error.value is failure
    else:
        with pytest.raises(RuntimeError, match="killed while running under the 8G memory ceiling") as error:
            run_with_memory_limit(["python", "input_script.py"], "8G")
        assert error.value.__cause__ is failure


@pytest.mark.parametrize("method", ["LISA", "MBIS"])
def test_standalone_script(tmp_path, monkeypatch, method):
    # Generate from YAML with a custom basis and output filename.
    wfn = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    settings = dict(method=method, basis="set2-11-ravqz" if method == "LISA" else None, density={"wave_function": {"wfn_file": str(wfn)}}, lmax=5,
                    output={"horton_atomic_moments": True, "moments_file": "hydrogen.mom", "kld_history_file": "iterations.dat",
                            "results_file": "hydrogen_results.yml"})
    solution_file = "results_supp/solution.yml" if method == "LISA" else "solution.yml"
    if method == "MBIS":
        settings["output"]["solution_file"] = solution_file
        settings["density"]["wave_function"]["compute_hash"] = False
    monkeypatch.chdir(tmp_path)
    Path("input.yml").write_text(yaml.safe_dump(settings))
    script = main("input.yml", execute=False)
    assert not Path("store_results.yml").exists()

    # Keep all imports before the editable settings and qualify QC-Grid operations.
    source = script.read_text()
    header = source.split("\n\n", 1)[0]
    assert f"# Runs on horton-part {version('horton-part')}" in header
    for distribution in ("numpy", "qc-grid", "qc-iodata", "PyYAML", "qc-gbasis"):
        assert f"{distribution}=={version(distribution)}" in header
    settings_line = source[:source.index("part_settings =")].count("\n") + 1
    assert all(node.lineno < settings_line for node in ast.walk(ast.parse(source))
               if isinstance(node, (ast.Import, ast.ImportFrom)))
    assert "import grid\n" in source and "from grid" not in source
    assert "grid.AtomGrid.from_preset" in source
    assert "argparse" not in source and "def main(" not in source
    assert source.index("part_settings =") < source.index("def load_grid_and_density(")
    assert "from qcp_density_operations" not in source
    if method == "MBIS":
        assert "class CheckedMBISWPart" in source
        assert "class BlockedGlobalLinearISAWPart" not in source
    assert "iodata.load_one(" in source

    # Check the generated inputs before running the job.
    assert {file.name for file in tmp_path.glob("*.yml")} == {"input.yml"}
    if method == "LISA":
        rows = [line.strip() for line in script.read_text().splitlines() if line.strip().startswith("1: [")]
        assert len(rows) == 2 and all(row.endswith("],") for row in rows)
        assert "1: 0.1111111111111111," in source

    # Stop MBIS after one update to exercise the unconverged result path.
    if method == "MBIS":
        script.write_text(script.read_text().replace("maxiter=1000,", "maxiter=1,"))

    # Move the standalone script and launch it from the results directory.
    job_directory = tmp_path / "job"
    job_directory.mkdir()
    inputs = script.with_name("tmp.files")
    inputs.rename(job_directory / inputs.name)
    script = script.rename(job_directory / script.name)

    # The job must run independently of the controller, config file and QCP basis loader.
    Path("input.yml").unlink()
    guard = tmp_path / "sitecustomize.py"
    guard.write_text(
        "import sys\n"
        "class BlockQCP:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.startswith(('qcp_run_horton', 'qcp_density_operations')):\n"
        "            raise ImportError(fullname)\n"
        "sys.meta_path.insert(0, BlockQCP())\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), env.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, str(script)], env=env, check=True)
    manifest_path = Path("hydrogen_results.yml")
    assert not Path("store_results.yml").exists()
    raw = yaml.safe_load(manifest_path.read_text())
    if method == "MBIS":
        # Reuse the retained density with the same moved script and verify the actual fit.
        checkpoint = Path(raw["files"]["density"])
        moments = Path(raw["files"]["multipoles"])
        expected = moments.read_bytes()
        restarted = tmp_path / "restart"
        restarted.mkdir()
        restart = subprocess.run([sys.executable, str(script)],
                                 env=env, cwd=restarted, check=True, capture_output=True, text=True)
        assert "Loading evaluated density" in restart.stdout
        assert "Evaluating electron density" not in restart.stdout
        assert checkpoint.is_file() and (restarted / moments).read_bytes() == expected

    source = horton_wpart_controller(**settings).model_dump(mode="json")
    options = json.dumps(source, sort_keys=True, separators=(",", ":")).encode()
    assert raw["hash_of_config_file"] == sha256(options).hexdigest()
    hash_line = next(line for line in manifest_path.read_text().splitlines() if line.startswith("hash_of_config_file:"))
    assert hash_line.endswith("# SHA-256 of the validated input configuration.")
    stored_settings = deepcopy(raw["settings"])
    hashes = stored_settings["reproducibility"]["checkpoint_hashes"]
    assert hashes["fchk_sha256"] == sha256(wfn.read_bytes()).hexdigest()
    expected_wavefunction = dict(source["density"]["wave_function"])
    if expected_wavefunction["compute_hash"]:
        expected_wavefunction["wfn_file_hash"] = hashes["fchk_sha256"]
    assert stored_settings["density"]["wave_function"] == expected_wavefunction
    assert stored_settings["density"]["density_file"] == raw["files"]["density"]
    if method == "LISA":
        custom_basis = stored_settings.pop("custom_basis_data")
        assert set(custom_basis) == {"exponents_orders", "exponents", "initials"}
        assert all(set(mapping) == {1} for mapping in custom_basis.values())
        assert custom_basis["initials"][1] == 1 / 9
        for field in ("exponents_orders", "exponents"):
            assert f"1: {custom_basis[field][1]}" in manifest_path.read_text()
        assert stored_settings["basis"] == source["basis"]
        assert stored_settings["solver"] == source["solver"]
    for key in ("method", "hardware_setup", "lmax", "grid"):
        assert stored_settings[key] == source[key]
    expected_solver = dict(source["solver_settings"])
    if method == "MBIS":
        expected_solver["maxiter"] = 1
    assert stored_settings["solver_settings"] == expected_solver
    assert raw["files"]["kld_history"] == "iterations.dat"
    assert all(Path(filename).is_file() for filename in raw["files"].values())
    assert not Path("results.json").exists()
    assert not Path("hydrogen.mom").exists()
    assert not Path(solution_file).exists()
    multipoles = Path(raw["files"]["multipoles"]).read_text()
    data = yaml.safe_load(multipoles)
    assert [len(site["cartesian"]) for site in data["sites"]] == [56, 56]
    cartesian = data["convention"]["cartesian_order"]
    spherical = data["convention"]["spherical_order"]
    assert cartesian[:10] == ["charge", "x", "y", "z", "xx", "xy", "xz", "yy", "yz", "zz"]
    assert spherical[:9] == ["Q_00c", "Q_10c", "Q_11c", "Q_11s", "Q_20c", "Q_21c", "Q_21s", "Q_22c", "Q_22s"]
    assert len(set(cartesian)) == len(cartesian) == len(data["sites"][0]["cartesian"])
    assert len(set(spherical)) == len(spherical) == len(data["sites"][0]["spherical"])
    assert (cartesian[-1], spherical[-1]) == ("zzzzz", "Q_55s")
    assert [line.split("# rank ")[1] for line in multipoles.splitlines() if "# rank " in line] == list("012345") * 2
    for site in data["sites"]:
        assert np.isclose(site["charge"], site["spherical"][0], atol=1e-4)

    # Convert the saved moments in the wrapper without rerunning partitioning.
    postprocess(horton_wpart_controller(**settings))
    processed = yaml.safe_load(manifest_path.read_text())
    if method == "LISA":
        for field in ("exponents_orders", "exponents"):
            assert f"1: {custom_basis[field][1]}" in manifest_path.read_text()
    assert processed["hash_of_config_file"] == raw["hash_of_config_file"]
    assert hash_line in manifest_path.read_text().splitlines()
    assert processed["qcp_run_horton_version"] == raw["qcp_run_horton_version"]
    assert processed["settings"] == raw["settings"]
    exports = dict(moments="hydrogen.mom", aim_moments="own_eval_mom.yml", solution=solution_file)
    if method == "LISA":
        exports["kld_derivatives"] = "results_supp/kld_derivatives.yml"
        exports["coefficient_history"] = raw["files"]["coefficient_history"] + ".xz"
    assert processed["files"] == {**raw["files"], **exports}
    assert "Rank 5" in Path("hydrogen.mom").read_text()

    # Compare the serialized QCP object to HORTON's normalized primitive densities.
    native = yaml.safe_load(Path(raw["files"]["weights"]).read_text())
    points = np.array([[0.2, 0.1, 0.0], [0.1, 0.1, 1.2]])
    densities = []
    for i, center in enumerate(native["coordinates"]):
        radii = np.linalg.norm(points - center, axis=1)
        shells = native[f"bs_info_{i}"]
        densities.append(sum(evaluate_function(n, pop, alpha, radii) for n, alpha, pop in shells))
    proatoms = np.column_stack(densities)
    solution = Path(solution_file).read_text()
    data = yaml.safe_load(solution)
    assert data["converged"] is (method == "LISA")
    for site in data["basis_expansions"]:
        assert "center" not in site
        expected = np.full(9, 1 / 9) if method == "LISA" else [1.0]
        np.testing.assert_allclose(site["initial_coefficients"], expected, atol=1e-4)
        for field in ("exponent_scales", "exponent_orders", "normalizations", "initial_coefficients", "final_coefficients"):
            assert len(site[field]) == len(site["final_coefficients"])
    stockholder = Stockholder_Partitioning.from_file(solution_file)
    assert isinstance(stockholder, Stockholder_Partitioning)
    np.testing.assert_array_equal(stockholder.centers, native["coordinates"])
    np.testing.assert_allclose(stockholder.promolecule(points), proatoms.sum(axis=1))
    np.testing.assert_allclose(stockholder.partition_weights(points), proatoms / proatoms.sum(axis=1, keepdims=True))
