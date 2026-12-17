"""Manage the lifetime of a job-owned density checkpoint."""
import contextlib
import pathlib
import sys
import tempfile
import zipfile

import grid
import iodata
import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from qcp_density_operations.density_checkpoint import grid_arrays, prepare_density_checkpoint
from qcp_density_operations.density_eval.grid_cache import file_digest
from qcp_density_operations.grid_settings import MolecularGridSettings, grid_array_hash, grid_config_hash
from qcp_global_utils.shell_processes.resource_report import ProcessResourceUsage

from .resource_reports import DENSITY_REPORT, monitor_run_resources, write_resource_report


@contextlib.contextmanager
def checkpoint_lifetime(density, report):
    # Only the path created by this job is eligible for cleanup.
    state = {"path": None, "converged": False}
    completed = False
    try:
        yield state
        completed = state["converged"]
    finally:
        path = state["path"]
        keep = density.keep_density if completed else not density.clean_if_failed
        if path is not None:
            if keep:
                report(f"Kept density checkpoint {path}")
            else:
                path.unlink(missing_ok=True)
                report(f"Removed density checkpoint {path}")


def read_density_checkpoint(filename, source_hash=None, requested_grid=None, *, density_usage=None):
    # Verify the source and normalized settings before allocating the molecular grid.
    with np.load(filename, allow_pickle=False) as archive:
        if source_hash is not None and ("fchk_sha256" not in archive or archive["fchk_sha256"].item() != source_hash):
            raise ValueError(f"FCHK content SHA-256 missing or mismatched in density file {filename}")
        if "provenance_yaml" not in archive:
            raise ValueError(f"Missing density checkpoint provenance in {filename}")
        metadata = yaml.safe_load(archive["provenance_yaml"].item())
        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
            raise ValueError(f"Unsupported density checkpoint provenance in {filename}")
        settings = metadata.get("grid")
        hash_keys = ("grid_sha256", "grid_config_sha256", "fchk_sha256")
        if settings is None or any(key not in archive or metadata.get(key) != archive[key].item()
                                   for key in hash_keys):
            raise ValueError(f"Inconsistent density checkpoint provenance in {filename}")

        # Check the saved grid settings and any explicit request against the recorded digest.
        grid_settings = MolecularGridSettings.model_validate(settings)
        actual = metadata["grid_config_sha256"]
        if settings != grid_settings.model_dump() or grid_config_hash(grid_settings) != actual:
            raise ValueError(f"Inconsistent density checkpoint grid settings in {filename}")
        if requested_grid is not None and actual != grid_config_hash(MolecularGridSettings.model_validate(requested_grid)):
            raise ValueError(f"Grid configuration SHA-256 mismatched in density file {filename}")

        # Reconstruct the atomic shells and confirm the saved quadrature and sampling order.
        mol = iodata.IOData(atnums=archive["atnums"], atcoords=archive["atcoords"], atcorenums=archive["atcorenums"])
        if "nelec" in archive:
            mol.nelec = float(archive["nelec"].item())
        # Recover the shell sizes and original orientation of each atomic grid.
        atoms = []
        rotate = settings["rotate"]
        for index, center in enumerate(mol.atcoords):
            prefix = f"atom{index}/"
            radial = grid.OneDGrid(archive[prefix + "rgrid/points"], archive[prefix + "rgrid/weights"])
            sizes = np.diff(archive[prefix + "shell_idxs"])
            atoms.append(grid.AtomGrid(radial, sizes=sizes, center=center, rotate=rotate))
        molecular_grid = grid.MolGrid(mol.atnums, atoms, archive["aim_weights"], store=True)
        arrays = grid_arrays(mol, molecular_grid)
        for key, expected in arrays.items():
            if not np.array_equal(expected, archive[key]):
                raise ValueError(f"Density grid array {key} differs from the reconstructed grid in {filename}")
        if grid_array_hash(arrays) != archive["grid_sha256"].item():
            raise ValueError(f"Grid SHA-256 mismatch in density file {filename}")
        rho = archive["density"]
        if rho.shape != (molecular_grid.size,) or not np.isfinite(rho).all():
            raise ValueError(f"Expected one finite density value per grid point in {filename}")

        # Publish the archived cost once the reused checkpoint has been verified.
        if density_usage is not None:
            density_usage["reused"] = True
            if "density_resource_usage_json" in archive:
                report = ProcessResourceUsage.model_validate_json(archive["density_resource_usage_json"].item())
                density_usage.update(report.model_dump(mode="json"))
            write_resource_report(DENSITY_REPORT, density_usage)
    return mol, molecular_grid, rho, settings


def prepare_job_density(controller, wavefunction, directory, *, memory_scoped=False, density_usage=None):
    """Locate or prepare the job's verified density and molecular quadrature."""
    source_hash = file_digest(wavefunction)
    settings = controller.grid
    if controller.density.density_file:
        path = pathlib.Path(controller.density.density_file).resolve(strict=True)
        requested = settings if "grid" in controller.model_fields_set else None
        read_density_checkpoint(path, source_hash, requested, density_usage=density_usage)
        return path

    # Reuse a verified complete archive for this exact source and grid.
    path = directory / f"density-{source_hash}-{grid_config_hash(settings)}.npz"
    if path.exists():
        read_density_checkpoint(path, source_hash, settings, density_usage=density_usage)
        return path

    # Prepare privately so a reused or relocated checkpoint always carries its original cost.
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        staged = pathlib.Path(staging) / path.name
        report_path = DENSITY_REPORT if density_usage is not None else None
        with monitor_run_resources(report_path, interval=2.0, reused=False) as usage:
            _sample_job_density(controller, wavefunction, staged, memory_scoped)

        # Append one scalar NPY member without decompressing or rewriting the density arrays.
        report = ProcessResourceUsage.model_validate(usage)
        with zipfile.ZipFile(staged, "a") as archive:
            with archive.open("density_resource_usage_json.npy", "w") as member:
                np.save(member, report.model_dump_json(), allow_pickle=False)
        staged.replace(path)
    if density_usage is not None:
        density_usage.update(usage)
    return path


def _sample_job_density(controller, wavefunction, path, memory_scoped):
    # Bound the preparation process as well as the partition when a cap is configured.
    settings = controller.grid
    limit = controller.hardware_setup.memory_limit
    threads = controller.hardware_setup.num_threads
    block_size = controller.kernel_settings.density_block_size
    if limit and not memory_scoped:
        from .memory_limit import run_with_memory_limit
        with tempfile.TemporaryDirectory() as temporary:
            recipe = pathlib.Path(temporary) / "grid.yml"
            recipe.write_text(yaml.safe_dump(settings.model_dump()))
            argv = [sys.executable, "-m", "qcp_density_operations.density_checkpoint",
                    "--fchk", str(wavefunction), "--grid", str(recipe), "--output", str(path)]
            # A standalone preparation outside the wrapper has no job logs to append to.
            from .run_logging import logger
            if logger.handlers and not logger.propagate:
                argv[1:1] = ["-m", "qcp_run_horton.execution.run_logging"]
            if block_size is not None:
                argv += ["--block-size", str(block_size)]
            if threads is not None:
                argv += ["--max-threads", str(threads)]
                argv = ["env", f"OMP_NUM_THREADS={threads}", f"OPENBLAS_NUM_THREADS={threads}",
                        f"MKL_NUM_THREADS={threads}", *argv]
            run_with_memory_limit(argv, limit)
        return path

    def report_first_batch(count):
        print(f"Evaluated the first density batch ({count} grid points).", flush=True)

    # The provider selects the batch size and BLAS threads within the job's limits.
    with threadpool_limits(limits=threads):
        return prepare_density_checkpoint(
            wavefunction, settings, path, block_size=block_size,
            max_threads=threads, on_first_batch=report_first_batch,
        )
