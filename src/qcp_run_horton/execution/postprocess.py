"""Export the fitted stockholder solution and its common-grid AIM moments."""
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from ruamel.yaml import YAML
from qcp_global_utils.environment.file_handling import compress_file
from qcp_global_utils.shell_processes.resource_report import ProcessResourceUsage
from qcp_density_operations.density_eval.grid_cache import file_digest
from qcp_objects import DEFAULT_CONVENTION
from qcp_objects.file_readers.camcasp_reader import read_mom_file
from qcp_objects.objects.properties import DistributedMultipoleMoments

from .lisa_diagnostics import write_kld_derivatives
from qcp_run_horton.moments import eval_aim_moments
from .fortran_grid import FortranStockholderPartition
from .resource_reports import DENSITY_REPORT, HORTON_REPORT


def export_orient(data, filename, decimals):
    # The provider owns both the spherical rank ordering and the ORIENT formatting.
    moments = DistributedMultipoleMoments.from_horton_output(data)
    return moments.write_orient_moment_file(filename, decimal_places=decimals,
                                            coordinate_decimal_places=max(10, decimals), df_type=data["method"])


def aim_distribution(stockholder, manifest):
    """Integrate the fitted weights or recover this job's saved common-grid integrals."""
    files = manifest["files"]
    rank = manifest["settings"]["lmax"]
    weights_hash = file_digest(files["weights"])
    checkpoint = files.get("density")
    if checkpoint and Path(checkpoint).is_file():
        with np.load(checkpoint, allow_pickle=False) as sample:
            if not np.array_equal(stockholder.centers, sample["atcoords"]):
                raise ValueError("Stockholder centers differ from density checkpoint coordinates")
            values = eval_aim_moments(sample["points"], sample["weights"], sample["density"],
                                      stockholder, sample["atcorenums"], max_rank=rank)
        manifest["aim_weights_sha256"] = weights_hash
    else:
        # Re-export from the serialized QCP model after checkpoint cleanup.
        saved = files.get("aim_moments")
        if not saved or weights_hash != manifest.get("aim_weights_sha256"):
            raise ValueError("Postprocessing needs the density checkpoint or saved AIM moments for these weights")
        return DistributedMultipoleMoments(**yaml.safe_load(Path(saved).read_text()))

    # Convert primitive moments to the Stone normalization expected by the QCP writer.
    tensors = [{} for _ in values]
    start = 0
    for degree in range(rank + 1):
        stop = start + len(DEFAULT_CONVENTION.labels(degree))
        scale = comb(2 * degree, degree) / 2**degree
        for tensor, row in zip(tensors, values, strict=True):
            tensor[read_mom_file.tag_to_rank[degree]] = scale * row[start:stop]
        start = stop
    return DistributedMultipoleMoments(atom_types=stockholder.atom_types, atom_coordinates=stockholder.centers,
                                       length_units="BOHR", ordering=DEFAULT_CONVENTION, cartesian_moments=tensors)


def _original_density_usage(checkpoint):
    # New HORTON archives retain the original measurement when copied or renamed.
    with np.load(checkpoint, allow_pickle=False) as archive:
        if "density_resource_usage_json" in archive:
            report = ProcessResourceUsage.model_validate_json(archive["density_resource_usage_json"].item())
            return report.model_dump(mode="json")

    return {}


def postprocess(controller, manifest_file=None, *, generated_density=None, density_usage=None, horton_usage=None):
    # Locate the fitted weights and the density used by the standalone calculation.
    started = perf_counter()
    manifest_path = Path(manifest_file or controller.output.results_file)
    manifest_yaml = YAML()
    manifest_yaml.indent(mapping=4, sequence=4, offset=2)
    manifest_yaml.width = 2**31 - 1
    manifest = manifest_yaml.load(manifest_path)

    files = manifest["files"]

    # Separate this run's elapsed time from the original cost of a reused density.
    if horton_usage is not None:
        stats = dict(density_usage or {})
        reused = stats.pop("reused", not density_usage)
        checkpoint = files.get("density")
        if not density_usage and checkpoint:
            stats = _original_density_usage(Path(checkpoint))
        manifest["timings"]["density_evaluation"] = 0.0 if reused else stats["wall_seconds"]
        manifest["timings"]["horton"] = horton_usage["wall_seconds"]
        manifest["resource_usage"]["density_evaluation"] = dict(reused=reused, **stats)
        manifest["resource_usage"]["horton"] = horton_usage

        # The runner publishes each phase report as soon as its measurement is available.
        files["density_resources"] = str(DENSITY_REPORT)
        files["main_run_resources"] = str(HORTON_REPORT)

    # Load the fit for solution export and optional AIM integration.
    stockholder = FortranStockholderPartition.from_horton_output(files["weights"])
    if isinstance(stockholder, FortranStockholderPartition):
        stockholder.num_threads = controller.hardware_setup.num_threads or 1

    # LISA reports the final fit objective even when the user defers moment integration.
    checkpoint = files.get("density")
    if manifest["settings"]["method"].upper() == "LISA" and checkpoint and Path(checkpoint).is_file():
        with np.load(checkpoint, allow_pickle=False) as sample:
            files["kld_derivatives"] = str(Path(files["weights"]).with_name("kld_derivatives.yml"))
            write_kld_derivatives(files["kld_derivatives"], files["weights"], sample, manifest["settings"])

    # A null rank leaves the fitted weights available for independent integration.
    filename = None
    if manifest["settings"]["lmax"] is not None:
        distribution = aim_distribution(stockholder, manifest)
        # Keep the full Cartesian tensors and their convention alongside the ORIENT projection.
        aim_file = Path("own_eval_mom.yml")
        document = distribution.model_dump(mode="json", exclude_none=True)
        aim_file.write_text(yaml.safe_dump(document, sort_keys=False, indent=4), encoding="utf-8")
        files["aim_moments"] = str(aim_file)

        filename = controller.output.moments_file
        decimals = controller.output.mom_file_decimals
        distribution.write_orient_moment_file(filename, decimal_places=decimals,
                                              coordinate_decimal_places=max(10, decimals), df_type=controller.method)
        files["moments"] = filename

    # Export the same fit used to construct the AIM densities.
    solution_file = controller.output.solution_file
    Path(solution_file).parent.mkdir(parents=True, exist_ok=True)
    stockholder.write_solution(solution_file, indent=4)
    files["solution"] = solution_file

    # Publish the xz copy before replacing the manifest or removing its plain YAML source.
    history = Path(files["coefficient_history"]) if files.get("coefficient_history") else None
    compress_history = history is not None and history.suffix != ".xz"
    if compress_history:
        files["coefficient_history"] = str(compress_file(str(history), compression_type="xz",
                                                         keep_source=True, overwrite=True))

    # Only a running wrapper supplies the path of its own generated checkpoint.
    discard = generated_density is not None and not controller.density.keep_density
    if discard:
        manifest["files"].pop("density", None)
        manifest["settings"]["density"]["density_file"] = None
    manifest.setdefault("timings", {})["postprocessing"] = perf_counter() - started
    manifest_yaml.dump(manifest, manifest_path)
    if compress_history:
        history.unlink()
    if discard:
        Path(generated_density).unlink(missing_ok=True)
    return filename
