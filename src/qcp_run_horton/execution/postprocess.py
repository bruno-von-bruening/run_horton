"""Export the fitted stockholder solution and its common-grid AIM moments."""
import json
from math import comb
from pathlib import Path

import numpy as np
import yaml
from ruamel.yaml import YAML
from qcp_density_operations.density_eval.grid_cache import file_digest
from qcp_objects import DEFAULT_CONVENTION
from qcp_objects.file_readers.camcasp_reader import read_mom_file
from qcp_objects.objects.properties import DistributedMultipoleMoments

from .lisa_diagnostics import write_kld_derivatives
from qcp_run_horton.moments import eval_aim_moments
from .fortran_grid import FortranStockholderPartition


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
            if manifest["settings"]["method"].upper() == "LISA":
                files["kld_derivatives"] = "kld_derivatives.yml"
                write_kld_derivatives(files["kld_derivatives"], files["weights"], sample, manifest["settings"])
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


def postprocess(controller, manifest_file=None, *, generated_density=None):
    # Locate the fitted weights and the density used by the standalone calculation.
    manifest_path = Path(manifest_file or controller.output.results_file)
    manifest_yaml = YAML()
    manifest_yaml.width = 2**31 - 1
    # Find the previous default manifest when reprocessing an existing job.
    if manifest_file is None and manifest_path == Path("store_results.yml") and not manifest_path.exists():
        previous_path = Path("store_results.yaml")
        if previous_path.is_file():
            manifest_path = previous_path

    # Older standalone jobs only wrote a JSON index.
    legacy_path = Path("results.json")
    default_paths = (Path("store_results.yml"), Path("store_results.yaml"))
    if manifest_file is None and manifest_path in default_paths and not manifest_path.exists() and legacy_path.is_file():
        manifest = json.loads(legacy_path.read_text())
    else:
        manifest = manifest_yaml.load(manifest_path)

    # Export the common-grid AIM moments from the fitted weights.
    stockholder = FortranStockholderPartition.from_horton_output(files["weights"])
    if isinstance(stockholder, FortranStockholderPartition):
        stockholder.num_threads = controller.hardware_setup.num_threads or 1
    distribution = aim_distribution(stockholder, manifest)
    # Keep the full Cartesian tensors and their convention alongside the ORIENT projection.
    aim_file = Path("own_eval_mom.yml")
    document = distribution.model_dump(mode="json", exclude_none=True)
    aim_file.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    files["aim_moments"] = str(aim_file)

    filename = controller.output.moments_file
    decimals = controller.output.mom_file_decimals
    distribution.write_orient_moment_file(filename, decimal_places=decimals,
                                          coordinate_decimal_places=max(10, decimals), df_type=controller.method)
    files["moments"] = filename

    # Export the same fit used to construct the AIM densities.
    solution_file = controller.output.solution_file
    stockholder.write_solution(solution_file)
    files["solution"] = solution_file

    # Only a running wrapper supplies the path of its own generated checkpoint.
    discard = generated_density is not None and not controller.density.keep_density
    if discard:
        manifest["files"].pop("density", None)
        manifest["settings"]["density"]["density_file"] = None
    manifest_yaml.dump(manifest, manifest_path)
    if discard:
        Path(generated_density).unlink(missing_ok=True)
    return filename
