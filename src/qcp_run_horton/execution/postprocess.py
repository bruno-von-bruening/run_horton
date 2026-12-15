"""Convert HORTON-Part site moments to ORIENT using the installed QCP objects."""
from pathlib import Path

import yaml
from ruamel.yaml import YAML
from qcp_objects.objects.isa import Stockholder_Partitioning
from qcp_objects.objects.properties import DistributedMultipoleMoments


def export_orient(data, filename, decimals):
    # The provider owns both the spherical rank ordering and the ORIENT formatting.
    moments = DistributedMultipoleMoments.from_horton_output(data)
    return moments.write_orient_moment_file(filename, decimal_places=decimals,
                                            coordinate_decimal_places=max(10, decimals), df_type=data["method"])


def postprocess(controller, manifest_file=None, *, generated_density=None):
    # Read the site's native spherical components without converting Cartesian values.
    manifest_path = Path(manifest_file or controller.output.results_file)
    manifest_yaml = YAML()
    manifest_yaml.width = 2**31 - 1
    manifest = manifest_yaml.load(manifest_path)
    data = yaml.safe_load(Path(manifest["files"]["multipoles"]).read_text())

    # Record both exported filenames in the job manifest.
    filename = controller.output.moments_file
    export_orient(data, filename, controller.output.mom_file_decimals)
    manifest["files"]["moments"] = filename

    # Construct the fitted QCP stockholder model from the original HORTON weights.
    weights_file = manifest["files"]["weights"]
    stockholder = Stockholder_Partitioning.from_horton_output(weights_file)
    solution_file = controller.output.solution_file
    stockholder.write_solution(solution_file)
    manifest["files"]["solution"] = solution_file

    # Only a running wrapper supplies the path of its own generated checkpoint.
    discard = generated_density is not None and not controller.density.keep_density
    if discard:
        manifest["files"].pop("density", None)
        manifest["settings"]["density"]["density_file"] = None
    manifest_yaml.dump(manifest, manifest_path)
    if discard:
        Path(generated_density).unlink(missing_ok=True)
    return filename
