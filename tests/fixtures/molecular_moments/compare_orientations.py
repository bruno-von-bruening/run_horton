"""Compare completed LISA jobs in the Cartesian frame of the first job."""
import argparse
import csv
import gzip
import json
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path

import numpy as np
import yaml
from grid import Grid
from horton_part.utils import DENSITY_CUTOFF
from qcp_density_operations.moments import eval_moments
from qcp_objects import DEFAULT_CONVENTION
from qcp_objects.objects.isa import Stockholder_Partitioning
from qcp_objects.objects.properties import DistributedMultipoleMoments, convert_multipoles


def molecular_frame(coords):
    # The first three labeled atoms are noncollinear in every fixture.
    first, second = coords[1:3] - coords[0]
    normal = np.cross(first, second)
    x = first / np.linalg.norm(first)
    z = normal / np.linalg.norm(normal)
    return np.column_stack((x, np.cross(z, x), z))


def rotate_components(values, rank, rotation):
    # Expand the packed symmetric tensor before transforming every Cartesian index.
    labels = DEFAULT_CONVENTION.labels(rank)
    if rank == 0:
        return np.asarray(values)
    packed = dict(zip(labels, values, strict=True))
    tensor = np.array([packed["".join(sorted(axes))] for axes in product("xyz", repeat=rank)])
    tensor = tensor.reshape((3,) * rank)
    for axis in range(rank):
        tensor = np.moveaxis(np.tensordot(rotation, tensor, axes=(1, axis)), 0, axis)
    return np.array([tensor[tuple("xyz".index(c) for c in label)] for label in labels])


def traceless_components(components, rank):
    """Return the symmetric traceless projection at the input's primitive scaling."""
    spherical = convert_multipoles.cartesian_to_spherical(rank, components, ordering=DEFAULT_CONVENTION)
    return convert_multipoles.spherical_to_cartesian(rank, spherical, ordering=DEFAULT_CONVENTION)


def read_case(folder, psi4_storage, *, traceless=False):
    # Use the saved, full-precision QCP moments and the matching Psi4 expansion center.
    manifest = yaml.safe_load((folder / "store_results.yml").read_text())
    files = manifest["files"]
    saved = DistributedMultipoleMoments(**yaml.safe_load((folder / files["aim_moments"]).read_text()))
    psi4 = yaml.safe_load(psi4_storage.read_text())
    reference = psi4["results"]
    center = np.asarray(reference["properties"]["expansion_center"])
    assert reference["properties"]["expansion_center_units"] == "bohr"
    assert saved.ordering == DEFAULT_CONVENTION
    counts = Counter(saved.atom_types)
    seen = Counter()
    site_names = []
    for element in saved.atom_types:
        seen[element] += 1
        site_names.append(element if counts[element] == 1 else f"{element}{seen[element]}")
    total = saved.get_total_moments(center=tuple(center), center_units="BOHR", max_rank=4, keep_traces=True)

    # Read the primitive HORTON Cartesian tensors by component name and preserve their traces.
    native = yaml.safe_load((folder / files["multipoles"]).read_text())
    native_sites = []
    assert [site["element"] for site in native["sites"]] == list(saved.atom_types)
    np.testing.assert_array_equal([site["coordinates"] for site in native["sites"]], saved.atom_coordinates)
    for site in native["sites"]:
        packed = dict(zip(native["convention"]["cartesian_order"], site["cartesian"], strict=True))
        ranks = {}
        for rank in total.ranks:
            labels = DEFAULT_CONVENTION.labels(rank) if rank else ("charge",)
            factor = comb(2 * rank, rank) / 2**rank
            ranks[saved.tag_to_rank[rank]] = factor * np.array([packed[label] for label in labels])
        native_sites.append(ranks)
    native_model = DistributedMultipoleMoments(atom_types=saved.atom_types, atom_coordinates=saved.atom_coordinates,
                                               length_units="BOHR", ordering=DEFAULT_CONVENTION, cartesian_moments=native_sites)
    native_total = native_model.get_total_moments(center=tuple(center), center_units="BOHR", max_rank=4, keep_traces=True)

    # Compute the direct molecular charge moments and final KLD on the archived quadrature.
    solution = Stockholder_Partitioning.from_file(folder / files["solution"])
    with np.load(folder / files["density"], allow_pickle=False) as archive:
        coords, nuclei = archive["atcoords"], archive["atcorenums"]
        np.testing.assert_allclose(center, np.average(coords, weights=nuclei, axis=0), atol=2e-8, rtol=0)
        np.testing.assert_array_equal(coords, saved.atom_coordinates)
        points, weights, rho = archive["points"], archive["weights"], archive["density"]
        atom_counts = np.diff(archive["atom_idxs"]).tolist()
        assert sum(atom_counts) == len(points)
        direct = eval_moments(points, weights, -rho, center)
        direct += eval_moments(coords, np.ones(len(nuclei)), nuclei, center)

        # Integrate independently with QC-Grid and map its Cartesian powers into QCP order.
        electronic, powers = Grid(points, weights).moments(4, center[None], -rho, return_orders=True)
        nuclear = Grid(coords, np.ones(len(nuclei))).moments(4, center[None], nuclei)
        labels = ["x" * nx + "y" * ny + "z" * nz or "0" for nx, ny, nz in powers]
        mapped = dict(zip(labels, (electronic + nuclear)[:, 0], strict=True))
        qc_grid = np.array([mapped[key] for rank in range(5) for key in DEFAULT_CONVENTION.labels(rank)])
        np.testing.assert_allclose(direct, qc_grid, atol=1e-12, rtol=0)

        # Evaluate the converged pro-density on the same molecular quadrature.
        pro = solution.promolecule(points)
        active = (rho >= DENSITY_CUTOFF) & (pro >= DENSITY_CUTOFF)
        kld = weights[active] @ (rho[active] * np.log(rho[active] / pro[active]))
        population_difference = weights @ (pro - rho)
    history = yaml.safe_load((folder / files["kld_history"]).read_text())

    # Compare primitive moments, including traces. The serialized QCP tensors use Stone scaling.
    moments = {}
    for rank, (start, stop) in zip(total.ranks, total.slices, strict=True):
        factor = comb(2 * rank, rank) / 2**rank
        labels = DEFAULT_CONVENTION.labels(rank)
        moments["Psi4", rank] = [reference["MolMoms_from_dens"][label] for label in labels] if rank else [0.]
        moments["density", rank] = direct[start:stop]
        moments["QC-Grid", rank] = qc_grid[start:stop]
        moments["HORTON atomic grids", rank] = np.asarray(native_total.tensor_elements[start:stop]) / factor
        moments["translated AIM", rank] = np.asarray(total.tensor_elements[start:stop]) / factor
        np.testing.assert_allclose(moments["translated AIM", rank], direct[start:stop], atol=1e-12, rtol=0)
        for atom, site, horton in zip(site_names, saved.cartesian_moments, native_sites, strict=True):
            moments[atom, rank] = np.asarray(site[saved.tag_to_rank[rank]]) / factor
            moments[f"HORTON {atom}", rank] = horton[saved.tag_to_rank[rank]] / factor
    # Translate the complete primitive tensors first, then project every reference and evaluation identically.
    if traceless:
        moments = {key: traceless_components(values, key[1]) for key, values in moments.items()}

    # Keep the settings and scalar diagnostics with the run they describe.
    settings = manifest["settings"]
    radial, angular = settings["grid"]["radial"], settings["grid"]["angular"]
    angular_rule = angular.get("preset") or angular["points"]
    run = dict(traceless=traceless, grid=f"{radial['scheme']} {radial['points']} × {angular_rule}", solver=settings["solver"],
               basis=settings["basis"], grid_settings=settings["grid"], grid_points=len(rho),
               site_grid_points=dict(zip(site_names, atom_counts, strict=True)),
               checkpoint_hashes=settings["reproducibility"]["checkpoint_hashes"],
               origin_bohr=center.tolist(), converged=yaml.safe_load((folder / files["solution"]).read_text())["converged"],
               iterations=len(history), final_kld=kld, last_history_kld=history[-1],
               pro_minus_reference_electrons=population_difference)
    # Count elapsed standalone time separately from the LISA optimization itself.
    run["script_wall_seconds"] = manifest["resource_usage"]["wall_seconds"]
    run["partition_seconds"] = manifest["timings"]["Optimizing LISA partition weights"]

    # Preserve the identity of the wavefunction independently of the fitted pro-atom basis.
    electronic = psi4["settings"]
    run["electronic_method"] = electronic["method"]
    run["orbital_basis"] = electronic.get("orbital_basis") or electronic["basis"]
    run["scf_type"] = electronic["scf_type"]
    if "fchk_sha256" in electronic:
        assert electronic["fchk_sha256"] == run["checkpoint_hashes"]["fchk_sha256"]
    for quantity, field in (("QC-Grid", "max_qcgrid_vs_custom"), ("translated AIM", "max_aim_vs_custom")):
        run[field] = max(np.max(np.abs(moments[quantity, r] - moments["density", r]))
                         for r in total.ranks)
    run["max_aim_vs_psi4"] = max(np.max(np.abs(moments["translated AIM", r] - moments["Psi4", r]))
                                 for r in total.ranks)
    return coords, center, moments, run


def compare(cases, *, traceless=False):
    # The first job for each grid and solver defines its reference orientation.
    baselines, rows, runs = {}, [], []
    for name, folder, psi4 in cases:
        coords, center, moments, run = read_case(Path(folder), Path(psi4), traceless=traceless)
        key = run["grid"], run["solver"], run["basis"]
        ref_name, ref_coords, ref_center, baseline = baselines.setdefault(key, (name, coords, center, moments))
        rotation = molecular_frame(ref_coords) @ molecular_frame(coords).T
        np.testing.assert_allclose((coords - center) @ rotation.T, ref_coords - ref_center, rtol=0, atol=3e-8)
        identity = dict(grid=key[0], solver=key[1], basis=key[2], orientation=name, reference_orientation=ref_name)
        runs.append({**run, **identity})
        print(f"{name}  {key}  final KLD {run['final_kld']:.12f}  QC-Grid vs custom {run['max_qcgrid_vs_custom']:.3e}")

        # Save both the as-calculated value and the value rotated into the reference frame.
        for (quantity, rank), components in moments.items():
            aligned = rotate_components(components, rank, rotation)
            for index, label in enumerate(DEFAULT_CONVENTION.labels(rank)):
                raw, ref, value = components[index], baseline[quantity, rank][index], aligned[index]
                row = dict(**identity, quantity=quantity, rank=rank, component=label, raw=raw,
                           reference=ref, aligned=value, difference=value - ref)

                # Compare the molecular totals in this job's own frame and at its own origin.
                if quantity in ("translated AIM", "HORTON atomic grids"):
                    row["aim_minus_density"] = raw - moments["density", rank][index]
                    row["aim_minus_psi4"] = raw - moments["Psi4", rank][index]
                rows.append(row)
    return rows, runs


def write_records(path, rows):
    # One record per line inside a standard JSON array keeps local diffs readable.
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        stream.write("[\n")
        stream.write(",\n".join("  " + json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows))
        stream.write("\n]\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=3, action="append", metavar=("NAME", "JOB_DIR", "PSI4_STORAGE"),
                        required=True, help="Give the unrotated job first for each grid and solver.")
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", type=Path, help="Component differences in CSV format.")
    output.add_argument("--json-dir", type=Path, help="Write moments.json and runs.json for all supplied jobs.")
    args = parser.parse_args()
    rows, runs = compare(args.case)
    if args.json_dir:
        args.json_dir.mkdir(parents=True, exist_ok=True)
        write_records(args.json_dir / "moments.json", rows)
        write_records(args.json_dir / "runs.json", runs)
    else:
        with args.output.open("w", newline="") as stream:
            fields = ("orientation", "quantity", "rank", "component", "reference", "aligned", "difference",
                      "aim_minus_density", "aim_minus_psi4")
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
