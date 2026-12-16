"""Check primitive Cartesian molecular moments, including traces, through rank five."""
from math import comb
from pathlib import Path

import numpy as np
import yaml
from grid.utils import generate_orders_horton_order
from qcp_density_operations.moments import eval_moments
from qcp_objects.convention.multipolar_ordering import CartesianComponentOrder
from qcp_objects.file_readers.camcasp_reader import read_mom_file
from qcp_objects.objects.isa import Stockholder_Partitioning
from qcp_objects.objects.properties import DistributedMultipoleMoments, convert_multipoles

from qcp_run_horton import run_horton
from qcp_run_horton.moments import eval_aim_moments
GRID = {"radial": {"scheme": "treutler-ahlrichs", "points": 200},
        "angular": {"scheme": "pruned", "preset": "insane"}}


MAX_RANK = 5
RANKS = range(MAX_RANK + 1)
ORDER = CartesianComponentOrder.UPPER_TRIANGULAR
LABELS = [tuple("x" * x + "y" * y + "z" * z or "charge"
                for x, y, z in generate_orders_horton_order(rank, "cartesian")) for rank in RANKS]
STONE_FACTORS = [comb(2 * rank, rank) / 2**rank for rank in RANKS]


def translated_moments(solution, site_moments, origin):
    # qcp_objects translates Stone-normalized Cartesian tensors with their traces retained.
    tensors = [{read_mom_file.tag_to_rank[r]: components * STONE_FACTORS[r]
                for r, components in enumerate(site)} for site in site_moments]
    sites = DistributedMultipoleMoments(atom_types=solution.atom_types, atom_coordinates=solution.centers,
                                       length_units="BOHR", ordering=ORDER, cartesian_moments=tensors)
    total = sites.get_total_moments(center=tuple(origin), center_units="BOHR", keep_traces=True)
    return [np.asarray(total.tensor_elements[start:stop]) / STONE_FACTORS[r]
            for r, (start, stop) in zip(total.ranks, total.slices, strict=True)]


def test_water_molecular_moments(tmp_path, monkeypatch):
    # Give LISA the checkpoint that supplies the direct integration below.
    molecule = "water"
    folder = Path(__file__).resolve().parent / "fixtures" / "molecular_moments" / molecule
    storage = yaml.safe_load((folder / f"STORAGE_{molecule}.yml").read_text())
    wave = folder / storage["files"]["final_fchk"]
    config = dict(method="LISA", solver="sc", basis="gbasis0", lmax=MAX_RANK, grid=GRID,
                  hardware_setup={"num_threads": 1}, output={"mom_file_decimals": 16, "horton_atomic_moments": True},
                  density={"wave_function": str(wave), "keep_density": True})
    monkeypatch.chdir(tmp_path)
    Path("input.yml").write_text(yaml.safe_dump(config))
    run_horton("input.yml")
    files = yaml.safe_load(Path("store_results.yml").read_text())["files"]
    checkpoint = Path(files["density"])
    solution = Stockholder_Partitioning.from_file(files["solution"])
    assert yaml.safe_load(Path(files["solution"]).read_text())["converged"]

    # Compare the molecular quadrature, including point nuclei, with analytic Psi4 moments.
    reference = storage["results"]
    origin = reference["origin_bohr"]
    with np.load(checkpoint, allow_pickle=False) as data:
        nuclei = data["atcorenums"]
        centers = data["atcoords"]
        points = data["points"]
        weights = data["weights"]
        density = data["density"]
    ends = np.cumsum([len(labels) for labels in LABELS])[:-1]
    electrons = eval_moments(points, weights, -density, origin, max_rank=MAX_RANK, convention=ORDER)
    nuclear = eval_moments(centers, np.ones(len(nuclei)), nuclei, origin, max_rank=MAX_RANK, convention=ORDER)
    direct = np.split(electrons + nuclear, ends)
    for r in RANKS:
        expected = [reference["primitive_cartesian_moments"][label] for label in LABELS[r]]
        np.testing.assert_allclose(direct[r], expected, rtol=0, atol=(6e-6, 1e-6, 6e-6, 3e-6, 2e-5, 1e-4)[r],
                                   err_msg=f"{molecule}, rank {r}, density vs Psi4")

    # The exported HORTON moments use atom-specific quadratures in the default LISA run.
    native = yaml.safe_load(Path(files["multipoles"]).read_text())
    assert native["convention"]["cartesian_order"] == [label for labels in LABELS for label in labels]
    for rank in RANKS[1:]:
        assert ORDER.labels(rank) == LABELS[rank]
    assert [site["element"] for site in native["sites"]] == list(solution.atom_types)
    np.testing.assert_array_equal([site["coordinates"] for site in native["sites"]], centers)
    np.testing.assert_array_equal(solution.centers, centers)
    native_sites = [np.split(site["cartesian"], ends) for site in native["sites"]]
    native_totals = translated_moments(solution, native_sites, origin)

    # Apply the fitted LISA weights to the same molecular quadrature for every site.
    common_sites = eval_aim_moments(points, weights, density, solution, nuclei, max_rank=MAX_RANK, convention=ORDER)
    common_totals = translated_moments(solution, [np.split(site, ends) for site in common_sites], origin)

    # The ORIENT export must contain the common-grid moments of every site.
    assert files["aim_moments"] == "own_eval_mom.yml"
    saved = DistributedMultipoleMoments(**yaml.safe_load(Path(files["aim_moments"]).read_text()))
    cartesian = saved.get_total_moments(center=tuple(origin), center_units="BOHR", keep_traces=True)
    for rank, (start, stop) in zip(cartesian.ranks, cartesian.slices, strict=True):
        # The stored model declares its own packing, which may differ from HORTON's.
        packed = np.asarray(cartesian.tensor_elements[start:stop]) / STONE_FACTORS[rank]
        labels = saved.ordering.labels(rank) if rank else ("charge",)
        expected = dict(zip(LABELS[rank], direct[rank], strict=True))
        np.testing.assert_allclose(packed, [expected[key] for key in labels], atol=1e-12, rtol=0)
    orient = DistributedMultipoleMoments(files["moments"])
    for expected_site, exported_site in zip(common_sites, orient.spherical_moments, strict=True):
        for r, primitive in enumerate(np.split(expected_site, ends)):
            expected = convert_multipoles.cartesian_to_spherical(r, primitive * STONE_FACTORS[r], ordering=ORDER)
            np.testing.assert_allclose(exported_site[read_mom_file.tag_to_rank[r]], expected, rtol=0, atol=1e-12)

    # Separate the atomic quadrature error from the common-grid translation identity.
    for r in RANKS:
        np.testing.assert_allclose(native_totals[r], direct[r], rtol=0,
                                   atol=(2e-4, 8e-6, 2e-4, 1e-5, 3e-4, 1e-4)[r],
                                   err_msg=f"{molecule}, rank {r}, HORTON sites vs density")
        np.testing.assert_allclose(common_totals[r], direct[r], rtol=0, atol=1e-12,
                                   err_msg=f"{molecule}, rank {r}, common-grid sites vs density")
