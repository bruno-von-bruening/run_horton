import runpy
import sys
from pathlib import Path

import numpy as np
import yaml
from qcp_objects.file_readers.camcasp_reader import read_mom_file

from qcp_objects.objects.isa import Stockholder_Partitioning
from qcp_objects.objects.isa import ISAStockholder
from qcp_run_horton.parse.controller import horton_wpart_controller


def test_isa_hydrogen_cli(tmp_path, monkeypatch):
    # Use the same hydrogen wavefunction as the LISA and GISA CLI examples.
    root = Path(__file__).resolve().parents[1]
    script = root / "bin/run_horton_wpart.py"
    wfn = root / "tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--example", "--method", "ISA", "--wfn", str(wfn), "--lmax", "5"])
    runpy.run_path(str(script), run_name="__main__")
    monkeypatch.setattr(sys, "argv", [str(script), "horton_wpart_controller.yml", "--exc"])
    runpy.run_path(str(script), run_name="__main__")
    controller = horton_wpart_controller("horton_wpart_controller.yml")
    assert controller.method == "ISA" and controller.solver is None

    # Integrate each pro-atom's tabulated density independently (4 pi r² dr).
    manifest = yaml.safe_load(Path(controller.output.results_file).read_text())
    files = manifest["files"]
    data = yaml.safe_load(Path(files["weights"]).read_text())
    assert data["method"] == "ISA" and data["converged"]
    assert data["numbers"] == [1, 1]
    for site in data["radial_grids"]:
        radii = np.array(site["radial_points"])
        assert radii.size == controller.grid.radial.points
        population = 4 * np.pi * np.dot(site["radial_weights"], radii**2 * site["density"])
        np.testing.assert_allclose(population, 1.0, atol=1e-4)

    # Check the stored solution at the bond midpoint and parse the rank-five ORIENT file.
    solution = Stockholder_Partitioning.from_file(files["solution"])
    assert isinstance(solution, ISAStockholder)
    np.testing.assert_array_equal(solution.centers, data["coordinates"])
    midpoint = np.mean(solution.centers, axis=0)
    assert solution.promolecule(midpoint) > 0
    np.testing.assert_allclose(solution.partition_weights(midpoint), [0.5, 0.5], atol=1e-6)
    moments = read_mom_file(files["moments"])
    assert moments.atom_types == ["H", "H"]
    for site in moments.site_dmp_di:
        np.testing.assert_allclose(site["mon"], 0, atol=1e-4)
        assert len(site[moments.tag_to_rank[5]]) == 11
