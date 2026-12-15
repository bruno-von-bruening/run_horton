from pathlib import Path

import numpy as np
import pytest
import yaml

from qcp_run_horton.execution.main import main


@pytest.mark.parametrize("method", ["MBIS", "LISA"])
def test_rank_five_moments(tmp_path, monkeypatch, method):
    # Exercise rank five for both methods with H2 along z.
    wfn = Path(__file__).parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    settings = dict(method=method, density={"wave_function": {"wfn_file": str(wfn.resolve())}}, grid={"radial": {"scheme": "exponential", "points": 80}, "angular": {"scheme": "fixed", "points": 110}})
    settings["output"] = {"horton_atomic_moments": True}
    settings["lmax"] = 5
    monkeypatch.chdir(tmp_path)
    Path("input.yml").write_text(yaml.safe_dump(settings))
    main("input.yml")

    # Check both exports and the sign reversal of odd-rank axial moments.
    data = yaml.safe_load(Path(f"results_supp/{method}_Hortons_atomic_grid_evaluation.yml").read_text())
    cartesian = np.array([site["cartesian"] for site in data["sites"]])
    assert cartesian.shape == (2, 56)
    assert np.isfinite(cartesian).all()
    blocks = Path("moment.mom").read_text().strip().split("\n\n")[1:]
    assert len(blocks) == 2
    axial = []
    for block in blocks:
        header, *rows = block.splitlines()
        assert header.endswith("Rank 5")
        assert [len(row.split()) for row in rows] == [1, 3, 5, 7, 9, 11]
        axial.append(float(rows[-1].split()[0]))
    assert abs(axial[0]) > 1e-6
    assert axial[0] == pytest.approx(-axial[1], abs=2e-6)
