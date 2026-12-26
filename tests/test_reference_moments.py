"""Compare the native HORTON site moments with the pre-refactor 53ac77f output."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from qcp_run_horton.execution.main import main
from qcp_run_horton.execution.postprocess import export_orient


def export_sites(filename, numbers, coordinates, spherical, method, lmax, decimals=8):
    sites = [dict(atomic_number=z, coordinates=xyz, spherical=values)
             for z, xyz, values in zip(numbers, coordinates, spherical, strict=True)]
    return export_orient(dict(method=method, lmax=lmax, sites=sites), filename, decimals)


@pytest.mark.parametrize("method", ["ISA", "LISA", "GISA", "MBIS", "BS-ISA", "GDMA"])
def test_df_type_header(method, tmp_path, monkeypatch):
    # Write a single monopole and check the two independent header lines.
    monkeypatch.chdir(tmp_path)
    export_sites("custom.mom", [1], [[0, 0, 0]], [[0.0]], method, 0)
    lines = Path("custom.mom").read_text().splitlines()
    assert lines[0] == "! Multipole moments for custom.mom"
    df_lines = [line for line in lines if line.startswith("! Based on DF-type:")]
    assert df_lines == ([f"! Based on DF-type: {method}"] if method in {"BS-ISA", "GDMA"} else [])


@pytest.mark.parametrize("decimals, coordinate_decimals", [(2, 10), (0, 10), (17, 17)])
def test_moment_column_spacing(tmp_path, decimals, coordinate_decimals):
    # Coordinates and moments share the same aligned sign and integer columns.
    path = tmp_path / "aligned.mom"
    values = [1.0123456789012345, -2.0, -12.0]
    export_sites(path, [1], [values], [[0.0, *values]], "LISA", 1, decimals)
    position, _, moments = [line for line in path.read_text().splitlines() if line and not line.startswith("!")]
    xyz = [f"{value:.{coordinate_decimals}f}" for value in values]
    components = [f"{value:.{decimals}f}" for value in values]
    assert position.split()[1:4] == xyz
    assert moments.split() == components
    assert [position.index(token) for token in xyz] == [moments.index(token) for token in components]


def test_decimal_positions_across_sites(tmp_path):
    # A rounded three-digit negative moment sets the width for both atoms and all ranks.
    path = tmp_path / "mixed.mom"
    export_sites(path, [1, 17], [[0, 0, 0], [0, 2, 30]], [[0, 1, 2, 3], [0, -999.999, 0, 0]], "ISA", 1, 2)
    rows = [line for line in path.read_text().splitlines() if line and not line.startswith("!")]
    assert "-1000.00" in rows[-1]
    positions = [[i for i, char in enumerate(line) if char == "."] for line in rows]
    assert positions == [[11, 28, 45], [11], [11, 28, 45]] * 2


def read_site_blocks(path):
    # Ignore explanatory comments and compare each site's ranks in file order.
    blocks = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("!"):
            continue
        fields = line.split()
        if "Rank" in fields:
            blocks.append((fields, []))
        else:
            blocks[-1][1].append([float(value) for value in fields])
    return blocks


@pytest.mark.parametrize("method", ["LISA", "MBIS"])
def test_reference_moments(method, tmp_path, monkeypatch):
    # Match the historical exponential 200-point radial and ultrafine angular grids.
    tests = Path(__file__).resolve().parent
    settings = dict(
        method=method, lmax=4, output={"horton_atomic_moments": True},
        density={"wave_function": {"wfn_file": str(tests / "example_files/pbe0_aug-cc-pVDZ_h2.fchk")}},
        grid=dict(
            radial=dict(scheme="exponential", points=200, rmin=0.0005, rmax=20.0),
            angular=dict(scheme="pruned", preset="ultrafine"),
        ),
    )
    # The historical LISA reference used the self-consistent solver.
    if method == "LISA":
        settings["solver"] = "sc"
    monkeypatch.chdir(tmp_path)
    Path("config.yml").write_text(yaml.safe_dump(settings))
    main("config.yml", execute=True)

    # Check both sites, their rank boundaries and every six-decimal moment.
    expected = read_site_blocks(tests / "fixtures/reference_moments" / f"{method}.mom")
    # This baseline was produced with HORTON's atomic grids.
    files = yaml.safe_load(Path("store_results.yml").read_text())["files"]
    native = yaml.safe_load(Path(files["multipoles"]).read_text())
    export_orient(native, "native.mom", 6)
    actual = read_site_blocks(Path("native.mom"))
    for (site, ranks), (ref_site, ref_ranks) in zip(actual, expected, strict=True):
        assert site[0] == ref_site[0] and site[4:] == ref_site[4:]
        np.testing.assert_allclose(np.asarray(site[1:4], float), np.asarray(ref_site[1:4], float), atol=5e-9, rtol=0)
        for values, reference in zip(ranks, ref_ranks, strict=True):
            np.testing.assert_allclose(values, reference, atol=5e-7, rtol=0)
