"""Compare the native HORTON site moments with the pre-refactor 53ac77f output."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from qcp_run_horton.execution.main import main
from qcp_run_horton.execution.postprocess import export_orient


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
        method=method, output={"horton_atomic_moments": True},
        density={"wave_function": {"wfn_file": str(tests / "example_files/pbe0_aug-cc-pVDZ_h2.fchk")}},
        grid=dict(
            radial=dict(scheme="exponential", points=200, rmin=0.0005, rmax=20.0),
            angular=dict(scheme="pruned", preset="ultrafine"),
        ),
    )
    monkeypatch.chdir(tmp_path)
    Path("config.yaml").write_text(yaml.safe_dump(settings))
    main("config.yaml", execute=True)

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
