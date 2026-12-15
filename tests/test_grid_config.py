import re
from importlib.resources import files
from typing import get_args

import pytest
import yaml
from grid.angular import LEBEDEV_NPOINTS

from qcp_density_operations.grid_settings import MolecularGridSettings, PrunedAngular


GRID_CONFIG = files("qcp_density_operations").joinpath("grid_config")
FIXTURES = sorted((path for path in GRID_CONFIG.iterdir() if path.name.endswith(".yml")), key=lambda path: path.name)
RADIAL_SCHEMES = {"Becke": "becke", "Exp": "exponential", "TreuAhl": "treutler-ahlrichs", "MuraKnowles": "mura-knowles"}
GRID_NAME = re.compile(r"rad(\d+)(Becke|Exp|TreuAhl|MuraKnowles)_ang(?:(\d+)Leb|(\w+))")


def test_grid_fixture_coverage():
    # Require a named fixture for every supported angular size and pruning preset.
    names = [GRID_NAME.fullmatch(path.stem) for path in FIXTURES if path.stem != "defaults"]
    assert names and all(names)
    assert {name[2] for name in names} == set(RADIAL_SCHEMES)
    assert {int(name[3]) for name in names if name[3]} == set(LEBEDEV_NPOINTS)
    assert {name[4] for name in names if name[4]} == set(get_args(PrunedAngular.model_fields["preset"].annotation))
    assert (GRID_CONFIG / "defaults.yml").is_file()


@pytest.mark.parametrize("path", FIXTURES, ids=lambda path: path.stem)
def test_grid_fixture_readback(path):
    # Load the grid section as it appears in a HORTON input YAML.
    raw = yaml.safe_load(path.read_text())["grid"]
    settings = MolecularGridSettings.model_validate(raw)
    if path.stem == "defaults":
        assert settings.model_dump() == {
            "radial": {"scheme": "exponential", "points": 200, "rmin": 0.0005, "rmax": 20.0},
            "angular": {"scheme": "pruned", "preset": "ultrafine", "max_points": None},
            "rotate": 0,
            "becke_order": 3,
            "becke_radii": None,
        }
        return

    # Take the expected radial and angular selections independently from the filename.
    points, radial, size, preset = GRID_NAME.fullmatch(path.stem).groups()
    assert settings.radial.scheme == RADIAL_SCHEMES[radial]
    assert settings.radial.points == int(points)
    expected_angular = {"scheme": "fixed", "points": int(size)} if size else {"scheme": "pruned", "preset": preset}
    assert settings.angular.model_dump(exclude_none=True) == expected_angular

    # Verify every explicit setting, including radial bounds, scales and per-element radii.
    assert settings.model_dump(exclude_unset=True) == raw
    recovered = yaml.safe_load(yaml.safe_dump(settings.model_dump()))
    assert MolecularGridSettings.model_validate(recovered) == settings
