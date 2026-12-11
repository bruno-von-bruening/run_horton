from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from qcp_run_horton.execution.main import main
from qcp_run_horton.parse.controller import MolecularGrid, horton_wpart_controller


def test_generated_grid_defaults(tmp_path, monkeypatch):
    # Generate the same editable input file as the CLI.
    monkeypatch.chdir(tmp_path)
    main(execute=False)
    template = next(tmp_path.glob("*.yaml")).read_text()
    settings = yaml.safe_load(template)
    assert settings["grid"]["radial"] == {
        "scheme": "exponential", "points": 200, "rmin": 0.0005, "rmax": 20.0,
    }
    assert settings["grid"]["angular"] == {"scheme": "pruned", "preset": "ultrafine"}
    assert {"ang_grid", "rad_grid_dens"}.isdisjoint(settings)

    # Apply the commented radial option to the generated grid.
    alternatives = "\n".join(line[2:] for line in template.splitlines() if line.startswith("#   "))
    grid = MolecularGrid(**(settings["grid"] | yaml.safe_load(alternatives)))
    assert grid.radial.scheme == "becke" and grid.radial.scale == 1.5
    assert grid.angular.scheme == "pruned" and grid.angular.preset == "ultrafine"


def test_nested_grid_from_yaml(tmp_path, monkeypatch, capsys):
    # Run H2 with 100 Becke radial shells and 302 Lebedev points per shell.
    wfn = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    grid = {"radial": {"scheme": "becke", "points": 100}, "angular": {"scheme": "fixed", "points": 302}}
    monkeypatch.chdir(tmp_path)
    Path("input.yaml").write_text(yaml.safe_dump(dict(method="MBIS", wfn_file=str(wfn), grid=grid)))
    main("input.yaml")
    assert "Grid size of molecular grid: 60400" in capsys.readouterr().out


@pytest.mark.parametrize("key", ["ang_grid", "rad_grid_dens"])
def test_removed_grid_fields(key):
    # Reject obsolete top-level keys when reading the controller.
    with pytest.raises(ValidationError, match=key):
        horton_wpart_controller(method="MBIS", wfn_file="example.fchk", **{key: 100})


@pytest.mark.parametrize("angular", [{"scheme": "fixed", "points": 300}, {"scheme": "pruned", "preset": "insane"}])
def test_invalid_angular_grid(angular):
    # Reject unsupported angular quadratures before execution.
    with pytest.raises(ValidationError):
        MolecularGrid(angular=angular)
