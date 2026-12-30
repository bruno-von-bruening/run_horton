from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from qcp_density_operations.grid_settings import BeckeRadial, MolecularGridSettings, grid_array_hash, grid_config_hash

from qcp_run_horton.execution.main import main
from qcp_run_horton.parse.controller import horton_wpart_controller


@pytest.mark.parametrize(("args", "expected"), [([], 5), (["--lmax", "4"], 4), (["--lmax", "null"], None)])
def test_example_rank(tmp_path, monkeypatch, args, expected):
    from qcp_run_horton.cli import main as cli

    # A null example must survive both generation and controller reload.
    monkeypatch.chdir(tmp_path)
    cli(["--example", "--method", "ISA", *args])
    assert horton_wpart_controller("horton_wpart_controller.yml").lmax == expected


def test_generated_grid_defaults(tmp_path, monkeypatch):
    # Generate the same editable input file as the CLI.
    monkeypatch.chdir(tmp_path)
    main(execute=False)
    template = (tmp_path / "horton_wpart_controller.yml").read_text()
    settings = yaml.safe_load(template)
    assert {"mom_file_decimals", "decimals"}.isdisjoint(settings["output"])
    assert settings["density"]["wave_function"]["compute_hash"] is True
    assert "# Report the FCHK content hash" in template
    # The generated example and jobs that omit grid use the shared model defaults.
    shared_defaults = MolecularGridSettings()
    controller = horton_wpart_controller(method="LISA", density={"wave_function": {"wfn_file": "molecule.fchk"}})
    assert controller.grid.model_dump() == shared_defaults.model_dump()
    assert settings["grid"] == shared_defaults.model_dump(exclude={"becke_radii"})
    assert "becke_radii" not in settings["grid"]
    assert {"ang_grid", "rad_grid_dens"}.isdisjoint(settings)

    # Selecting Becke in the controller resolves the shared radial defaults.
    controller = horton_wpart_controller(method="MBIS", density={"wave_function": {"wfn_file": "example.fchk"}}, grid={"radial": {"scheme": "becke"}})
    assert controller.grid.radial == BeckeRadial()


def test_controller_preserves_yaml_comments(tmp_path):
    # Annotate a generated controller file, then change a nested value through the model.
    source = tmp_path / "example.yml"
    horton_wpart_controller.write_example(source)
    template = source.read_text()
    assert "# Radial quadrature scheme" in template
    source.write_text(template.replace("moment.mom", "moment.mom  # My output name"))
    controller = horton_wpart_controller(str(source))
    controller.output.moments_file = "water.mom"

    # Both the default category comments and the user's note survive the write.
    destination = tmp_path / "updated.yml"
    controller.write(destination)
    updated = destination.read_text()
    assert updated.count("# Radial quadrature scheme") == 1
    assert "# My output name" in updated
    assert yaml.safe_load(updated)["output"]["moments_file"] == "water.mom"


@pytest.mark.parametrize(("key", "precision"), [("mom_file_decimals", 8), ("mom_file_decimals", 0)])
def test_explicit_moment_precision_survives_rewrite(tmp_path, key, precision):
    # Keep explicit precision and its comment when rewriting the controller.
    path = tmp_path / "input.yml"
    path.write_text(f"method: ISA\ndensity: {{wave_function: {{wfn_file: h2.fchk}}}}\noutput:\n  {key}: {precision}  # ORIENT precision\n")
    controller = horton_wpart_controller(str(path))
    assert controller.output.mom_file_decimals == precision
    controller.write(path)
    rewritten = path.read_text()
    assert "# ORIENT precision" in rewritten
    output = yaml.safe_load(rewritten)["output"]
    assert output["mom_file_decimals"] == precision and "decimals" not in output


def test_becke_radii_override_survives_rewrite(tmp_path):
    # A custom grid radius remains editable and an old empty setting drops out.
    path = tmp_path / "input.yml"
    path.write_text("method: ISA\ndensity: {wave_function: {wfn_file: h2.fchk}}\ngrid:\n  becke_radii: {1: 0.8}  # hydrogen\n")
    controller = horton_wpart_controller(str(path))
    controller.write(path)
    assert "# hydrogen" in path.read_text()
    assert horton_wpart_controller(str(path)).grid.becke_radii == {1: 0.8}

    controller.grid.becke_radii = None
    controller.write(path)
    assert "becke_radii" not in yaml.safe_load(path.read_text())["grid"]


def test_nested_grid_from_yaml(tmp_path, monkeypatch, capsys):
    # Run H2 with 100 Becke radial shells and 302 Lebedev points per shell.
    wfn = Path(__file__).resolve().parent / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    grid = {"radial": {"scheme": "becke", "points": 100}, "angular": {"scheme": "fixed", "points": 302}}
    monkeypatch.chdir(tmp_path)
    Path("input.yml").write_text(yaml.safe_dump(dict(method="MBIS", density={"wave_function": {"wfn_file": str(wfn)}}, grid=grid)))
    main("input.yml")
    assert "Grid size of molecular grid: 60400" in capsys.readouterr().out


@pytest.mark.parametrize("key", ["ang_grid", "rad_grid_dens"])
def test_removed_grid_fields(key):
    # Reject obsolete top-level keys when reading the controller.
    with pytest.raises(ValidationError, match=key):
        horton_wpart_controller(method="MBIS", density={"wave_function": {"wfn_file": "example.fchk"}}, **{key: 100})


@pytest.mark.parametrize("angular", [{"scheme": "fixed", "points": 300}, {"scheme": "pruned", "preset": "unknown"}])
def test_invalid_angular_grid(angular):
    # Reject unsupported angular quadratures before execution.
    with pytest.raises(ValidationError):
        MolecularGridSettings(angular=angular)


def test_horton_uses_shared_grid_and_digest():
    # Use nondefault quadrature, pruning and rotation so ignored settings change the result.
    mol = SimpleNamespace(atnums=np.array([1, 8]), atcoords=np.array([[0., 0., 0.], [0., 0., 1.6]]))
    shared = MolecularGridSettings(
        radial=dict(scheme="becke", quadrature="gauss-legendre", points=35, rmin=0., scale=1.),
        angular=dict(scheme="pruned", preset="fine", max_points=110),
        rotate=37, becke_order=3, becke_radii={1: 0.8},
    )
    controller = horton_wpart_controller(method="MBIS", density={"wave_function": {"wfn_file": "input.fchk"}}, grid=shared.model_dump())
    assert horton_wpart_controller(method="MBIS", density={"wave_function": {"wfn_file": "input.fchk"}}, grid=shared).grid is shared
    actual = controller.grid.build(mol)

    # Compare every ordered point and weight, including the element-specific Becke weights.
    expected = shared.build(mol.atnums, mol.atcoords)
    np.testing.assert_array_equal(actual.points, expected.points)
    np.testing.assert_array_equal(actual.weights, expected.weights)
    assert grid_config_hash(controller.grid) == grid_config_hash(shared)
    assert grid_array_hash({"points": actual.points, "weights": actual.weights}) == grid_array_hash(
        {"points": expected.points, "weights": expected.weights}
    )


def test_fixed_grid_matches_each_shell():
    # Use a translated atom so the radii must be measured relative to its center.
    mol = SimpleNamespace(atnums=np.array([1]), atcoords=np.array([[0.0, 1.0, -2.0]]))
    settings = MolecularGridSettings(radial={"scheme": "becke", "points": 200},
                             angular={"scheme": "fixed", "points": 974})
    grid = settings.build(mol)

    # Independently calculate the Becke radii from the Gauss–Chebyshev nodes.
    nodes = -np.cos(np.pi * (np.arange(200) + 0.5) / 200)
    radii = settings.radial.rmin + settings.radial.scale * (1 + nodes) / (1 - nodes)
    actual = np.linalg.norm(grid.points - mol.atcoords[0], axis=1)
    assert grid.size == 194800
    np.testing.assert_allclose(actual.reshape(200, 974), np.broadcast_to(radii[:, None], (200, 974)))

    # A changed shell boundary preserves the total size but breaks the per-shell rule.
    grid.atgrids[0].indices[1] -= 1
    with pytest.raises(ValueError, match="shell 1: expected 974 angular points, got 973"):
        settings.check_grid(grid, mol)


def test_pruned_grid_uses_configured_preset_and_radial_rule():
    # Exercise element-specific pruning with radii spanning several sectors.
    mol = SimpleNamespace(atnums=np.array([1, 8]), atcoords=np.array([[0., 0., 0.], [2., 0., 0.]]))
    radial = dict(scheme="exponential", points=12, rmin=0.01, rmax=5.)
    settings = MolecularGridSettings(radial=radial, angular={"scheme": "pruned", "preset": "ultrafine"})
    grid = settings.build(mol)
    np.testing.assert_allclose(grid.atgrids[0].rgrid.points, np.geomspace(0.01, 5., 12))

    # Each mismatch should identify the atom and the failing part of the configuration.
    other = MolecularGridSettings(radial=radial, angular={"scheme": "pruned", "preset": "coarse"})
    with pytest.raises(ValueError, match=r"atom 1 .*shell .*angular points"):
        other.check_grid(grid, mol)
    other = MolecularGridSettings(radial=radial | {"rmax": 6.}, angular=settings.angular)
    with pytest.raises(ValueError, match="radial points"):
        other.check_grid(grid, mol)


def test_repetition_based_pruning():
    # The hydrogen g1 preset specifies 11, 6 and 18 shells in successive sectors.
    mol = SimpleNamespace(atnums=np.array([1]), atcoords=np.zeros((1, 3)))
    settings = MolecularGridSettings(radial={"scheme": "becke", "points": 35},
                             angular={"scheme": "pruned", "preset": "g1"})
    atom = settings.build(mol).atgrids[0]
    actual = np.diff(atom.indices)
    assert np.all(actual[:11] == actual[0])
    np.testing.assert_array_equal(actual[11:], np.repeat([50, 110], [6, 18]))


@pytest.mark.parametrize("scheme, ratio", [("treutler-ahlrichs", 1.8 / 0.8), ("mura-knowles", 7.0 / 5.2)])
@pytest.mark.parametrize("angular", [{"scheme": "fixed", "points": 26}, {"scheme": "pruned", "preset": "coarse"}])
def test_element_specific_radial_grid(scheme, ratio, angular):
    # H and Li use different atomic scales for both radial transforms.
    mol = SimpleNamespace(atnums=np.array([1, 3]), atcoords=np.array([[0., 0., 0.], [3., 0., 0.]]))
    settings = MolecularGridSettings(radial={"scheme": scheme, "points": 100, "scale": 1.25}, angular=angular)
    hydrogen, lithium = settings.build(mol).atgrids
    np.testing.assert_allclose(lithium.rgrid.points, ratio * hydrogen.rgrid.points)
    np.testing.assert_allclose(lithium.rgrid.weights, ratio * hydrogen.rgrid.weights)

    # Check increasing radii and dr weights against the analytic integral of r² exp(-r).
    for atom in (hydrogen, lithium):
        radii = atom.rgrid.points
        assert len(radii) == 100 and np.all(np.diff(radii) > 0)
        assert np.all(atom.rgrid.weights > 0)
        assert np.dot(atom.rgrid.weights, radii**2 * np.exp(-radii)) == pytest.approx(2., rel=1e-4)


def test_treutler_ahlrichs_element_range():
    # Kr is the last element tabulated for the M4 radial scale.
    settings = MolecularGridSettings(radial={"scheme": "treutler-ahlrichs"})
    assert settings.radial.build(36).size == 200
    with pytest.raises(ValueError, match="H through Kr"):
        settings.radial.build(37)
