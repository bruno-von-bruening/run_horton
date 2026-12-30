"""Render the concrete QC-Grid construction used by a standalone job."""
from inspect import getsource
from textwrap import dedent, indent

from qcp_density_operations import grid_settings as shared


def grid_construction(model):
    # Render the selected radial formula from the shared implementation.
    radial = dedent(getsource(model.radial.build)).split("\n", 1)[1]
    # The standalone header already imports grid. Strip the shared builder's lazy imports.
    body = (line for line in dedent(radial).splitlines() if not line.startswith("from grid import "))
    radial = "\n".join(body).strip().replace("return ", "radial = ")
    for field in type(model.radial).model_fields:
        radial = radial.replace(f"self.{field}", f"radial_settings[{field!r}]")
    if model.radial.scheme == "becke":
        rule = "GaussLegendre" if model.radial.quadrature == "gauss-legendre" else "GaussChebyshev"
        radial = radial.split("\n", 1)[1].replace("rule(", f"{rule}(")
    for symbol in ("ExpRTransform", "UniformInteger", "OneDGrid", "BeckeRTransform", "GaussLegendre", "GaussChebyshev"):
        radial = radial.replace(f"{symbol}(", f"grid.{symbol}(")

    # Emit the selected angular rule directly at the point of construction.
    if model.angular.scheme == "fixed":
        angular = ("atom = grid.AtomGrid(radial, sizes=[grid_settings['angular']['points']], "
                   "center=center, rotate=grid_settings['rotate'])")
    else:
        angular = ("atom = grid.AtomGrid.from_preset(atnum, grid_settings['angular']['preset'], radial, "
                   "center=center, rotate=grid_settings['rotate'])")
        if model.angular.max_points is not None:
            angular += ("\nsizes = np.minimum(np.diff(atom.indices), grid_settings['angular']['max_points'])"
                        "\natom = grid.AtomGrid(radial, sizes=sizes, center=center, rotate=grid_settings['rotate'])")

    # The generated calculation uses ordinary QC-Grid calls without scheme dispatch.
    lines = ["radial_settings = grid_settings['radial']", "atoms = []"]
    if model.radial.scheme == "treutler-ahlrichs":
        lines.append(f"_TREUTLER_RADII = {shared._TREUTLER_RADII!r}")
    lines.extend(["for atnum, center in zip(mol.atnums, mol.atcoords):",
                  indent(radial + "\n" + angular + "\natoms.append(atom)", "    "),
                  "becke = grid.BeckeWeights(order=grid_settings['becke_order'], radii=grid_settings['becke_radii'])",
                  "molecular_grid = grid.MolGrid(mol.atnums, atoms, becke, store=True)"])
    return "\n".join(lines)
