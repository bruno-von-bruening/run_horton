"""Render the concrete QC-Grid construction used by a standalone job."""
from inspect import getsource
from textwrap import dedent, indent



def grid_construction(model):
    # Render the selected radial formula from the shared implementation.
    radial = dedent(getsource(model.radial.build)).split("\n", 1)[1]
    radial = dedent(radial).strip().replace("return ", "radial = ")
    for field in type(model.radial).model_fields:
        radial = radial.replace(f"self.{field}", f"radial_settings[{field!r}]")
    for symbol in ("ExpRTransform", "UniformInteger", "OneDGrid", "BeckeRTransform", "GaussLegendre", "GaussChebyshev"):
        radial = radial.replace(f"{symbol}(", f"grid.{symbol}(")

    # Emit the selected angular rule directly at the point of construction.
    if model.angular.scheme == "fixed":
        angular = ("atom = grid.AtomGrid(radial, sizes=[grid_settings['angular']['points']], "
                   "center=center, rotate=0)")
    else:
        angular = ("atom = grid.AtomGrid.from_preset(atnum, grid_settings['angular']['preset'], radial, "
                   "center=center, rotate=0)")
    # The generated calculation uses ordinary QC-Grid calls without scheme dispatch.
    lines = ["radial_settings = grid_settings['radial']", "atoms = []"]
    lines.extend(["for atnum, center in zip(mol.atnums, mol.atcoords):",
                  indent(radial + "\n" + angular + "\natoms.append(atom)", "    "),
                  "becke = grid.BeckeWeights(order=3, radii=grid_settings['becke_radii'])",
                  "molecular_grid = grid.MolGrid(mol.atnums, atoms, becke, store=True)"])
    return "\n".join(lines)
