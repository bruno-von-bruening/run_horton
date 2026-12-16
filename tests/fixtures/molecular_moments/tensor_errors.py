"""Frobenius errors for packed, symmetric primitive Cartesian moments."""
from itertools import combinations_with_replacement, groupby
from math import factorial, hypot, prod, sqrt


def frobenius_error(observed, reference, rank):
    """Compare full Cartesian tensors, including permutations of packed components."""
    labels = ["".join(axes) or "0" for axes in combinations_with_replacement("xyz", rank)]
    if observed.keys() != set(labels) or reference.keys() != set(labels):
        raise ValueError(f"Expected every unique Cartesian component of rank {rank}")

    # xy and yx, for example, contribute two equal squares in the full tensor.
    scale = [sqrt(factorial(rank) // prod(factorial(label.count(axis)) for axis in "xyz")) for label in labels]
    absolute = hypot(*(s * (observed[k] - reference[k]) for k, s in zip(labels, scale)))
    norm = hypot(*(s * reference[k] for k, s in zip(labels, scale)))
    return dict(absolute_error=absolute, reference_norm=norm, relative_error=absolute / norm if norm else None)


def compare_tensors(moments, small, large):
    """Compare one molecule and basis at a time, retaining the reference for each error."""
    def key(row):
        return row["grid"], row["solver"], row["orientation"], row["quantity"], row["rank"]

    # Store complete tensors before taking any differences or combining components.
    raw, aligned, baselines = {}, {}, {}
    for identity, group in groupby(sorted(moments, key=key), key=key):
        rows = list(group)
        raw[identity] = {r["component"]: r["raw"] for r in rows}
        aligned[identity] = {r["component"]: r["aligned"] for r in rows}
        baselines[identity] = rows[0]["reference_orientation"]

    # Each reference selects one tensor of the same rank and in the same frame.
    errors = []
    for identity, observed in raw.items():
        grid, solver, orientation, quantity, rank = identity
        fields = dict(grid=grid, solver=solver, orientation=orientation, quantity=quantity, rank=rank)
        if quantity in ("density", "QC-Grid", "translated AIM", "HORTON atomic grids"):
            for reference in ("Psi4", "density"):
                if quantity != reference:
                    target = raw[grid, solver, orientation, reference, rank]
                    errors.append(dict(**fields, comparison="molecular", reference=reference,
                                       **frobenius_error(observed, target, rank)))
        if quantity.startswith("HORTON ") and quantity != "HORTON atomic grids":
            site = quantity.removeprefix("HORTON ")
            target = raw[grid, solver, orientation, site, rank]
            errors.append(dict(**fields, comparison="atomic evaluation", reference=site,
                               **frobenius_error(observed, target, rank)))
        if grid == small and quantity != "Psi4":
            target = raw[large, solver, orientation, quantity, rank]
            errors.append(dict(**fields, comparison="grid", reference=large, **frobenius_error(observed, target, rank)))
        if orientation != baselines[identity]:
            target = raw[grid, solver, baselines[identity], quantity, rank]
            errors.append(dict(**fields, comparison="rotation", reference=baselines[identity],
                               **frobenius_error(aligned[identity], target, rank)))
    return errors


def write_tensor_overview(path, rows):
    """Tabulate each evaluation, reference and site across ranks zero through four."""
    def group(row):
        reference = "unrotated" if row["comparison"] == "rotation" else row["reference"]
        return row["comparison"], row["grid"], row["solver"], row["quantity"], reference

    # Keep absolute and relative errors paired at calculation time and maximize them independently for display.
    with path.open("w", encoding="utf-8") as stream:
        stream.write("# Frobenius errors by tensor rank\n\n")
        stream.write("Each cell gives the maximum absolute error / maximum relative error over orientations. "
                     "Absolute errors are in e × bohr to the rank. Relative errors are percentages of each "
                     "observation’s own reference norm. A dash means that all reference norms are zero. "
                     "The molecular reference is identified in each row. Atomic evaluations compare the "
                     "same labeled site about its own nucleus. The grid comparison uses the large grid as "
                     "reference and the rotation comparison uses tensors aligned to the unrotated frame.\n\n")
        stream.write("| Comparison | Grid | Solver | Evaluation | Reference | Charge | Dipole | Quadrupole | Octupole | Hexadecapole |\n")
        stream.write("|---|---|---|---|---|---:|---:|---:|---:|---:|\n")
        for identity, items in groupby(sorted(rows, key=group), key=group):
            items = list(items)
            cells = []
            for rank in range(5):
                subset = [r for r in items if r["rank"] == rank]
                relative = [r["relative_error"] for r in subset if r["relative_error"] is not None]
                percent = f"{100 * max(relative):.3g}%" if relative else "—"
                cells.append(f"{max(r['absolute_error'] for r in subset):.3e} / {percent}")
            stream.write("| " + " | ".join((*identity, *cells)) + " |\n")
