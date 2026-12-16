"""Print the Markdown overview from the saved single-molecule, single-basis orientation tables."""
import argparse
import gzip
import json
import re
from pathlib import Path

from tensor_errors import compare_tensors, write_tensor_overview


def compare_site_grids(moments):
    """Pair site-centered custom evaluations in each geometry's own frame."""
    grids = ("becke 150 × 194", "treutler-ahlrichs 300 × insane")
    basis, = {row.get("basis", "gbasis0") for row in moments}
    paired = {}
    for row in moments:
        site = row["quantity"]
        if re.fullmatch(r"[A-Z][a-z]?\d*", site) and row["grid"] in grids:
            key = (row["solver"], row["orientation"], row["quantity"], row["rank"], row["component"])
            values = paired.setdefault(key, {})
            if row["grid"] in values:
                raise ValueError(f"Duplicate site component for {key} on {row['grid']}")
            values[row["grid"]] = row["raw"]

    # Keep the signed values so an individual change can be traced to its atom and orientation.
    comparisons = []
    for (solver, orientation, site, rank, component), values in paired.items():
        small, large = (values[grid] for grid in grids)
        comparisons.append(dict(basis=basis, solver=solver, orientation=orientation, site=site, rank=rank, component=component,
                                small=small, large=large, large_minus_small=large - small))
    return comparisons


def main(directory, site_json=None, tensor_json=None):
    # The JSON tables sit beside the report and use one record per observation.
    runs = json.loads((directory / "runs.json").read_text())
    compressed = (directory / "moments.json.gz").exists()
    suffix = ".json.gz" if compressed else ".json"
    opener = gzip.open if compressed else open
    with opener(directory / ("moments" + suffix), "rt", encoding="utf-8") as stream:
        moments = json.load(stream)
    grids = list(dict.fromkeys(r["grid"] for r in runs))
    solvers = list(dict.fromkeys(r["solver"] for r in runs))
    molecule, = {r["orientation"].rsplit("_", 1)[0] for r in runs}
    basis, = {r["basis"] for r in runs}
    print(f"# {molecule.title()} orientation comparison with {basis}\n")
    method = runs[0].get("electronic_method", "HF").upper()
    orbital = runs[0].get("orbital_basis", "STO-3G")
    df = "DF-" if runs[0].get("scf_type", "").lower() == "df" else ""
    representation = "traceless Cartesian" if runs[0].get("traceless") else "Cartesian with traces"
    print(f"{df}{method}/{orbital} {molecule}, LISA with `{basis}` and solvers {', '.join(solvers)}. "
          "The reference frame is the unrotated geometry. The three rotations are 37° about (1, 2, 3), "
          "61° about (2, −1, 1), and 113° about (−1, 3, 2). Each orientation has a separate "
          "run_psi4 reference. Each pair of fits reused the same density checkpoint. "
          f"All moment comparisons use {representation} tensors through rank four at primitive scaling.")
    print(f"\n{sum(r['converged'] for r in runs)} of {len(runs)} fits converged. "
          "The HORTON-Part default in this study is the part-gen grid from version 1.2.0 "
          "(150 Becke-transformed radial points and 194 fixed Lebedev points). "
          "Its points and weights matched the upstream builder exactly for all four geometries.")

    # Compare actual signed components for the same geometry and expansion center.
    if "site_grid_points" in runs[0]:
        for grid in grids:
            group = [r for r in runs if r["grid"] == grid]
            counts = group[0]["site_grid_points"]
            assert all(r["site_grid_points"] == counts for r in group)
            detail = ", ".join(f"{site} {count:,}" for site, count in counts.items())
            print(f"\n{grid} has {sum(counts.values()):,} molecular grid points ({detail}).")

    print(f"\n## Molecular moments of unrotated {molecule}\n")
    print("Each entry is a translated molecular total about the nuclear charge center, in e × bohr "
          "to the component rank. The table includes the net charge and every component with an "
          "analytic Psi4 magnitude above 1e-12 in this orientation.")
    evaluations = (("translated AIM", "Custom"), ("HORTON atomic grids", "HORTON"))
    for solver in solvers:
        values = {(m["grid"], m["quantity"], m["component"]): m["raw"] for m in moments
                  if m["orientation"] == f"{molecule}_0" and m["solver"] == solver}
        print(f"\n### {solver}\n")
        print("| Rank | Component | " + " | ".join(f"{grid}, {name}" for grid in grids for _, name in evaluations) + " |")
        print("|---:|---|" + "---:|" * (len(grids) * len(evaluations)))
        for (grid, quantity, component), reference in values.items():
            if grid == grids[0] and quantity == "Psi4" and (component == "0" or abs(reference) > 1e-12):
                cells = [values[g, q, component] for g in grids for q, _ in evaluations]
                rank = 0 if component == "0" else len(component)
                print(f"| {rank} | {component} | " + " | ".join(f"{v:.9f}" for v in cells) + " |")

    # Compare individual atoms on the two grids before forming any molecular sum.
    sites = compare_site_grids(moments)
    site_names = list(dict.fromkeys(row["site"] for row in sites))
    if site_json:
        site_open = gzip.open if site_json.suffix == ".gz" else open
        with site_open(site_json, "wt", encoding="utf-8") as stream:
            stream.write("[\n" + ",\n".join("  " + json.dumps(row, allow_nan=False) for row in sites) + "\n]\n")
    print("\n## Small versus large grid for individual AIM sites\n")
    print(f"Both columns of site values in the [paired component data](orientation_results/site_grid_differences{suffix}) "
          "use the custom molecular-grid evaluator. Small is Becke 150 × 194 and large is Treutler 300 × insane. "
          "Each site is compared about its own nucleus at the same orientation. Each grid has its own LISA fit, "
          "so a change includes both the fitted weights and the quadrature. Units are e × bohr to the component rank.\n")
    print("Largest absolute component change over the four orientations, by atom and rank:\n")
    print("| Solver | Site | Charge | Dipole | Quadrupole | Octupole | Hexadecapole |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for solver in solvers:
        for site in site_names:
            group = [row for row in sites if row["solver"] == solver and row["site"] == site]
            maxima = [max(abs(row["large_minus_small"]) for row in group if row["rank"] == rank) for rank in range(5)]
            print(f"| {solver} | {site} | " + " | ".join(f"{v:.3e}" for v in maxima) + " |")

    # Compare the integrations before rotating any tensors.
    print("\n## Agreement on the same molecular grid\n")
    print("Largest absolute component differences over the four orientations and all ranks. "
          "The custom evaluator integrates the archived density directly. The independent check uses "
          "QC-Grid’s Cartesian moment routine. The AIM check translates and sums the fitted atomic moments.\n")
    print("| Grid | Solver | QC-Grid vs custom | Translated AIM vs custom |")
    print("|---|---|---:|---:|")
    for grid in grids:
        for solver in solvers:
            group = [r for r in runs if (r['grid'], r['solver']) == (grid, solver)]
            print(f"| {grid} | {solver} | {max(r['max_qcgrid_vs_custom'] for r in group):.2e} "
                  f"| {max(r['max_aim_vs_custom'] for r in group):.2e} |")

    # Compare each translated AIM total with both molecular references in the same geometry.
    print("\n## Distributed moments against molecular references\n")
    print("The atomic moments are translated to Psi4’s expansion center and summed. Each entry "
          "is the largest absolute component error across the four geometries in their input frames, "
          "in e × bohr to the column rank. Both references include the nuclei.\n")
    for solver in solvers:
        for label, field in (("Analytic Psi4", "aim_minus_psi4"), ("Direct density integral", "aim_minus_density")):
            print(f"\n### {solver} — {label}\n")
            columns = [(grid, quantity) for grid in grids for quantity, _ in evaluations]
            print("| Rank | " + " | ".join(f"{grid}, {name}" for grid in grids for _, name in evaluations) + " |")
            print("|---|" + "---:|" * len(columns))
            for rank in range(5):
                errors = [max(abs(m[field]) for m in moments
                              if (m["solver"], m["rank"], m["grid"], m["quantity"]) == (solver, rank, grid, quantity))
                          for grid, quantity in columns]
                print(f"| {rank} | " + " | ".join(f"{error:.2e}" for error in errors) + " |")

    # Keep tensor errors paired within each orientation before summarizing across geometries.
    errors = compare_tensors(moments, "becke 150 × 194", "treutler-ahlrichs 300 × insane")
    if tensor_json:
        for row in errors:
            row.update(molecule=molecule, basis=basis, electronic_method=method, orbital_basis=orbital)
        write_tensor_overview(tensor_json.with_name("tensor_errors.md"), errors)
        tensor_open = gzip.open if tensor_json.suffix == ".gz" else open
        with tensor_open(tensor_json, "wt", encoding="utf-8") as stream:
            json.dump(errors, stream, allow_nan=False)
    print("\n## Frobenius error of the translated molecular tensors against Psi4\n")
    print("Each cell gives maximum absolute error / maximum relative error across orientations. "
          "For each geometry the absolute error is the full tensor norm of the difference, "
          "including all permutations of each Cartesian component. The relative error divides by "
          "the norm of the same geometry’s reference tensor. The absolute units are e × bohr to the rank. "
          "A dash indicates that all reference norms are zero. Tiny reference norms can give large ratios.\n")
    for solver in solvers:
        print(f"\n### {solver}\n")
        print("| Rank | " + " | ".join(f"{g}, {label}" for g in grids for _, label in evaluations) + " |")
        print("|---|" + "---:|" * 4)
        for rank in range(5):
            cells = []
            for grid in grids:
                for quantity, _ in evaluations:
                    group = [r for r in errors if (r["solver"], r["grid"], r["rank"], r["quantity"], r["reference"])
                             == (solver, grid, rank, quantity, "Psi4")]
                    relative = [r["relative_error"] for r in group if r["relative_error"] is not None]
                    percent = f"{100 * max(relative):.2e}%" if relative else "—"
                    cells.append(f"{max(r['absolute_error'] for r in group):.2e} / {percent}")
            print(f"| {rank} | " + " | ".join(cells) + " |")
    if tensor_json:
        print(f"\n[All evaluations and sites by rank](orientation_results/tensor_errors.md) and "
              f"[individual tensor errors and reference norms](orientation_results/{tensor_json.name}) "
              "include the direct density reference, small against large grid for each site, "
              "and aligned rotations against the unrotated reference. Relative errors in the data are fractions.")

    # Report the variation at each rank so the dimensions are explicit.
    print("\n## Differences after rotation back to the original frame\n")
    print("Each entry is the largest absolute difference from the unrotated case, "
          "in e × bohr to the component rank. Molecular moments use the center of nuclear charge. "
          "Atomic moments use their own nuclei, keeping all atom labels fixed.\n")
    print("| Grid | Quantity | Rank 0 | Rank 1 | Rank 2 | Rank 3 | Rank 4 |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for grid in grids:
        for label, quantities, solver in [("Psi4 molecular", {"Psi4"}, solvers[0]),
                                          ("Density quadrature", {"density"}, solvers[0]),
                                          *((f"AIM sites, {s}", set(site_names), s) for s in solvers)]:
            group = [m for m in moments if m["grid"] == grid and m["quantity"] in quantities and m["solver"] == solver]
            maxima = [max(abs(m["difference"]) for m in group if m["rank"] == r) for r in range(5)]
            print(f"| {grid} | {label} | " + " | ".join(f"{v:.2e}" for v in maxima) + " |")

    # Report both the final-fit KLD and the possible effect of unequal integrated populations.
    print("\n## Molecular KLD\n")
    print("Final-fit KLD is Σ w ρ ln(ρ/ρ_pro) on the molecular grid, using HORTON’s "
          "cutoff on both densities. The last iteration history value is also available in the run table. "
          "The population correction adds Σ w (ρ_pro − ρ).\n")
    names = list(dict.fromkeys(r["orientation"] for r in runs))
    print("| Grid | Solver | " + " | ".join(names) + " | Spread | Spread with population correction |")
    print("|---|---|" + "---:|" * (len(names) + 2))
    for grid in grids:
        for solver in solvers:
            group = {r["orientation"]: r for r in runs if r["grid"] == grid and r["solver"] == solver}
            kld = [group[name]["final_kld"] for name in names]
            corrected = [group[name]["final_kld"] + group[name]["pro_minus_reference_electrons"] for name in names]
            print(f"| {grid} | {solver} | " + " | ".join(f"{v:.10f}" for v in kld)
                  + f" | {max(kld) - min(kld):.2e} | {max(corrected) - min(corrected):.2e} |")

    print("\n## Data and reproduction\n")
    print(f"The [component table](orientation_results/moments{suffix}) contains each value in its input "
          "frame (`raw`), its aligned value, the unrotated reference and the signed difference. "
          "The `translated AIM` (custom) and `HORTON atomic grids` rows also give `aim_minus_density` and `aim_minus_psi4` for the same job. "
          "The [run table](orientation_results/runs.json) contains grid settings, the expansion origin in bohr, "
          "iteration counts, KLD and the independent integration checks.\n")
    print("From this directory, load the tables with\n\n```python\nimport pandas as pd\n\n"
          f'moments = pd.read_json("orientation_results/moments{suffix}", precise_float=True)\n'
          'runs = pd.read_json("orientation_results/runs.json", precise_float=True)\n```')
    print("\nTo collect new jobs, run `compare_orientations.py` with a "
          "`--case NAME HORTON_JOB_DIRECTORY PSI4_STORAGE_YAML` for each job and "
          "`--json-dir orientation_results`. Supply the unrotated case first for each grid and solver. "
          "Each HORTON job needs its retained density checkpoint. "
          "Regenerate the paired site data and this overview with "
          "the report script’s `--results-dir` and `--site-json` options.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-json", type=Path, help="Also save the paired small- and large-grid site components.")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "orientation_results")
    parser.add_argument("--tensor-json", type=Path, help="Save rank-resolved absolute and relative Frobenius errors.")
    args = parser.parse_args()
    main(args.results_dir, args.site_json, args.tensor_json)
