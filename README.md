# run_horton

Runs the horton part package developed by Cheng within the Stamm group.
Find it at https://github.com/LISA-partitioning-method/horton-part

# Installation
Should work effortlessly with the included conda environment constructor and activate it.
```
   # at top-level of this repo
   conda env update -f install/run_horton_env.yml && conda activate run_horton
```
Install it as a pip package within the new (and activated) environment.
```
    # At top-level of this repo 
    python -m build && pip install . 
```
Test the installation
```
   pytest
```

The environment installs HORTON-Part 1.2.0 and its grid and basis dependencies from PyPI.

# How to Run
```
    # activate the environment and run at any place (just provide valide path to fchk)
    run_horton_wpart.py --exc --wfn <path-to-.fchk-file>
```

Generated input YAML uses the `ultrafine` angular preset, which selects the
Lebedev point count for each element and shell. The default grid is:

```yaml
grid:
  radial:
    scheme: exponential
    points: 200
    rmin: 0.0005
    rmax: 20.0
  angular:
    scheme: pruned
    preset: ultrafine
```

## Atomic multipoles

LISA and MBIS calculate through rank four by default. Use `--lmax 5` or
set `lmax: 5` in the input YAML to include atomic 32-poles. The CLI value
overrides the YAML setting. Each atom gains 11 real spherical components
in the `.mom` file and 21 Cartesian components in `<method>_moments.txt`.

## LISA pro-atom basis sets

Use `--method GISA` to fit Gaussian pro-atoms by quadratic programming. GISA uses
the `quadprog` solver by default. Select `--basis gbasis0` for the built-in Gaussian
basis or `--basis set2-11-avqz` for the bundled `set2-11-ravqz` basis.

Use `--basis gbasis0` for HORTON-Part’s built-in GISA Gaussian basis. Omitting
`--basis` also selects the HORTON-Part default.
The package includes the CamCASP-derived radial basis `set2-11-ravqz`.
Select it with `run_horton_wpart.py --method LISA --basis set2-11-ravqz --wfn <file.fchk> --exc`.
See the [basis notes](basis/BASIS.md) for element coverage, local overrides, and the CamCASP comparison test.
