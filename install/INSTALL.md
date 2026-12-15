# Install run_horton

Run these commands from the repository root. The Conda recipe installs HORTON-Part,
the pinned QCP dependencies, and this checkout, including the calculation and
environment-export commands. The QCP pins require GitHub SSH access.

```sh
conda env create -f install/run_horton_env.yml
conda activate run_horton
run_horton_wpart.py --version
python -m pytest
```

To refresh an existing installation, run `conda env update -f install/run_horton_env.yml`,
then activate the environment and run the same checks.

## OpenMP LISA kernel

The package build compiles the optional grid evaluator when GNU Fortran and its
OpenMP runtime are available. Source builds use `gfortran -O3 -fopenmp` and honor
`FC` and `FFLAGS`. For a local build tuned to this machine, run
`FFLAGS=-march=native python -m pip install --no-deps .` in the activated
environment. Blocked global LISA jobs log the selected OpenMP worker and tile
counts when they load the native evaluator.


## Development builds

Activate the same environment and run `python -m pip install --no-deps -e .`
from the repository root to work on this checkout. The build compiles the
optional OpenMP library when GNU Fortran is available. Set `FC` to choose
the compiler and `FFLAGS` to supply additional flags.

## Refresh the QCP dependency pins

With the tested `run_horton` environment active, use this checkout’s exporter
to record the installed QCP revisions in the recipe.

```sh
python bin/qcp_export_envo.py --in-place -f install/run_horton_env.yml
git diff -- install/run_horton_env.yml
```

The exporter updates the global-utils and objects pins. The density provider lives
in the `density_operations` repository. Set its Git revision in the recipe when updating it.
