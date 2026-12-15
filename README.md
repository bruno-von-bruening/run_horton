# run_horton

Runs the horton part package developed by Cheng within the Stamm group.
Find it at https://github.com/LISA-partitioning-method/horton-part

# Installation

From the repository root, create the environment and install the checkout.

```sh
conda env create -f install/run_horton_env.yml
conda activate run_horton
pytest
```

See the [installation guide](install/INSTALL.md) to update an existing environment or refresh dependency pins.

# Standalone partition jobs

Run `run_horton_wpart.py input.yml` to write `input_script.py` beside the
controller and its evaluated grid and density under `input_script.py.inputs/`.
Use `--script-name partition.py` to choose another filename. Run
`python input_script.py` to reproduce the default job. The generated script records the
installed package versions and accepts `density_drop = None` to reproduce
the sampling from the FCHK in memory.

Global LISA tags such as `global-cvxopt` and `global-sc` select HORTON-Part's
implementations. Tags such as `global-cvxopt_custom` and `global-sc_custom`
select the runner's implementations. Generated scripts for custom solvers
import their implementation from the installed `qcp_run_horton` package.
Use the package version listed in the generated script header.

Blocked custom fits log which backend they use. Set
`kernel_settings.require_native: true` to require the Fortran/OpenMP
evaluator. The job stops before fitting if it cannot load or use that
evaluator. With `false` (the default), the job can use the Python evaluator.

From Python, `from qcp_run_horton import run_horton` followed by
`run_horton("input.yml")` runs the same job as `run_horton_wpart.py input.yml --exc`.
Both write their results in the current working directory. Relative input paths
and the default script location are resolved against the controller's directory.
The Python call returns the generated script path.

Set `horton_atomic_moments: true` under `output` to also save HORTON's atomic-grid charges and moments in `results_supp/<method>_Hortons_atomic_grid_evaluation.yml`.
The wrapper integrates the AIM densities on the shared molecular grid using the fitted
weights, saves the full-precision Cartesian `DistributedMultipoleMoments` model in
`own_eval_mom.yml`, and uses it for re-export after density cleanup. Its tensors use
the QCP Stone normalization and retain their traces.

Running the wrapper with `--exc` automatically writes the ORIENT site moments
to `moment.mom` and the QCP stockholder solution to `results_supp/solution.yml`. Set
`output.moments_file` and `output.solution_file` to change their names.
After a standalone run, `run_horton_wpart.py input.yml --postprocess` exports
both files from the saved results without repeating the partition.

To reuse an existing checkpoint, set `density.wave_function` to the FCHK and
`density.density_file` to the NPZ. Paths are relative to the controller.
The wrapper verifies the source and grid before writing the job.

# How to Run
```
    # activate the environment and run at any place (just provide valide path to fchk)
    run_horton_wpart.py --example --wfn molecule.fchk
    run_horton_wpart.py horton_wpart_controller.yml --exc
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

Set `grid.radial.scheme` to `exponential`, `becke`, `treutler-ahlrichs` (M4),
or `mura-knowles`. M4 and Mura–Knowles default to 200 points and a scale
multiplier of 1.0. Both select the radial length by element. The M4 scales
cover H through Kr. For a fixed 974-point Lebedev rule on 200 M4 radial shells,
use this grid section in the input YAML.

```yaml
grid:
  radial: {scheme: treutler-ahlrichs, points: 200}
  angular: {scheme: fixed, points: 974}
```

When HORTON builds a grid from a molecule, `qcp_density_operations` checks each atom’s center, radial
nodes and weights, and angular point count on every shell against the grid
configuration. For pruned grids the expected counts come from the selected
element-specific qc-grid preset.

HORTON uses `qcp_density_operations` for molecular grid settings, quadrature
construction, and electron-density evaluation. Each caller can choose its own
defaults. A fully specified grid defines the same ordered points and weights
for both packages. A future option is a small shared wrapper around `qc-grid`
and `qc-gbasis` to hold the grid and basis settings.

Set `density_block_size: 1024` under `kernel_settings` in the controller YAML to sample
1,024 grid points per batch. If omitted or set to `null`, `qcp_density_operations`
selects the batch size using its timing data and the available threads.
`hardware_setup.num_threads` caps the threads available to density evaluation.

A wrapper run removes its generated density and grid NPZ after successful
postprocessing. Set `density.keep_density: true` to retain it for another job.
A checkpoint supplied via `density.density_file` is always kept. Generating a
script without executing it leaves its inputs available. After wrapper cleanup,
the standalone script can regenerate the samples from the FCHK in memory.

Each wrapper execution writes progress to `shell_output.out` and diagnostics to
`shell_output.err` in the working directory while also displaying them in the
terminal. The logs include timing for script preparation and postprocessing.
A fresh execution starts fresh logs. Shell redirection to these filenames also works.

## Threads and memory

Set `num_threads: 4` under `hardware_setup` in the controller YAML to limit
BLAS and OpenMP to four threads. Omitting this setting uses the native library
defaults. `results.yml` records the requested thread limit.

On Linux with a systemd user session, set `memory_limit: 8G` under
`hardware_setup` in the controller YAML and run `run_horton_wpart.py input.yaml --exc`. The cap applies to
Python, native libraries, and child processes. The kernel can terminate the job
if its memory cannot be kept within the cap.

If a memory-scoped process exits with SIGKILL, the runner reports the
configured ceiling and a possible memory-limit kill.

## Atomic multipoles

LISA and MBIS calculate through rank four by default. Use `--lmax 5` or
set `lmax: 5` in the input YAML to include atomic 32-poles. The CLI value
overrides the YAML setting. Each atom gains 11 real spherical components
in the `.mom` file and 21 Cartesian components in `<method>_moments.txt`.

For `global-cvxopt_custom` and `global-sc-cvxopt_custom`, follow `output.kld_history_file`
(default `results_supp/kld_history.yml`) during the fit. The comment on the latest line gives
the solver phase, iteration, weight row and molecular KLD at those weights.
The numeric column retains the KLD at the start of each completed update for
existing `numpy.loadtxt` readers. Trial steps and repeated Hessian requests
do not add rows.

The custom solver writes the initial coefficients and accepted iterates to
`results_supp/coefficient_history.yml` during the fit. Row zero in the KLD
log refers to the initial coefficients. Row one is the first iteration.
The wrapper compresses the completed history and records its path in
`store_results.yml`. Read the final coefficients with

```python
import lzma
import yaml

with lzma.open("results_supp/coefficient_history.yml.xz", "rt") as stream:
    coefficients = yaml.safe_load(stream)["final_coefficients"]
```

## LISA pro-atom basis sets

Use `--method GISA` to fit Gaussian pro-atoms by quadratic programming. GISA uses
the `quadprog` solver by default. Select `--basis gbasis0` for the built-in Gaussian
basis or `--basis set2-11-ravqz` for the bundled `set2-11-ravqz` basis.

Use `--basis gbasis0` for HORTON-Part’s built-in GISA Gaussian basis. Omitting
`--basis` also selects the HORTON-Part default.
The package includes the CamCASP-derived radial basis `set2-11-ravqz`.
Select it in the controller with `basis: set2-11-ravqz`.
See the [basis notes](basis/BASIS.md) for element coverage, local overrides, and the CamCASP comparison test.
