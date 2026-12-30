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

Run `qcp_run_horton input.yml` (or `python -m qcp_run_horton input.yml`) to
write `input_script.py` beside the
controller and its evaluated grid and density under `tmp.files/`.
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
`run_horton("input.yml")` runs the same job as `qcp_run_horton input.yml --exc`.
Both write their results in the current working directory. Relative input paths
and the default script location are resolved against the controller's directory.
The Python call returns the generated script path.

Set `horton_atomic_moments: true` under `output` to also save HORTON's atomic-grid charges and moments in `results_supp/<method>_Hortons_atomic_grid_evaluation.yml`.
The wrapper integrates the AIM densities on the shared molecular grid using the fitted
weights, saves the full-precision Cartesian `DistributedMultipoleMoments` model in
`own_eval_mom.yml`, and uses it for re-export after density cleanup. Its tensors use
the QCP Stone normalization and retain their traces.

For a compressed FCHK the wrapper unpacks a plain copy in `tmp.files/`.
A successful execution removes that copy. The generated script header gives
the command to restore it from the original archive for standalone replay.
Generating a script without executing it leaves the prepared inputs in place.

Running the wrapper with `--exc` automatically writes the ORIENT site moments
to `moment.mom` and the QCP stockholder solution to `results_supp/solution.yml`. Set
`output.moments_file` and `output.solution_file` to change their names.
After a standalone run, `qcp_run_horton input.yml --postprocess` exports
both files from the saved results without repeating the partition.

To reuse an existing checkpoint, set `density.wave_function` to the FCHK and
`density.density_file` to the NPZ. Paths are relative to the controller.
The wrapper verifies the source and grid before writing the job.

# How to Run

Generate an editable controller, then run it from its YAML file.

```sh
qcp_run_horton --example --wfn molecule.fchk
qcp_run_horton horton_wpart_controller.yml --exc
```

Use `--method`, `--basis`, `--wfn`, and `--lmax` with
`--example`. For an existing controller, edit those settings in YAML.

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

HORTON uses `qcp_density_operations` to validate and build the molecular grid,
hash the grid settings and quadrature arrays, and evaluate the density. Each
package can choose its own default grid. A fully specified grid gives the same
ordered points and weights in both packages. HORTON's Becke radial rule uses
`quadrature: gauss-chebyshev` and its angular grids use `rotate: 0` by default.
A future option is a small wrapper around `qc-grid` and `qc-gbasis` that owns
the shared grid and basis settings for both projects.

During execution the runner reports grid construction, density evaluation,
partition iterations, moments and output writing. Each timed stage begins with
`START SECTION: …` and ends with `DONE SECTION: took x.y [s]!` on completion.
The runner sends progress to standard output and `shell_output.out`. Warnings and errors go to standard error and
`shell_output.err`. Each direct run starts fresh logs in the working directory.
If the shell redirects a stream to its log, the shell controls whether to overwrite or append.

For each wavefunction, HORTON prepares one `qcp_density_operations` density
evaluator and reuses its AO basis for every block of grid points. HORTON
uses the first available spin-summed density matrix in the order
`post_scf_ao`, `post_scf`, then `scf`.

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

The `hardware_setup` section configures BLAS and OpenMP threads and the
process-tree memory cap. For example:

```yaml
hardware_setup:
  num_threads: 4
  memory_limit: 8G
```

With `num_threads: null`, the native libraries use their environment settings.
A finite `memory_limit` requires a Linux systemd user session and applies to
Python, native libraries, and child processes during calculation. Use `null` for
uncapped execution. The generated standalone script honors the same cap.
The results manifest records both values under `settings.hardware_setup`.

If a memory-scoped process exits with SIGKILL, the runner reports the
configured ceiling and a possible memory-limit kill.

## Atomic multipoles

ISA, LISA, GISA, and MBIS calculate through rank five by default, including atomic 32-poles.
Rank five contributes 11 real spherical components per atom in the `.mom` file and, when requested,
21 Cartesian components in `results_supp/<method>_Hortons_atomic_grid_evaluation.yml`.
To stop at rank four, use `--example --lmax 4` or set `lmax: 4` in the input YAML.

To fit stockholder weights and defer multipole integration, set `lmax: null`
at the top level of the controller YAML or use `--example --lmax null`.
This skips both the common-grid
integration and the optional HORTON atomic-grid moments, even if
`output.horton_atomic_moments` is true. The fit still writes the weight file,
the solution (by default `results_supp/solution.yml`), and the KLD history.
LISA also keeps its final KLD derivatives. Use the saved solution as the
stockholder input for a separate DMP evaluation.

The `.mom` file prints site coordinates to 10 decimal places and moments to 8
by default. Set `mom_file_decimals` under `output` to override the moment
precision. Site coordinates use at least 10 places and match any higher
moment precision. Generated examples omit this optional key.
The widest rounded value sets the column width, so decimal points align across
sites and ranks. The multipole YAML retains the original floating-point values.

## Plain ISA on hydrogen

From the repository root, run plain ISA on the same H₂ wavefunction used in the
LISA, GISA, and MBIS tests.

```sh
qcp_run_horton --example --method ISA --wfn tests/example_files/pbe0_aug-cc-pVDZ_h2.fchk --lmax 5
qcp_run_horton horton_wpart_controller.yml --exc
```

In a controller YAML, use `method: ISA` and leave `basis` and `solver` unset.
ISA updates the spherical pro-atom density on each atom's radial grid.
`results_supp/ISA_weights.yml` stores the radii in bohr, radial quadrature weights, and
density samples in electrons per cubic bohr. The solution file records
`representation: radial_grid` and can be loaded with `Stockholder_Partitioning.from_file()`.

## LISA pro-atom basis sets

Before fitting, the runner reports the grid-integrated and expected electron counts.
An absolute error below `1e-4` electrons is logged at INFO. An error at or above
that threshold produces a warning. Cached runs use the reference count stored
with the wavefunction density. If the checkpoint lacks a reference count, the
runner reports the integrated value and warns that it cannot check its accuracy.

Before fitting a fresh or cached density, the runner compares the molecular density
with every unit-population radial primitive on the same molecular grid. It warns
once if `abs(density) < cutoff` and any `abs(primitive) >= cutoff`, reporting the
number of distinct points and the largest primitive value there. The cutoff comes
from the partition's `density_cutoff`, which defaults to HORTON-Part's
`DENSITY_CUTOFF` (1e-15 electrons/bohr³ in 1.2.0). The check uses the selected
LISA or GISA basis and the initial Slater shells for MBIS. Plain ISA uses tabulated
densities. Fitting continues after the warning.

After HORTON normalizes the stockholder weights, the runner also compares each
assigned density `w_A * rho` with the primitives centered on atom A, on the
grid used for those weights. It reports the first affected update per atom,
including how many flagged points still have molecular density above or at the
cutoff. MBIS uses its current Slater exponents for this comparison. Alternating
methods update weights during fitting. Global LISA updates them after the
optimizer returns, so a global fit that stops inside the optimizer can only
report the pre-fit molecular check.

With `method: LISA`, the controller defaults to alternating LISA with `solver: cvxopt`.
The alternating scheme partitions the density and fits each atom separately at each stockholder step.
Use `solver: sc` for self-consistent atomic fits.
For a joint fit of every atom’s coefficients on the molecular grid, select a global solver.

```yaml
method: LISA
solver: global-cvxopt_custom
```

The runner's global CVXOPT callback rejects trial pro-molecule densities that are
nonpositive at points where the molecular density reaches HORTON-Part's density
cutoff. CVXOPT can then shorten the step. The runner uses the returned
coefficients only when CVXOPT reports optimal termination.
Consecutive requests at identical coefficient values reuse the previous
objective and available derivatives. Each Hessian request applies CVXOPT's
current multiplier to the stored unscaled Hessian.

Global Gaussian LISA Hessians use `overlap_screening_cutoff: 1.0e-20` by default.
The runner computes analytic overlaps between L²-normalized spherical Gaussians
at the supplied atomic coordinates and skips pairs with overlap strictly below
the cutoff. The diagonal, non-Gaussian pairs, objective and gradient are retained.
Set the cutoff to `0` for a full Hessian.

The `global-cvxopt_custom` solver defaults to blocks of 8192 grid points.
Set `kernel_settings.solver_block_size` to a positive integer to change the block size,
or set it explicitly to `null` for a dense fit.
The runner computes basis values for one grid block per
worker, accumulates the objective and its derivatives, then discards those
values. It assembles one triangle of the Hessian and preserves signed
quadrature weights. When the Fortran library is available, one OpenMP team
evaluates HORTON exponential primitives, the pro-molecule density, KLD, gradient
and screened Hessian in a single call per optimizer request. `hardware_setup.num_threads` sets
the worker count (one by default). `kernel_settings.solver_tile_size` selects the maximum number
of resolved points per inner tile (default 512). Each worker retains one tile
of basis values and reduces its derivatives in original grid-block order.
Source-only installations and other basis helpers use Python block workers
with one BLAS thread each. The sampled molecular density,
stockholder weights, and multipoles use the usual HORTON grid.

Use `solver: global-sc_custom` for HORTON-Part’s global self-consistent updates. With
grid blocks enabled, each update integrates the shell populations over the
molecular grid and reuses the old model density for the entropy history. The
Fortran SC kernel forms the model and all shell integrals in one pass through
the basis tiles. For atoms whose Gaussian exponents double from the most diffuse
shell to the tightest, it evaluates one exponential per atom and grid point.
It obtains each tighter Gaussian by squaring the preceding unnormalized value,
then applies the shell's normalization.

Custom global SC and DIIS fits warn once when the molecular density reaches
the cutoff but the promolecule falls below it. The warning also applies to
the SC warm-up before CVXOPT. HORTON's population update omits those points.
If the fitted populations sum to fewer electrons than the grid integral,
check whether the basis needs more diffuse functions.

Use `global-sc-cvxopt_custom` to warm-start constrained global CVXOPT with global SC.
For example, the intermediate C₂₄H₁₂ grid used eight threads and 2,048-point tiles
for the fast SC update.

```yaml
method: LISA
solver: global-sc-cvxopt_custom
hardware_setup:
  num_threads: 8
kernel_settings:
  solver_tile_size: 2048
sc_warmup:
  kld_threshold: 0.05
  patience: 3
```

The defaults switch after three consecutive completed SC updates with
`0 <= previous_KLD - current_KLD < 0.05`. A larger decrease or an increase
resets the count. CVXOPT starts from the coefficients at the reported KLD
and applies its usual convergence criteria. If SC reaches its iteration
limit or proposes invalid populations, the last scored coefficients go to
CVXOPT. The log reports the switch and the KLD history covers both phases.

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

Use `solver: global-m-newton_custom` for HORTON-Part’s global modified Newton method.
Use `solver: global-diis_custom` for HORTON-Part’s fixed-depth global Pulay DIIS.
Its default history depth is eight, and it uses the same population update as global SC.
Use `solver: global-quasi-newton_custom` for HORTON-Part’s BFGS solver. Its default
starts with the identity as the inverse Hessian and updates that approximation
from changes in coefficients and gradients after accepted steps.

Use `solver: global-m-newton-positive_custom` to require a strictly positive population
for each Gaussian primitive at every accepted Newton iterate. A local partition
class uses CVXOPT to solve the coefficient-bounded quadratic subproblem. The
line search evaluates the extended KL on the fixed set of points where the
target density reaches HORTON's cutoff, including positive trial densities
below that cutoff. The solver stops when the
projected gradient meets the partition threshold. Coefficients can approach
zero. The population term in the extended KL is the same as in HORTON's modified
Newton method. This solver uses grid blocks of 8,192 points by default and accepts
`solver_block_size` and `hardware_setup.num_threads`.

Use `solver: cvxopt-rescaled` to start each atomic CVXOPT fit at its currently assigned
electron count. The wrapper multiplies the incoming Gaussian populations by the ratio of
the assigned electron count to their sum, preserving their proportions.
Changing the starting vector can affect convergence in either direction. A failed
inner fit stops the rescaled run and reports the assigned atomic population.

Use `--example --method GISA` to fit Gaussian pro-atoms by quadratic programming. GISA uses
the `quadprog` solver by default. Select `--basis gbasis0` for the built-in Gaussian
basis or `--basis set2-11-ravqz` for the bundled `set2-11-ravqz` basis.

Use `--basis gbasis0` for HORTON-Part’s built-in GISA Gaussian basis. Omitting
`--basis` also selects the HORTON-Part default.
The package includes the CamCASP-derived radial basis `set2-11-ravqz`.
Select it with `qcp_run_horton --example --method LISA --basis set2-11-ravqz --wfn <file.fchk>`.
See the [basis notes](basis/BASIS.md) for element coverage, local overrides, and the CamCASP comparison test.

## Generate a standalone HORTON-Part job

Running `qcp_run_horton` with no arguments prints help. Use
`qcp_run_horton --example` to write `horton_wpart_controller.yml` in the current directory.
Set its wavefunction path and calculation settings, then run:

```sh
qcp_run_horton input.yml
python input_script.py
```

By default, the script is written beside the input YAML. For example,
`horton_wpart_controller.yml` generates `horton_wpart_script.py`, and
`input.yml` generates `input_script.py`. Add `--exc` to run it immediately.
The script begins with editable Python literals for `part_settings`, `grid_settings`,
`density_settings`, and `output_files`. For a custom LISA or GISA basis,
`part_settings["custom_basis_data"]` holds the orders, exponents, and initial
populations for the elements present in the wavefunction. Each basis list fits
on one line in the script and the results YAML. A shared initial population is
written once per element. Set `initials=0.1` to give every function that initial population, or
use a float for a single element, such as `initials={1: 0.1, 8: [0.2, 0.3]}`.
It runs with HORTON-Part and `qcp_density_operations`. Edit `density_settings["wave_function"]["wfn_file"]`
when moving the job. A relative wavefunction path resolves against the script directory.
Output paths are relative to the directory where the script runs unless absolute.

## Evaluated density checkpoints

```yaml
density:
  wave_function: molecule.fchk.xz
  density_file: null
  keep_density: false
  clean_if_failed: false
```

A wavefunction-only job evaluates the density with `qcp_density_operations` and writes
`tmp.density-<FCHK hash prefix>-<unique suffix>.npz` in the working directory before
starting the fit. The log gives the absolute path. Enable `keep_density` to retain it
after success. Exceptions, failed postprocessing, and unconverged fits preserve a
completed checkpoint by default. On failure, `clean_if_failed: true` takes precedence.
The results manifest lists retained files under `files.density`.

To reuse a checkpoint, set `density.density_file` to its path. The runner skips
wavefunction parsing and density evaluation. If `wave_function` is also supplied,
the SHA-256 of its **uncompressed contents** must match the digest in the archive.
Both input paths resolve relative to the YAML file. A supplied density is always
preserved.
To suppress reporting the FCHK hash and its timing in the results manifest,
use `wave_function: {wfn_file: molecule.fchk, compute_hash: false}` under `density`.
Checkpoint creation and verification always use the content digest.

When a job specifies `grid`, its normalized settings, including defaults, must match
`grid_config_sha256` in the density archive. The results manifest records the matching
digest as `grid_config_sha256`. Omit `grid` to use the saved quadrature.
The runner reconstructs HORTON's atomic grids and verifies their points, weights and
shells against the stored arrays and `grid_sha256`. Native HORTON `part-gen` archives
without provenance can be used as the sole input with `grid` omitted.

The NPZ holds ordinary numeric arrays in HORTON's `part-gen` layout, including
`density`, `points` (bohr), `weights` (bohr³), `aim_weights`, atomic numbers and
coordinates, and each atom's radial quadrature and shell boundaries. The
`provenance_yaml` entry holds the validated grid, both grid hashes, the FCHK
content hash, the evaluator package's version and Python source SHA-256, and the
installed versions of QC-Grid, QC-IOData and QC-GBasis.

```python
import numpy as np

with np.load("density-r300-a302.npz", allow_pickle=False) as data:
    print(data["provenance_yaml"].item())
    print(data["density"].shape, data["weights"] @ data["density"])
```

With `lmax` set to 4 or 5 and `horton_atomic_moments: true` under `output`, the script writes atomic charges, Cartesian moments and real spherical moments to
`results_supp/<method>_Hortons_atomic_grid_evaluation.yml`. The `convention` entry specifies the site origin,
units and component order for both arrays. The order lists use one line per rank.
For example, the spherical dipoles are `Q_10c, Q_11c, Q_11s`, and the Cartesian
quadrupoles are `xx, xy, xz, yy, yz, zz`. Each label indexes the corresponding
value in every site's array. The wrapper writes the configured
ORIENT `.mom` file after `--exc`. If you ran the generated Python file separately,
run `qcp_run_horton input.yml --postprocess` in the results directory.

For LISA, GISA, and MBIS, the standalone job writes `results_supp/<method>_weights.yml` with atomic numbers,
coordinates in bohr, and HORTON-Part-style `bs_info_0`, `bs_info_1`, … tables.
Each row holds a primitive's radial order, exponent, and fitted population.
Postprocessing converts these tables into the configured `solution_file`
(default `results_supp/solution.yml`). Each site records `initial_coefficients` and
`final_coefficients`. The top-level `converged` flag is true when the last
outer iteration met the HORTON-Part convergence threshold. To evaluate stockholder weights at a point in bohr:

```python
from qcp_objects.objects.isa import Stockholder_Partitioning

stockholder = Stockholder_Partitioning.from_file("results_supp/solution.yml")
weights = stockholder.partition_weights([0.0, 0.0, 0.0])
```

The `output.results_file` setting names the results manifest and defaults to
`store_results.yml`. It records the resolved calculation settings and the paths of
the files produced. Postprocessing adds the ORIENT and stockholder file paths.
The top-level `hash_of_config_file` is a SHA-256 digest of the validated input
options, including defaults and output settings. Comments,
formatting, and YAML key order do not affect it. `qcp_run_horton_version` records
the generator's `qcp_run_horton --version` value.
