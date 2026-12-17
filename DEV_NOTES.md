# Developer notes

## Numerical issues in HORTON-Part 1.2.0

These operations live in the installed dependency. Recheck them when
upgrading HORTON-Part. The runner's custom LISA safeguards do not change
the upstream implementations.

- **MBIS** (`mbis.py:128–146,356`). A shell can vanish through exponential
  underflow or because every assigned density falls below the cutoff.
  Both radial moments then vanish and the exponent update `3 * m0 / m1`
  yields NaN. A single point at one bohr with unit weight, density `1e-20`
  and initial parameters `[1., 2.]` reproduces this in `opt_mbis_propars`.
  Check the shell moments and resulting exponent before updating the atom.
  The final valence width also takes the reciprocal of the last exponent.
- **Quasi-Newton LISA** (`algo/quasi_newton.py:42–47`, called by
  `alisa.py:919` and `glisa.py:758`). BFGS divides by both `s @ y` and
  its square. An unchanged gradient gives zero curvature. Even with
  `s = y = [1e-90]`, the dot product survives but its square underflows
  in float64. Both cases produced NaN. Skip or reset the update when
  curvature is non-finite or too small to use safely.
- **Global SC and entropy** (`glisa.py:856–871` and
  `core/stockholder.py:145–151`). Both mask points where the promolecule
  is below the cutoff, even for resolved molecular density. A finite
  entropy can therefore hide missing population. On the H₂ 300 × 302
  checkpoint with one Gaussian of exponent 10 per atom, the first SC
  update retained about 1.7006 of 2 electrons. Preserve a positive
  density cutoff. A zero cutoff also admits zero denominators.
- **Gaussian basis** (`core/basis.py:163–166` and `gisa.py:389–394`).
  The exponential helper accepts zero exponents. A zero Gaussian exponent
  gives a zero denominator on the corresponding GISA overlap diagonal.
  Require finite, strictly positive exponents before forming the matrix.

## HORTON Cartesian moment order

HORTON-Part calls QC-Grid to integrate Cartesian monomials. Import
`generate_orders_horton_order` from `grid.utils` and call it with
`(rank, "cartesian")` to get the ordered triples of powers of x, y and z.
For rank two the labels are `xx, xy, xz, yy, yz, zz`. The wrapper uses this
function to write `convention.cartesian_order` in the multipoles YAML.
Compare the triples rank by rank with the labels from
`qcp_objects.convention.multipolar_ordering.CartesianComponentOrder.UPPER_TRIANGULAR`.
Rank zero is named `charge` in the YAML and `0` by qcp_objects.

The Cartesian output contains primitive moments with traces. ORIENT consumes
HORTON's separately integrated real spherical components. For a Cartesian
translation with qcp_objects, multiply each rank by its Stone factor
`(2l - 1)!! / l!` and request `keep_traces=True`. Divide by that factor to
compare the translated result to a primitive Cartesian density integral.

## Persisting sampled molecular density

qcpAPI currently passes the sampled density from Horton to KLD within a single
joined run. A future density object could store the checkpoint with its
wavefunction and exact grid identifiers so an independent KLD job could reuse it.
The object could also record the resource usage of creating the checkpoint.

The parent runner writes `results_supp/density_resources.yml` and
`results_supp/main-run_ressources.yml` when each phase exits, including when a
memory-scoped child is killed. On wrapper exit it also writes
`results_supp/whole_run_resources.yml`. The density report marks cached work as
reused. New HORTON checkpoints carry the original density measurement in the
NPZ member `density_resource_usage_json`, a scalar string containing a
serialized `ProcessResourceUsage`. Moving the NPZ alone preserves that cost.
If the checkpoint lacks a measurement, the reused report records only `reused: true`.
qcpAPI's run summary uses `resource_usage.whole_run` in `store_results.yml`.
