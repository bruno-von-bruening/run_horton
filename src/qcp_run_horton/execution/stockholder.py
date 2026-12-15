"""Runner-local HORTON partitions and their density checks."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from itertools import islice
from pathlib import Path
from tempfile import TemporaryFile
import time
import warnings

import cvxopt
import horton_part
import numpy as np
import yaml
from horton_part.core.cache import just_once
from horton_part.utils import check_pro_atom_parameters
from scipy.linalg.blas import dsyrk
from threadpoolctl import threadpool_limits


def _validate_exponents(exponents):
    # Zero exponents have no normalized Gaussian and make pair ratios undefined.
    if not np.isfinite(exponents).all() or np.any(exponents <= 0.0):
        raise ValueError("LISA requires finite positive exponents")


def _finite_terms(terms):
    # Check only the reduced objective and requested derivatives, once per evaluation.
    if terms is None:
        return None
    values = terms if isinstance(terms, tuple) else (terms,)
    return terms if all(np.isfinite(value).all() for value in values) else None


def primitive_envelope(basis, number, radii):
    # Compare each unit-population primitive at the same physical points.
    maximum = np.zeros(len(radii))
    for shell in range(basis.get_nshell(number)):
        values = basis.compute_proshell_dens(number, shell, 1.0, radii)
        np.maximum(maximum, np.abs(values), out=maximum)
    return maximum


class StockholderTailCheck:
    def update_at_weights(self, force_on_molgrid=False):
        # Let HORTON construct its promolecule, normalize and clip its weights first.
        result = super().update_at_weights(force_on_molgrid=force_on_molgrid)
        if not hasattr(self, "_tail_warnings"):
            self._tail_warnings = set()

        # Alternating fits can produce a new mismatch on a later stockholder update.
        for atom in range(self.natom):
            if atom in self._tail_warnings:
                continue
            index = None if self.on_molgrid or force_on_molgrid else atom
            self._check_assigned_density(atom, index)
        return result

    def _check_assigned_density(self, atom, index):
        # Use the actual current Slater exponents for each MBIS atom (even for the same element).
        number = self.numbers[atom]
        if isinstance(self, horton_part.MBISWPart):
            begin, end = self._ranges[atom:atom + 2]
            exponents = self.cache.load("propars")[begin + 1:end:2]
            basis = horton_part.ExpBasisFuncHelper(
                exponents_orders={number: np.ones_like(exponents)}, exponents={number: exponents})
        else:
            basis = self.bs_helper

        # HORTON keeps weights on either the atom's local grid or the full molecular grid.
        rho = self.get_moldens(index)
        points = self.get_grid(index).points
        weights = self.cache.load(f"at_weights_{atom}")
        count = atomic_only = 0
        largest = 0.0
        cutoff = self.density_cutoff
        for start in range(0, len(rho), 8192):
            block = slice(start, start + 8192)
            negligible = np.abs(rho[block] * weights[block]) < cutoff
            if not np.any(negligible):
                continue
            radii = np.linalg.norm(points[block][negligible] - self.coordinates[atom], axis=1)
            envelope = primitive_envelope(basis, number, radii)
            active = envelope >= cutoff
            count += np.count_nonzero(active)
            atomic_only += np.count_nonzero(active & (np.abs(rho[block][negligible]) >= cutoff))
            largest = max(largest, float(envelope.max()))

        # Report the first affected update for each atom and continue the native fit.
        if count:
            self._tail_warnings.add(atom)
            warnings.warn(
                f"Stockholder density tail mismatch for atom {atom + 1} (Z={number}) on {count} of "
                f"{len(rho)} grid points: |w_A * rho| < {cutoff:.2g} e/bohr^3 while a unit-population "
                f"primitive reaches the cutoff (largest {largest:.3g} e/bohr^3). "
                f"On {atomic_only} of these points the molecular density reaches the cutoff. "
                "This can cause numerical problems in the stockholder fit.", RuntimeWarning, stacklevel=3)


class GaussianOverlapScreen:
    """Retained lower-triangular Gaussian Hessian entries grouped for matrix multiplication."""

    def __init__(self, keep):
        # Group identical column masks within each strip. Every retained pair occurs once.
        self.keep = keep
        self.groups = []
        lower = np.tril(keep)
        for start in range(0, len(keep), 16):
            stop = min(start + 16, len(keep))
            patterns, labels = np.unique(lower[start:stop, :stop].T, axis=0, return_inverse=True)
            for group, pattern in enumerate(patterns):
                rows = start + np.flatnonzero(pattern)
                if len(rows):
                    cols = np.flatnonzero(labels == group)
                    self.groups.append((self._index(rows), self._index(cols), np.ix_(rows, cols)))

    @staticmethod
    def _index(indices):
        # Contiguous coefficient ranges can use BLAS views of the weighted basis.
        if indices[-1] - indices[0] + 1 == len(indices):
            return slice(indices[0], indices[-1] + 1)
        return indices

    @classmethod
    def build(cls, basis, numbers, coordinates, cutoff):
        # Signed coefficients do not enter normalized overlaps of unit Gaussian primitives.
        if cutoff == 0.0 or not isinstance(basis, horton_part.ExpBasisFuncHelper):
            return None
        orders = np.concatenate([basis.get_order(z) for z in numbers])
        exponents = np.concatenate([basis.get_exponent(z) for z in numbers])
        _validate_exponents(exponents)
        centers = np.repeat(coordinates, [basis.get_nshell(z) for z in numbers], axis=0)
        keep = np.ones((len(orders), len(orders)), dtype=bool)

        # Compare overlaps in log space. Other primitive types and all diagonals are retained.
        gaussian = orders == 2.0
        log_cutoff = np.log(cutoff)
        for i in np.flatnonzero(gaussian):
            j = np.flatnonzero(gaussian[:i])
            a, b = exponents[i], exponents[j]
            diff = centers[j] - centers[i]
            r2 = np.einsum("ij,ij->i", diff, diff)
            small, large = np.minimum(a, b), np.maximum(a, b)

            # Keep the logarithm finite even when the ratio rounds to zero.
            with np.errstate(under="ignore"):
                ratio = small / large
                log_ratio = np.log(small) - np.log(large)
                log_overlap = 1.5 * (np.log(2.) + 0.5 * log_ratio - np.log1p(ratio))
                log_overlap -= small / (1. + ratio) * r2
            keep[i, j] = keep[j, i] = log_overlap >= log_cutoff
        return None if keep.all() else cls(keep)

    def add_triangle(self, lower, scaled, sign):
        # Rows of scaled are weighted primitives. Accumulate only retained coefficient pairs.
        for rows, cols, destination in self.groups:
            lower[destination] += sign * (scaled[rows] @ scaled[cols].T)


class GlobalKLDHistory:
    """Record scored coefficients without retaining a molecular grid per iterate."""

    def __init__(self, filename=None, coefficient_file=None):
        self.path = Path(filename).absolute() if filename else None
        self.coefficient_path = Path(coefficient_file) if coefficient_file else (
            self.path.with_name("coefficient_history.yml") if self.path else None)
        if self.path and self.coefficient_path.resolve() == self.path:
            raise ValueError("KLD history and coefficient history require different filenames")
        self._rows = TemporaryFile() if self.path else None
        self.klds = []
        self.in_memory = []
        self.last = None

    def _write_weights(self, coefficients, first):
        # HORTON can memory-map the trajectory without another permanent result file.
        self._rows.write(np.asarray(coefficients, dtype="<f8").tobytes())
        vector = yaml.safe_dump(coefficients.tolist(), default_flow_style=True, width=float("inf")).strip()
        with self.coefficient_path.open("w" if first else "a", encoding="utf-8") as stream:
            if first:
                stream.write(f"initial_coefficients: {vector}\n")
            else:
                if len(self.klds) == 1:
                    stream.write("iteration_coefficients:\n")
                stream.write(f"    - {vector}\n")

    def record(self, phase, step, coefficients, kld):
        # CVXOPT starts from the SC endpoint. Both phase labels refer to the same weight row.
        first = self.last is None
        handoff = not first and step == 0
        row = len(self.klds) - int(handoff)
        if handoff and not np.array_equal(coefficients, self.last):
            raise ValueError("CVXOPT starting weights differ from the last SC iterate")

        # Publish a complete weight row before the text entry that makes it visible to readers.
        if self.path:
            if not handoff:
                self._write_weights(coefficients, first)
            with self.path.open("w" if first else "a", encoding="utf-8") as stream:
                if first:
                    stream.write(f"# KLD at start of each update. Coefficient rows in {self.coefficient_path.name}: "
                                 "row 0 is the initial guess, then one row per update.\n")
                previous = f"{self.klds[-1]:.12f} " if step else ""
                if previous and self.path.suffix.lower() in (".yml", ".yaml"):
                    previous = "- " + previous
                stream.write(f"{previous}# {phase} {step} weights_row={row} KLD={kld:.17g}\n")

        # Direct API calls without a file retain HORTON's ordinary in-memory history.
        if not handoff:
            self.last = coefficients.copy()
            self.klds.append(float(kld))
            if self.path is None:
                self.in_memory.append(self.last)

    def publish(self, part):
        # HORTON pairs each source entropy with the coefficients after the update.
        if self.path:
            vector = yaml.safe_dump(self.last.tolist(), default_flow_style=True, width=float("inf")).strip()
            with self.coefficient_path.open("a", encoding="utf-8") as stream:
                if len(self.klds) == 1:
                    stream.write("iteration_coefficients: []\n")
                stream.write(f"final_coefficients: {vector}\n")
            self._rows.flush()
            rows = np.memmap(self._rows, dtype="<f8", mode="r", shape=(len(self.klds), len(self.last)))
            self._rows.close()
            part.live_kld_history = self
        else:
            rows = self.in_memory
        part.history_propars = rows[1:]
        part.history_entropies = self.klds[:-1]
        part.cache.dump("niter", len(self.klds) - 1, tags="o")


class CheckedGlobalLinearISAWPart(StockholderTailCheck, horton_part.GlobalLinearISAWPart):
    """Global LISA with a KL domain check and assigned-density diagnostics."""

    def __init__(self, *args, overlap_screening_cutoff=1e-20, kld_history_file=None, coefficient_history_file=None, **kwargs):
        # Zero requests the complete Hessian. Normalized overlaps are dimensionless.
        if not np.isfinite(overlap_screening_cutoff) or not 0. <= overlap_screening_cutoff <= 1.:
            raise ValueError("overlap_screening_cutoff must be between 0 and 1")
        self.overlap_screening_cutoff = overlap_screening_cutoff
        self.kld_history_file = kld_history_file
        self.coefficient_history_file = coefficient_history_file
        self._sc_warned = False
        super().__init__(*args, **kwargs)

        # Both SC and the KL masks include equality at the density cutoff.
        if not np.isfinite(self.density_cutoff) or self.density_cutoff <= 0:
            raise ValueError("density_cutoff must be finite and positive")
        if isinstance(self.bs_helper, horton_part.ExpBasisFuncHelper):
            for number in np.unique(self.numbers):
                _validate_exponents(self.bs_helper.get_exponent(number))

    def _warn_sc_omissions(self, model, omitted=None):
        # Native SC counts omissions in its integration loop. Other paths use the existing model.
        if self._sc_warned:
            return
        if omitted is None:
            omitted = np.count_nonzero((self._moldens >= self.density_cutoff) & (model < self.density_cutoff))
        if omitted:
            self._sc_warned = True
            warnings.warn(
                f"Global SC cutoff omitted {omitted} grid point{'s' if omitted != 1 else ''} where molecular "
                f"density reaches {self.density_cutoff:.2g} e/bohr^3 but the promolecule is below it. "
                "Check the diffuse basis functions for missing population.", RuntimeWarning, stacklevel=3)

    def calc_promol_dens(self, propars):
        # Inspect the dense model used by HORTON's SC and DIIS population updates.
        model = super().calc_promol_dens(propars)
        if self._solver in ("sc", "diis"):
            self._warn_sc_omissions(model)
        return model

    def _finalize_propars(self):
        # HORTON copies every history into an ndarray; keep disk-backed weights mapped instead.
        rows = self.history_propars
        if not isinstance(rows, np.memmap):
            return super()._finalize_propars()
        self.history_propars = []
        try:
            super()._finalize_propars()
        finally:
            self.history_propars = rows
        self.cache.dump("history_propars", rows, tags="o")

    @cached_property
    def _overlap_screen(self):
        # Reuse this geometry- and basis-dependent screening plan at every iterate.
        screen = GaussianOverlapScreen.build(self.bs_helper, self.numbers, self.coordinates, self.overlap_screening_cutoff)
        if screen is not None:
            dropped = np.count_nonzero(np.tril(~screen.keep))
            size = len(screen.keep)
            self.logger.info(f"Gaussian overlap screening skips {dropped} of {size*(size+1)//2} "
                             f"unique Hessian pairs at cutoff {self.overlap_screening_cutoff:.3g}.")
        return screen

    def _hessian_triangle(self, basis, curvature):
        # Split signed weights before taking square roots, preserving negative quadrature contributions.
        size = basis.shape[1]
        lower = np.zeros((size, size), order="F")
        for sign in (1.0, -1.0):
            selected = curvature > 0.0 if sign == 1.0 else curvature < 0.0
            if not np.any(selected):
                continue
            if self._overlap_screen is None:
                scaled = basis[selected] * np.sqrt(sign * curvature[selected])[:, None]
                lower = dsyrk(sign, scaled.T, beta=1.0, c=lower, lower=1, overwrite_c=1)
            else:
                values = basis.T if selected.all() else basis[selected].T
                scaled = np.multiply(values, np.sqrt(sign * curvature[selected]), order="C")
                self._overlap_screen.add_triangle(lower, scaled, sign)
        return lower

    def _working_matrix(self, rho, rho0, nb_par, nderiv=0):
        # Newton callers unpack these terms directly, so fail before a linear solve.
        with np.errstate(divide="raise", invalid="raise", over="raise", under="ignore"):
            terms = self._dense_terms(rho, rho0, nb_par, nderiv)
        if _finite_terms(terms) is None:
            raise FloatingPointError("Non-finite global LISA objective or derivatives")
        return terms

    def _dense_terms(self, rho, rho0, nb_par, nderiv):
        # Keep the native dense value and gradient. Screen second derivatives in bounded point blocks.
        if nderiv != 2 or self._overlap_screen is None:
            return super()._working_matrix(rho, rho0, nb_par, nderiv)
        value, gradient = super()._working_matrix(rho, rho0, nb_par, 1)
        lower = np.zeros((nb_par, nb_par))
        for start in range(0, len(rho), 8192):
            points = slice(start, start + 8192)
            model = rho0[points]
            keep = (rho[points] >= self.density_cutoff) & (model >= self.density_cutoff)
            ratio = np.divide(rho[points], model, where=keep, out=np.zeros_like(model))
            curvature = np.divide(self.grid.weights[points] * ratio, model, where=keep, out=np.zeros_like(model))
            lower += self._hessian_triangle(self.pro_shells[:, points].T, curvature)
        return value, gradient, lower + np.tril(lower, -1).T

    def _cvxopt_terms(self, coefficients, active, nderiv):
        # Reject undefined logarithms before HORTON's tail mask can discard these points.
        model = self.calc_promol_dens(coefficients)
        if np.any(active & ((model <= 0.0) | ~np.isfinite(model))):
            return None
        try:
            return self._working_matrix(self._moldens, model, len(coefficients), nderiv)
        except FloatingPointError:
            return None

    def solver_cvxopt(self, allow_neg_pars=False, verbose=False, *, initial=None, history=None, **cvxopt_options):
        # Set up HORTON's population constraints and record the common starting point.
        density = self._moldens
        active = density >= self.density_cutoff
        population = self.grid.integrate(density)
        initial = self.propars.copy() if initial is None else initial.copy()
        size = len(initial)
        if history is None:
            history = GlobalKLDHistory(self.kld_history_file, getattr(self, "coefficient_history_file", None))
        iteration = -1
        evaluations = [0, 0]
        reused = [0, 0]
        last_point = None
        last_order = 0
        last_terms = None
        rejected = 0
        inequalities = {} if allow_neg_pars else {
            "G": cvxopt.matrix(-np.eye(size)), "h": cvxopt.matrix(0.0, (size, 1))}

        def record_iterate(coefficients, kld):
            nonlocal iteration
            # Repeated KKT factorizations at identical weights belong to the same iterate.
            if iteration >= 0 and np.array_equal(coefficients, history.last):
                return
            iteration += 1
            history.record("CVXOPT", iteration, coefficients, kld)
            self.logger.info(f"Global CVXOPT iteration {iteration}: molecular KLD {kld:.12g}.")

        def objective(x=None, z=None):
            nonlocal rejected, last_point, last_order, last_terms
            # CVXOPT requests a starting point before evaluating trial steps.
            if x is None:
                return 0, cvxopt.matrix(initial)
            coefficients = np.asarray(x).ravel()

            # Report inadmissible trials to CVXOPT before returning any derivatives.
            nderiv = 1 if z is None else 2
            evaluations[nderiv - 1] += 1
            point = coefficients.tobytes()
            if point == last_point and nderiv <= last_order:
                terms = last_terms
                reused[nderiv - 1] += 1
            else:
                # Store only one exact coefficient vector and its unscaled derivatives.
                terms = self._cvxopt_terms(coefficients, active, nderiv)
                last_point, last_terms = point, terms
                last_order = 2 if terms is None else nderiv
            if terms is None:
                rejected += 1
                return None
            value, gradient = terms[:2]
            jacobian = cvxopt.matrix(gradient, (1, size))
            if z is None:
                return value, jacobian
            record_iterate(coefficients, value)
            return value, jacobian, z[0] * cvxopt.matrix(terms[2])

        # Keep the last trial out of the partition cache when the solver fails.
        solution = cvxopt.solvers.cp(
            objective, A=cvxopt.matrix(1.0, (1, size)), b=cvxopt.matrix(population),
            verbose=verbose, options=cvxopt_options, **inequalities)
        self.logger.info(f"Global CVXOPT evaluations: {evaluations[0]} gradient-only requests, "
                         f"{evaluations[1]} Hessian requests, {rejected} trials outside the KL domain.")
        self.logger.info(f"Reused {reused[0]} gradient-only and {reused[1]} Hessian requests "
                         "at identical coefficients.")
        if solution["status"] != "optimal":
            raise RuntimeError(f"Global CVXOPT fit did not converge (status {solution['status']!r}).")
        fitted = np.asarray(solution["x"]).ravel()
        model = self.calc_promol_dens(fitted)
        check_pro_atom_parameters(fitted, pro_atom_density=model,
                                  total_population=population, check_monotonicity=False, logger=self.logger)

        # Some CVXOPT settings accept the final point after a gradient-only request.
        if iteration < 0 or not np.array_equal(fitted, history.last):
            record_iterate(fitted, self._compute_entropy(density, model))
        self.propars[:] = fitted
        history.publish(self)
        return self.propars


class BlockedGlobalLinearISAWPart(CheckedGlobalLinearISAWPart):
    """Accumulate global LISA derivatives without retaining full-grid basis tables."""

    _positive_objective = False

    def __init__(self, *args, solver_block_size, solver_workers=1, solver_tile_size=512, require_native=False, **kwargs):
        # Limit the number of pointwise basis evaluations held simultaneously.
        if isinstance(solver_block_size, bool) or not isinstance(solver_block_size, (int, np.integer)) or solver_block_size < 1:
            raise ValueError("solver_block_size must be a positive integer")
        self.solver_block_size = int(solver_block_size)
        if isinstance(solver_workers, bool) or not isinstance(solver_workers, (int, np.integer)) or solver_workers < 1:
            raise ValueError("solver_workers must be a positive integer")
        self.solver_workers = int(solver_workers)
        if isinstance(solver_tile_size, bool) or not isinstance(solver_tile_size, (int, np.integer)) or solver_tile_size < 1:
            raise ValueError("solver_tile_size must be a positive integer")
        self.solver_tile_size = int(solver_tile_size)
        super().__init__(*args, **kwargs)

        # Check the backend before the solver starts evaluating populations.
        if require_native and self._native_grid is None:
            raise RuntimeError("This job requires the Fortran/OpenMP global LISA evaluator. "
                               "Check the qcp_run_horton build and the selected basis.")

    @cached_property
    def _native_grid(self):
        # The binding returns None for an unavailable library or unsupported basis.
        from .fortran_grid import FortranGrid

        native = FortranGrid.for_partition(self)
        if native is None:
            self.logger.info("Python global LISA block evaluator.")
        else:
            self.logger.info(f"Fortran global LISA grid evaluator with up to {native.workers} OpenMP threads "
                             f"and {self.solver_tile_size}-point tiles.")
        return native

    def _point_blocks(self):
        # Preserve molecular grid order, including the final partial block.
        for start in range(0, self.grid.size, self.solver_block_size):
            yield slice(start, min(start + self.solver_block_size, self.grid.size))

    @cached_property
    def _exponential_shells(self):
        # Cache only per-shell constants. HORTON supplies the unit-population normalization.
        helper = self.bs_helper
        parameters = {}
        if isinstance(helper, horton_part.ExpBasisFuncHelper):
            for number in np.unique(self.numbers):
                orders = helper.get_order(number)
                if np.all(orders == orders[0]):
                    norms = [helper.compute_proshell_dens(number, i, 1.0, np.zeros(1))[0]
                             for i in range(helper.get_nshell(number))]
                    parameters[number] = orders[0], helper.get_exponent(number), np.asarray(norms)
        return parameters

    def _basis_block(self, points):
        # Use the same HORTON unit-population primitives and molecular coordinates as the dense fit.
        basis = np.empty((self._ranges[-1], len(points)))
        for atom, number in enumerate(self.numbers):
            radii = np.linalg.norm(points - self.coordinates[atom], axis=1)
            first, last = self._ranges[atom:atom + 2]
            if number in self._exponential_shells:
                order, exponents, norms = self._exponential_shells[number]
                shells = basis[first:last]
                np.multiply(-exponents[:, None], radii**order, out=shells)
                np.exp(shells, out=shells)
                shells *= norms[:, None]
            else:
                for shell in range(last - first):
                    basis[first + shell] = self.bs_helper.compute_proshell_dens(number, shell, 1.0, radii)
        return basis.T

    def _map_blocks(self, evaluate):
        # Reduce in grid order, keeping at most one in-flight block per numerical worker.
        blocks = self._point_blocks()
        if self.solver_workers == 1:
            yield from map(evaluate, blocks)
            return
        with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(self.solver_workers) as pool:
            pending = deque(pool.submit(evaluate, block) for block in islice(blocks, self.solver_workers))
            while pending:
                yield pending.popleft().result()
                block = next(blocks, None)
                if block is not None:
                    pending.append(pool.submit(evaluate, block))

    def calc_promol_dens(self, propars):
        # Both optimizers need a scalar model density at every point, including the tails.
        previous = self.__dict__.pop("_sc_previous_model", None)
        if previous is not None and np.array_equal(previous[0], propars):
            return previous[1]
        if self._native_grid is not None:
            return self._native_grid.evaluate(-1, self.solver_tile_size, coefficients=propars)
        model = np.empty(self.grid.size)
        def evaluate(block):
            return block, self._basis_block(self.grid.points[block]) @ propars

        for block, values in self._map_blocks(evaluate):
            model[block] = values
        return model

    def _sc_update_with_model(self, x):
        # HORTON's SC population update integrates x_i b_i rho / rho0 with its density cutoffs.
        sc_update = getattr(self._native_grid, "sc_update", None)
        result = None if sc_update is None else sc_update(x, self._moldens, self.solver_tile_size, return_omitted=True)
        if result is None:
            model = self.calc_promol_dens(x)
            _, gradient = self._working_matrix(self._moldens, model, len(x), 1)
            updated, omitted = -x * gradient, None
        else:
            updated, model, omitted = result

        # Report the first mismatch without changing HORTON's population formula.
        self._warn_sc_omissions(model, omitted)
        if not np.isfinite(updated).all():
            raise FloatingPointError("Non-finite global SC populations")
        return updated, model

    def function_g(self, x):
        # HORTON asks for this same model again when recording the old iterate's entropy.
        updated, model = self._sc_update_with_model(x)
        self._sc_previous_model = (x.copy(), model)
        return updated

    def _sc_warmup(self, kld_threshold, patience, history):
        # Keep source entropies and accepted coefficient vectors in HORTON's iteration order.
        current = self.propars.copy()
        small_decreases = 0
        while True:
            updates = len(history.klds)
            proposed, model = self._sc_update_with_model(current)
            kld = self._compute_entropy(self._moldens, model)
            if not np.isfinite(kld):
                raise ValueError(f"Non-finite KLD after {updates} global SC updates")

            # The KLD belongs to current. Only accept the proposal if another update is needed.
            if updates:
                decrease = history.klds[-1] - kld
                small_decreases = small_decreases + 1 if 0 <= decrease < kld_threshold else 0
            history.record("SC", updates, current, kld)
            self.logger.info(f"Global SC warm-up after {updates} updates: KLD {kld:.12g}, "
                             f"small decreases {small_decreases}/{patience}.")
            if small_decreases >= patience:
                reason = f"{patience} consecutive KLD decreases below {kld_threshold:g}"
                break
            if updates >= self._maxiter:
                reason = "SC iteration limit reached"
                break
            if not np.all(np.isfinite(proposed)) or np.any(proposed < 0):
                reason = "SC proposed invalid populations"
                break
            current = proposed

        # The last scored vector is the exact starting point for constrained CVXOPT.
        self.logger.info(f"Switching to global CVXOPT after {updates} SC updates at KLD {kld:.12g} ({reason}).")
        return current

    def solver_sc_cvxopt(self, kld_threshold=0.05, patience=3, **cvxopt_options):
        # Validate direct calls as well as generated jobs before the first grid traversal.
        if isinstance(kld_threshold, bool) or not np.isfinite(kld_threshold) or kld_threshold <= 0:
            raise ValueError("kld_threshold must be finite and positive")
        if isinstance(patience, bool) or not isinstance(patience, (int, np.integer)) or patience < 1:
            raise ValueError("patience must be a positive integer")
        history = GlobalKLDHistory(self.kld_history_file, getattr(self, "coefficient_history_file", None))
        start = self._sc_warmup(kld_threshold, patience, history)

        # Publish the combined history only after CVXOPT meets its own convergence criteria.
        return self.solver_cvxopt(initial=start, history=history, **cvxopt_options)

    def _cvxopt_terms(self, coefficients, active, nderiv):
        # Form the trial density and its derivatives from the same basis block.
        return self._accumulate_terms(self._moldens, active, nderiv, coefficients=coefficients)

    def _working_matrix(self, rho, rho0, nb_par, nderiv):
        # Modified Newton supplies its previously computed full-grid scalar density.
        terms = self._accumulate_terms(rho, rho >= self.density_cutoff, nderiv, model=rho0)
        if terms is None:
            raise FloatingPointError("Invalid global LISA model density, objective or derivatives")
        return terms

    def _block_terms(self, basis, trial, target, weights, nderiv):
        # Match HORTON's cutoff for valid trials, preserving signed quadrature weights.
        keep = trial >= self.density_cutoff
        ratio = np.divide(target, trial, where=keep, out=np.zeros_like(trial))
        log_ratio = np.log(ratio, where=keep, out=np.zeros_like(ratio))
        value = np.dot(weights * target, log_ratio)
        if nderiv == 0:
            return value, None, None

        # Accumulate only the derivatives requested by this optimizer evaluation.
        factor = weights * ratio
        gradient = -(basis.T @ factor)
        if nderiv == 1:
            return value, gradient, None
        curvature = np.divide(factor, trial, where=keep, out=np.zeros_like(trial))
        return value, gradient, self._hessian_triangle(basis, curvature)

    def _accumulate_terms(self, rho, active, nderiv, *, model=None, coefficients=None):
        # Only the scalar objective and its coefficient-space derivatives accumulate across blocks.
        if nderiv not in (0, 1, 2):
            raise ValueError("nderiv must be 0, 1 or 2")
        started = time.perf_counter()
        if self._native_grid is not None:
            terms = self._native_grid.evaluate(nderiv, self.solver_tile_size, coefficients=coefficients, model=model,
                                               density=rho, active=active, positive=self._positive_objective)
        else:
            # Let the optimizer backtrack if a finite trial overflows during reduction.
            try:
                with np.errstate(divide="raise", invalid="raise", over="raise", under="ignore"):
                    terms = self._python_terms(rho, active, nderiv, model, coefficients)
            except FloatingPointError:
                return None

        # Check the final reduction before accepting the trial.
        if nderiv == 2 and terms is not None:
            self._record_hessian_time(started)
        return _finite_terms(terms)

    def _python_terms(self, rho, active, nderiv, model, coefficients):
        # Use bounded Python blocks for helpers without a native representation.
        size = self._ranges[-1]
        value = 0.0
        gradient = np.zeros(size) if nderiv else None
        hessian = np.zeros((size, size)) if nderiv == 2 else None

        def evaluate(block):
            # NumPy error handling is thread-local, including in the worker pool.
            with np.errstate(divide="raise", invalid="raise", over="raise", under="ignore"):
                return evaluate_block(block)

        def evaluate_block(block):
            # Form this block's trial density with the same basis used in its derivatives.
            selected = active[block]
            if not np.any(selected):
                return 0.0, None, None
            points = self.grid.points[block][selected]
            basis = self._basis_block(points) if model is None or nderiv else None
            trial = basis @ coefficients if model is None else model[block][selected]
            if not np.isfinite(trial).all():
                return None
            if (model is None or self._positive_objective) and np.any(trial <= 0.0):
                return None

            # Evaluate all terms on the same points and quadrature weights.
            target = rho[block][selected]
            weights = self.grid.weights[block][selected]
            return self._block_terms(basis, trial, target, weights, nderiv)

        # A domain violation on any block invalidates the entire CVXOPT trial.
        for terms in self._map_blocks(evaluate):
            if terms is None:
                return None
            block_value, block_gradient, block_hessian = terms
            value += block_value
            if block_gradient is not None:
                gradient += block_gradient
            if block_hessian is not None:
                hessian += block_hessian

        # Preserve signed quadrature contributions and return a symmetric Hessian.
        if gradient is None:
            return value
        if hessian is None:
            return value, gradient
        symmetric = hessian + np.tril(hessian, -1).T
        return value, gradient, symmetric

    def _record_hessian_time(self, started):
        # Record the full derivative callback for either implementation.
        elapsed = time.perf_counter() - started
        self.time_usage.setdefault("global_hessian_seconds", []).append(elapsed)
        self.logger.info(f"Global KL value, gradient and Hessian evaluated together in {elapsed:.3f} s.")

    @just_once
    def fit_coefficients(self):
        """Fit the radial populations consumed by the wrapper's tiled AIM evaluation."""
        self._init_propars()
        started = time.perf_counter()
        fitted = self._opt_propars(**self._solver_options)
        self.history_time_update_propars.append(time.perf_counter() - started)

        self.propars[:] = fitted

    @just_once
    def do_partitioning(self):
        """Populate HORTON's full atomic weight cache for callers requesting its atom properties."""
        self.fit_coefficients()

        # Normalize the stockholder weights, integrate the charges and publish HORTON's histories.
        started = time.perf_counter()
        self.update_at_weights(force_on_molgrid=True)
        charges = self.cache.load("charges", alloc=self.natom, tags="o")[0]
        for atom in range(self.natom):
            weights = self.cache.load(f"at_weights_{atom}")
            charges[atom] = self.pseudo_numbers[atom] - self.grid.integrate(weights, self._moldens)
        self.history_time_update_at_weights.append(time.perf_counter() - started)
        self._finalize_propars()


class PositiveNewtonGlobalLinearISAWPart(BlockedGlobalLinearISAWPart):
    """Global modified Newton with positive primitive populations at every accepted iterate."""

    _positive_objective = True

    def _positive_terms(self, coefficients, active, nderiv):
        # Retain every positive trial density wherever the molecular target reaches the cutoff.
        return self._accumulate_terms(self._moldens, active, nderiv, coefficients=coefficients)

    def _block_terms(self, basis, trial, target, weights, nderiv):
        # The line search integrates over a fixed target mask, including small positive trials.
        population = weights * target
        value = population @ (np.log(target) - np.log(trial))
        if nderiv == 0:
            return value, None, None

        # Normalize primitive values before contraction to avoid inverse-density squares.
        basis /= trial[:, None]
        gradient = -(basis.T @ population)
        if nderiv == 1:
            return value, gradient, None
        return value, gradient, self._hessian_triangle(basis, population)

    def _positive_newton_target(self, current, gradient, hessian):
        # A signed quadrature can give negative curvature. Make the local QP convex.
        eigenvalues = np.linalg.eigvalsh(hessian)
        scale = max(1.0, np.max(np.abs(eigenvalues)))
        floor = np.finfo(float).eps * len(current) * scale
        if eigenvalues[0] < floor:
            shift = floor - eigenvalues[0]
            hessian = hessian + shift * np.eye(len(current))
            self.logger.info(f"Added {shift:.3e} to the Newton Hessian diagonal for the QP.")

        # Solve for d with -d <= current. Its primal slack equals the next populations.
        bounds = cvxopt.spdiag([-1.0] * len(current))
        result = cvxopt.solvers.qp(
            cvxopt.matrix(hessian), cvxopt.matrix(gradient), bounds, cvxopt.matrix(current),
            options={"show_progress": False, "abstol": 1e-12, "reltol": 1e-10, "feastol": 1e-10})
        if result["status"] != "optimal":
            raise RuntimeError(f"Positive Newton quadratic subproblem returned {result['status']!r}.")
        target = np.asarray(result["s"]).ravel()
        if not np.isfinite(target).all() or np.any(target < 0.0):
            raise RuntimeError("CVXOPT returned invalid coefficient slacks for the Newton step.")
        return target

    def _positive_newton_step(self, current, target, active, value, gradient):
        # Convex combinations preserve positivity, including a QP endpoint exactly on a bound.
        fraction = 0.995 if np.any(target == 0.0) else 1.0
        slope = float(gradient @ (target - current))
        objective = value + current.sum()
        roundoff = 16 * np.finfo(float).eps * max(1.0, abs(objective))
        while fraction >= np.finfo(float).eps:
            trial = (1.0 - fraction) * current + fraction * target
            if np.all(trial > 0.0):
                terms = self._positive_terms(trial, active, 1)
                if terms is not None:
                    trial_value, trial_gradient = terms
                    limit = objective + 1e-4 * fraction * min(slope, 0.0) + roundoff
                    if trial_value + trial.sum() <= limit:
                        return trial, trial_gradient + 1.0
            fraction *= 0.5
        raise RuntimeError("Positive Newton line search could not decrease the extended KL objective.")

    def solver_m_newton_positive(self, maxiter=100):
        # HORTON's initialized populations are positive and its extended KL adds their sum.
        current = self.propars.copy()
        if not np.isfinite(current).all() or np.any(current <= 0.0):
            raise ValueError("Positive Newton requires strictly positive finite starting coefficients.")
        active = self._moldens >= self.density_cutoff
        for iteration in range(1, maxiter + 1):
            terms = self._positive_terms(current, active, 2)
            if terms is None:
                raise RuntimeError("Positive Newton model outside the resolved KL domain or non-finite derivatives.")
            value, derivative, hessian = terms
            gradient = derivative + 1.0
            target = self._positive_newton_target(current, gradient, hessian)
            trial, trial_gradient = self._positive_newton_step(current, target, active, value, gradient)

            # Check bound-constrained stationarity, including coefficients approaching zero.
            residual = np.linalg.norm(trial - np.maximum(0.0, trial - trial_gradient), ord=np.inf)
            change = self.compute_change(trial, current)
            self.history_entropies.append(value)
            self.history_changes.append(change)
            self.history_propars.append(trial.copy())
            self.logger.info(f"Positive Newton {iteration}: change {change:.5e}, "
                             f"projected gradient {residual:.5e}, minimum coefficient {trial.min():.5e}.")
            current = trial
            if residual <= self.threshold:
                check_pro_atom_parameters(current, pro_atom_density=self.calc_promol_dens(current),
                                          total_population=self.grid.integrate(self._moldens),
                                          check_monotonicity=False, logger=self.logger)
                self.cache.dump("niter", iteration, tags="o")
                return current
        raise RuntimeError(f"Positive Newton did not converge in {maxiter} iterations.")


class CheckedGaussianISAWPart(StockholderTailCheck, horton_part.GaussianISAWPart):
    """GISA with assigned-density diagnostics."""


class CheckedMBISWPart(StockholderTailCheck, horton_part.MBISWPart):
    """MBIS with assigned-density diagnostics for the current Slater shells."""
