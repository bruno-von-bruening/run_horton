"""Python interface for the optional OpenMP global LISA grid evaluator."""
import ctypes
from functools import lru_cache
from pathlib import Path
import sys
import warnings

import horton_part
import numpy as np
from pydantic import Field
from qcp_objects.objects.isa import Stockholder_Partitioning

_POPULATION_TOLERANCE = 1e-14


@lru_cache(maxsize=1)
def _load_library():
    # Share the package-local library handle between the derivative and SC entry points.
    path = Path(__file__).with_name("liblisa_grid.dll" if sys.platform == "win32" else "liblisa_grid.so")
    try:
        return ctypes.CDLL(str(path))
    except OSError:
        return None


@lru_cache(maxsize=1)
def _load_kernel():
    # Bind the grid objective and its requested derivatives.
    kernel = getattr(_load_library(), "lisa_grid_screened", None)
    if kernel is None:
        return None
    i, d, b = ctypes.c_int, ctypes.c_double, ctypes.c_bool
    floats = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    indices = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    mask = np.ctypeslib.ndpointer(np.bool_, flags="C_CONTIGUOUS")
    kernel.argtypes = [i,i,i,floats,floats,indices,floats,floats,floats,indices,indices,
                       floats,floats,mask,floats,floats,b,b,i,d,d,i,i,i,floats,
                       ctypes.POINTER(d),floats,floats,ctypes.POINTER(i)]
    kernel.restype = None
    return kernel


@lru_cache(maxsize=1)
def _load_sc_kernel():
    kernel = getattr(_load_library(), "lisa_sc_update_checked", None)
    if kernel is None:
        return None
    integer = ctypes.c_int
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    indices = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    kernel.argtypes = [integer, integer, integer, doubles, doubles, indices, doubles, doubles, doubles,
                       doubles, doubles, doubles, ctypes.c_double, integer, integer, integer, doubles, doubles]
    kernel.argtypes += [ctypes.POINTER(integer)]
    kernel.restype = None
    return kernel


def _vector(values, size, dtype=np.float64):
    # Validate C ABI lengths before exposing a contiguous buffer to Fortran.
    data = np.ascontiguousarray(values, dtype=dtype)
    if data.shape != (size,):
        raise ValueError(f"Expected a vector of length {size}, got {data.shape}")
    return data


@lru_cache(maxsize=2)
def _load_partition_kernel(*, moments=False):
    # Bind the point-by-site weights independently of the solver's derivative kernel.
    kernel = getattr(_load_library(), "lisa_aim_moments" if moments else "lisa_partition_weights", None)
    if kernel is not None:
        integer = ctypes.c_int
        floats = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        indices = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
        args = [integer, integer, integer, floats, floats, indices, floats, floats, floats, floats, integer]
        if moments:
            mask = np.ctypeslib.ndpointer(np.bool_, flags="C_CONTIGUOUS")
            kernel.argtypes = [*args, floats, floats, integer, integer, indices, floats, mask]
        else:
            kernel.argtypes = [*args, floats]
        kernel.restype = None
    return kernel


class FortranStockholderPartition(Stockholder_Partitioning):
    """Use the LISA radial kernel for analytic stockholder weights during export."""

    num_threads: int = Field(default=1, gt=0, exclude=True)

    def _native_parameters(self, points):
        # The HORTON export contains normalized, uncontracted radial primitives.
        shells = []
        counts = [0]
        for site in self.basis_expansions:
            if not site.coefficients:
                return None
            for orders, scales, norms, coeff in zip(site.exponent_orders, site.exponent_scales,
                                                    site.normalizations, site.coefficients, strict=True):
                if len(orders) != 1 or len(scales) != 1 or len(norms) != 1:
                    return None
                if scales[0] <= 0 or orders[0] <= 0 or coeff < -_POPULATION_TOLERANCE or norms[0] < 0:
                    return None
                # Round only the kernel input at the nonnegative fit boundary.
                shells.append((orders[0], scales[0], norms[0], max(coeff, 0.0)))
            counts.append(len(shells))

        if not shells or max(len(points), len(shells), self.num_sites) > np.iinfo(np.int32).max:
            return None
        parameters = np.ascontiguousarray(np.array(shells, dtype=np.float64).T)
        return (len(points), self.num_sites, len(shells), np.ascontiguousarray(points),
                np.ascontiguousarray(self.centers, dtype=np.float64), np.asarray(counts, dtype=np.int32),
                *parameters, min(self.num_threads, len(points)))

    def partition_weights(self, point):
        # Preserve the QCP single-point, batch and empty-input conventions.
        kernel = _load_partition_kernel()
        xyz = np.asarray(point, dtype=np.float64)
        single = xyz.shape == (3,)
        if single:
            xyz = xyz.reshape(1, 3)
        if kernel is None or xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
            return super().partition_weights(point)

        args = self._native_parameters(xyz)
        if args is None:
            return super().partition_weights(point)
        fractions = np.empty((len(xyz), self.num_sites))
        kernel(*args, fractions)

        # Apply the reference normalization where all radial functions underflowed.
        tails = ~np.any(fractions, axis=1)
        if tails.any():
            fractions[tails] = super().partition_weights(xyz[tails])
        return fractions[0] if single else fractions

    def _integrate_electronic_moments(self, points, weights, density, max_rank, convention):
        """Integrate validated arrays and flag any points needing reference tail weights."""
        kernel = _load_partition_kernel(moments=True)
        if kernel is None or not len(points):
            return None

        # Report the integration path once, before processing individual tiles.
        args = self._native_parameters(points)
        coefficients = [c for site in self.basis_expansions for c in (site.coefficients or [])]
        negative = [c for c in coefficients if c < 0]
        if negative:
            action = ("Using slower NumPy moment integration." if args is None else
                      "Rounding them to zero for Fortran moment integration.")
            warnings.warn(
                f"{len(negative)} of {len(coefficients)} fitted coefficients are negative "
                f"(most negative {min(negative):.6g}). {action}",
                RuntimeWarning, stacklevel=2,
            )
        if args is None:
            return None

        # Derive the exponent triples from the QCP ordering once for the whole grid.
        exponents = np.array([[label.count(axis) for axis in "xyz"]
                              for rank in range(max_rank + 1) for label in convention.labels(rank)], dtype=np.int32)
        moments = np.empty((self.num_sites, len(exponents)))
        tails = np.empty(len(points), dtype=np.bool_)
        kernel(*args, np.ascontiguousarray(density), np.ascontiguousarray(weights),
               max_rank, len(exponents), exponents, moments, tails)
        return moments, tails


class FortranGrid:
    @classmethod
    def for_partition(cls, part):
        # Tabulated and custom helpers can have their own definition of a primitive.
        if type(part.bs_helper) is not horton_part.ExpBasisFuncHelper or _load_kernel() is None:
            return None
        return cls(part)

    def __init__(self, part):
        # Normalizations come directly from HORTON, including custom primitive orders.
        helper = part.bs_helper
        self.centers = np.ascontiguousarray(part.coordinates, dtype=np.float64)
        self.points = np.ascontiguousarray(part.grid.points, dtype=np.float64)
        self.ng, self.na = len(self.points), len(self.centers)
        if self.points.shape != (self.ng,3) or self.centers.shape != (self.na,3):
            raise ValueError("Grid and atom coordinates must have three Cartesian components")
        self.weights = _vector(part.grid.weights, self.ng)
        counts = [helper.get_nshell(z) for z in part.numbers]
        self.nf = sum(counts)
        if max(self.ng,self.nf*(self.nf+1)//2) > np.iinfo(np.int32).max:
            raise OverflowError("Grid or pair count exceeds the native index range")
        self.ranges = _vector(np.r_[0, np.cumsum(counts)], self.na+1, np.int32)
        self.orders = _vector(np.concatenate([helper.get_order(z) for z in part.numbers]), self.nf)
        self.exponents = _vector(np.concatenate([helper.get_exponent(z) for z in part.numbers]), self.nf)
        origin = np.zeros(1)
        self.norms = _vector([helper.compute_proshell_dens(z,i,1.,origin)[0]
                              for z,n in zip(part.numbers,counts) for i in range(n)], self.nf)

        # Retain one immutable compressed lower triangle across all optimizer requests.
        screen = part._overlap_screen
        lower = np.tri(self.nf,dtype=bool) if screen is None else np.tril(screen.keep)
        self.rowptr = _vector(np.r_[0,np.cumsum(lower.sum(axis=1))], self.nf+1,np.int32)
        self.columns = np.asarray(lower.nonzero()[1],dtype=np.int32)
        self.block_size = min(part.solver_block_size, max(self.ng,1))
        self.workers = min(part.solver_workers, max(self.ng,1))
        self.cutoff = part.density_cutoff
        # Positive Newton needs Hessian scaling under arbitrary rescaling of its model.
        screen_tiles = part.overlap_screening_cutoff and not part._positive_objective
        self.amplitude_cutoff = self.cutoff if screen_tiles else 0.0
        self.empty = np.empty(0)
        self.empty_mask = np.empty(0,dtype=bool)
        self.kernel = _load_kernel()

    def _tile_size(self, size):
        # Keep the Fortran tile inside its outer block and in the native integer range.
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1:
            raise ValueError("tile_size must be a positive integer")
        return min(size, self.block_size)

    def sc_update(self, coefficients, density, tile_size, *, return_omitted=False):
        # Return the shell populations and the full old model for HORTON's entropy history.
        kernel = _load_sc_kernel()
        if kernel is None:
            return None
        tile = self._tile_size(tile_size)
        coeff = _vector(coefficients, self.nf)
        rho = _vector(density, self.ng)
        model = np.empty(self.ng)
        updated = np.zeros(self.nf)
        omitted = ctypes.c_int()
        if self.ng:
            kernel(self.ng, self.na, self.nf, self.points, self.centers, self.ranges, self.orders,
                   self.exponents, self.norms, rho, self.weights, coeff, self.cutoff, self.block_size,
                   tile, self.workers, model, updated, ctypes.byref(omitted))

        # Reject a non-finite model reported by the native kernel.
        if omitted.value < 0 or not np.isfinite(updated).all():
            raise FloatingPointError("Non-finite global SC model or populations")
        if return_omitted:
            return updated, model, omitted.value
        return updated, model

    def evaluate(self, order, tile_size, *, coefficients=None, model=None, density=None, active=None, positive=False):
        # Order -1 requests just the full model. Other orders consume exactly one model source.
        if order not in (-1,0,1,2) or (model is None) == (coefficients is None):
            raise ValueError("Invalid derivative order or model source")
        tile = self._tile_size(tile_size)
        coeff = self.empty if coefficients is None else _vector(coefficients,self.nf)
        trial = self.empty if model is None else _vector(model,self.ng)
        rho = self.empty if order == -1 else _vector(density,self.ng)
        mask = self.empty_mask if order == -1 else _vector(active,self.ng,np.bool_)
        promol = np.empty(self.ng) if order == -1 else self.empty
        gradient = np.zeros(self.nf) if order >= 1 else self.empty
        hessian = np.zeros((self.nf,self.nf)) if order == 2 else self.empty
        value, status = ctypes.c_double(), ctypes.c_int()

        # One call releases the GIL for the entire grid; OpenMP owns all block workers.
        if self.ng:
            self.kernel(self.ng,self.na,self.nf,self.points,self.centers,self.ranges,self.orders,self.exponents,
                        self.norms,self.rowptr,self.columns,rho,self.weights,mask,coeff,trial,model is not None,
                        positive,order,self.cutoff,self.amplitude_cutoff,self.block_size,tile,self.workers,
                        promol,ctypes.byref(value),gradient,hessian,ctypes.byref(status))
        if status.value:
            return None
        if order == -1:
            return promol
        if order == 0:
            return value.value
        return (value.value,gradient) if order == 1 else (value.value,gradient,hessian)
