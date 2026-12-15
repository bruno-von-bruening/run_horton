from typing import Annotated, Literal

from grid import BeckeRTransform, BeckeWeights, ExpRTransform, GaussChebyshev, MolGrid, UniformInteger
from grid.angular import LEBEDEV_NPOINTS
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from qcp_global_utils.parser.parser import controller_model
from qcp_global_utils.shell_processes.memory_scope import validate_memory_limit

from qcp_run_horton.methods import partition_method

from . import file


RadialPointCount = Annotated[int, Field(ge=2)]
DEFAULT_ANGULAR_PRESET = "ultrafine"


class GridParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class RadialGrid(GridParameters):
    scheme: str
    points: RadialPointCount


class ExponentialRadial(RadialGrid):
    scheme: Literal["exponential"] = "exponential"
    points: RadialPointCount = 200
    rmin: float = Field(default=0.0005, gt=0)
    rmax: float = Field(default=20.0, gt=0)

    @model_validator(mode="after")
    def check_bounds(self):
        # Exponential shells advance outward from the first point.
        if self.rmax <= self.rmin:
            raise ValueError("rmax must exceed rmin")
        return self

    def build(self):
        # Map uniform integer nodes onto exponentially spaced radii.
        return ExpRTransform(self.rmin, self.rmax, self.points - 1).transform_1d_grid(
            UniformInteger(self.points)
        )


class BeckeRadial(RadialGrid):
    scheme: Literal["becke"] = "becke"
    points: RadialPointCount = 150
    rmin: float = Field(default=1e-4, ge=0)
    scale: float = Field(default=1.5, gt=0)

    def build(self):
        # Use the upstream part-gen Gauss–Chebyshev quadrature.
        return BeckeRTransform(self.rmin, self.scale).transform_1d_grid(GaussChebyshev(self.points))


class AngularGrid(GridParameters):
    scheme: str


class PrunedAngular(AngularGrid):
    scheme: Literal["pruned"] = "pruned"
    preset: Literal[
        "coarse", "medium", "fine", "veryfine", "ultrafine",
        "sg_0", "sg_1", "sg_2", "sg_3", "g1", "g2", "g3", "g4", "g5", "g6", "g7",
    ] = DEFAULT_ANGULAR_PRESET


class FixedAngular(AngularGrid):
    scheme: Literal["fixed"] = "fixed"
    points: int = 194

    @field_validator("points")
    @classmethod
    def check_lebedev_size(cls, value):
        # Reject counts that qc-grid would round up to another rule.
        if value not in LEBEDEV_NPOINTS:
            raise ValueError(f"Unsupported Lebedev angular point count: {value}")
        return value


class MolecularGrid(GridParameters):
    radial: Annotated[ExponentialRadial | BeckeRadial, Field(discriminator="scheme")] = Field(
        default_factory=ExponentialRadial
    )
    angular: Annotated[PrunedAngular | FixedAngular, Field(discriminator="scheme")] = Field(
        default_factory=PrunedAngular
    )
    becke_radii: dict[int, Annotated[float, Field(gt=0)]] | None = None

    def build(self, mol):
        # Keep Becke weighting and angular orientation common across comparisons.
        weights = BeckeWeights(order=3, radii=self.becke_radii)
        options = dict(rgrid=self.radial.build(), aim_weights=weights, rotate=0, store=True)
        if isinstance(self.angular, FixedAngular):
            return MolGrid.from_size(mol.atnums, mol.atcoords, size=self.angular.points, **options)
        return MolGrid.from_preset(mol.atnums, mol.atcoords, preset=self.angular.preset, **options)


class output_files(controller_model):
    moments_file: str='moment.mom'
    solution_file: str='solution.yml'
    kld_history_file: str='kld_history.yml'
    __example_values__={}
    # def check existance

class SolverSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    threshold: float = Field(default=1e-6, gt=0, allow_inf_nan=False, description="Partition convergence threshold.")
    maxiter: int = Field(default=1000, gt=0, strict=True, description="Maximum partition iterations.")


class HardwareSettings(BaseModel):
    """Hardware limits shared by the generated and direct calculation runners."""
    model_config = ConfigDict(extra="forbid")
    num_threads: Annotated[int, Field(strict=True, gt=0)] | None = Field(default=None, description="BLAS and OpenMP thread limit.")
    memory_limit: str | None = Field(default=None, description="Process-tree memory limit (e.g. 8G). Null leaves memory uncapped.")

    @field_validator("memory_limit", mode="before")
    @classmethod
    def normalize_memory_limit(cls, value):
        # Accept the same byte counts and binary suffixes as the shared runner.
        return None if value is None else validate_memory_limit(value)


class horton_wpart_controller(controller_model):
    method: str
    basis: str|None =None
    wfn_file: file
    grid: MolecularGrid = MolecularGrid()
    hardware_setup: HardwareSettings = Field(default_factory=HardwareSettings)
    lmax: Literal[4, 5] = 4
    solver_settings: SolverSettings = Field(default_factory=SolverSettings)
    density_block_size: Annotated[int, Field(strict=True, gt=0)] | None = None
    output: output_files = output_files()
    
    solver: str | None = None

    @field_validator("method")
    @classmethod
    def validate_method(cls, value):
        return partition_method(value)

    @model_validator(mode="after")
    def resolve_solver(self):
        # Select the fitting solver for the requested partitioning method.
        if self.solver is None:
            self.solver = "quadprog" if self.method == "GISA" else "sc"
        return self

    __defaults__=dict(
        method='LISA',
    )
    #__example_values__={}
    def __init__(self, *args,**kwargs):
        kwargs.pop("print_basis", None)
        super().__init__(*args,**kwargs)

        
