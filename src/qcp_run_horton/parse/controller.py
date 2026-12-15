from pathlib import Path
from typing import Annotated, Literal

import yaml
from qcp_density_operations.grid_settings import (
    BeckeRadial, ExponentialRadial, FixedAngular, GridParameters, MolecularGridSettings,
    MuraKnowlesRadial, PrunedAngular, TreutlerAhlrichsRadial,
)
from pydantic import Field, field_validator, model_validator

from qcp_global_utils.parser.parser import controller_model
from qcp_global_utils.pydantic.pydantic import myBaseModel
from qcp_global_utils.shell_processes.memory_scope import validate_memory_limit

from qcp_run_horton.methods import partition_method

from qcp_run_horton.util import generated_file_header

from . import file


DEFAULT_MOMENT_DECIMALS = 8


class output_files(controller_model):
    results_file: str = "store_results.yml"
    mom_file_decimals: int = Field(default=DEFAULT_MOMENT_DECIMALS, strict=True, ge=0)
    moments_file: str='moment.mom'
    solution_file: str='solution.yml'
    kld_history_file: str='kld_history.yml'
    __example_values__={}
    # def check existance

class SolverSettings(myBaseModel):
    threshold: float = Field(default=1e-6, gt=0, allow_inf_nan=False, description="Partition convergence threshold.")
    maxiter: int = Field(default=1000, gt=0, strict=True, description="Maximum partition iterations.")


class HardwareSettings(myBaseModel):
    """Hardware limits shared by the generated and direct calculation runners."""
    num_threads: Annotated[int, Field(strict=True, gt=0)] | None = Field(default=None, description="BLAS and OpenMP thread limit.")
    memory_limit: str | None = Field(default=None, description="Process-tree memory limit (e.g. 8G). Null leaves memory uncapped.")

    @field_validator("memory_limit", mode="before")
    @classmethod
    def normalize_memory_limit(cls, value):
        # Accept the same byte counts and binary suffixes as the shared runner.
        return None if value is None else validate_memory_limit(value)


class KernelSettings(myBaseModel):
    density_block_size: Annotated[int, Field(strict=True, gt=0)] | None = Field(
        default=None, description="Points per density batch. Null selects the provider's timing-based default.")


class WaveFunction(myBaseModel):
    wfn_file: str


class DensityInput(myBaseModel):
    wave_function: WaveFunction
    density_file: str | None = None
    keep_density: bool = Field(default=False, description="Keep the generated density checkpoint after a successful job.")

    @field_validator("wave_function", mode="before")
    @classmethod
    def accept_filename(cls, value):
        return {"wfn_file": value} if isinstance(value, str) else value


class horton_wpart_controller(controller_model):
    method: str
    basis: str|None =None
    density: DensityInput
    grid: MolecularGridSettings = Field(default_factory=MolecularGridSettings)
    hardware_setup: HardwareSettings = Field(default_factory=HardwareSettings)
    lmax: Literal[4, 5] = 4
    solver_settings: SolverSettings = Field(default_factory=SolverSettings)
    kernel_settings: KernelSettings = Field(default_factory=KernelSettings)
    output: output_files = output_files()
    
    solver: str | None = None

    @property
    def wfn_file(self):
        return self.density.wave_function.wfn_file

    @model_validator(mode="before")
    @classmethod
    def accept_legacy_wavefunction(cls, values):
        # Older controllers specify the FCHK at the top level.
        if isinstance(values, dict) and "wfn_file" in values:
            values = values.copy()
            if "density" in values:
                raise ValueError("Supply the wavefunction only once under density.wave_function")
            values["density"] = {"wave_function": values.pop("wfn_file")}
        return values

    def write_example(self, output_file=None):
        """Write the editable YAML controller with its generation metadata."""
        destination = Path(output_file or f"{type(self).__name__}_example.yml")
        with destination.open("w", encoding="utf-8") as stream:
            print(generated_file_header(destination), file=stream)
            yaml.safe_dump(self.model_dump(), stream, sort_keys=False)
        return str(destination)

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
        # Let the shared parser retain the source directory for positional YAML paths.
        if len(args) == 1 and isinstance(args[0], (str, Path)) and "input" not in kwargs:
            kwargs["input"] = str(args[0])
            args = ()
        super().__init__(*args,**kwargs)

        
