from pathlib import Path
from typing import Annotated, Literal

import yaml
from qcp_density_operations.grid_settings import (
    BeckeRadial, ExponentialRadial, FixedAngular, GridParameters, MolecularGridSettings,
    MuraKnowlesRadial, PrunedAngular, TreutlerAhlrichsRadial,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from qcp_global_utils.parser.parser import controller_model
from qcp_global_utils.shell_processes.memory_scope import validate_memory_limit

from qcp_run_horton.methods import partition_method

from qcp_run_horton.util import generated_file_header

from . import file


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
    grid: MolecularGridSettings = Field(default_factory=MolecularGridSettings)
    hardware_setup: HardwareSettings = Field(default_factory=HardwareSettings)
    lmax: Literal[4, 5] = 4
    solver_settings: SolverSettings = Field(default_factory=SolverSettings)
    density_block_size: Annotated[int, Field(strict=True, gt=0)] | None = None
    output: output_files = output_files()
    
    solver: str | None = None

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
        super().__init__(*args,**kwargs)

        
