import json
from hashlib import sha256
from pathlib import Path
from os.path import expandvars
from typing import Annotated, Literal

from qcp_density_operations.grid_settings import (
    BeckeRadial, ExponentialRadial, FixedAngular, GridParameters, MolecularGridSettings,
    MuraKnowlesRadial, PrunedAngular, TreutlerAhlrichsRadial,
)
from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

from qcp_global_utils.parser.parser import controller_model
from qcp_global_utils.pydantic.pydantic import myBaseModel
from qcp_global_utils.shell_processes.memory_scope import validate_memory_limit

from qcp_run_horton import __version__

from qcp_run_horton.methods import (
    CUSTOM_GLOBAL_SOLVERS, DEFAULT_LISA_SOLVER, DEFAULT_SOLVER_BLOCK_SIZE, GLOBAL_LISA_SOLVERS,
    partition_method, uses_blocked_solver,
)

from qcp_run_horton.util import generated_file_header

from . import file


DensityBlockSize = Annotated[int, Field(strict=True, gt=0)]
DEFAULT_MOMENT_DECIMALS = 8


class HardwareSettings(myBaseModel):
    """Hardware limits shared by the generated and direct calculation runners."""
    num_threads: Annotated[int, Field(strict=True, gt=0)] | None = Field(default=None, description="BLAS and OpenMP thread limit.")
    memory_limit: str | None = Field(default=None, description="Process-tree memory limit (e.g. 8G). Null leaves memory uncapped.")

    @field_validator("memory_limit", mode="before")
    @classmethod
    def normalize_memory_limit(cls, value):
        # Accept the same byte counts and binary suffixes as the shared runner.
        return None if value is None else validate_memory_limit(value)


class SolverSettings(myBaseModel):
    threshold: float = Field(default=1e-6, gt=0, allow_inf_nan=False, description="Partition convergence threshold.")
    maxiter: int = Field(default=1000, gt=0, strict=True, description="Maximum partition iterations.")


class KernelSettings(myBaseModel):
    density_block_size: DensityBlockSize | None = Field(
        default=None, description="Grid points per electron-density block. Omit or set to null for automatic sizing."
    )
    solver_block_size: Annotated[int, Field(strict=True, gt=0)] | None = Field(
        default=DEFAULT_SOLVER_BLOCK_SIZE,
        description="Grid points per global LISA basis block. For global-cvxopt_custom, set null for dense fitting.",
    )
    solver_tile_size: Annotated[int, Field(strict=True, gt=0)] = Field(
        default=512, description="Maximum grid points per OpenMP LISA integration tile within a solver block.")
    require_native: bool = Field(
        default=False, strict=True, description="Require the Fortran/OpenMP evaluator for blocked global LISA.")


class SCWarmupSettings(myBaseModel):
    kld_threshold: float = Field(default=0.05, gt=0., strict=True, allow_inf_nan=False,
                                 description="Absolute KLD decrease per completed SC update.")
    patience: int = Field(default=3, gt=0, strict=True,
                          description="Consecutive small KLD decreases before switching to CVXOPT.")


class WaveFunction(controller_model):
    wfn_file: file = Field(description="Wavefunction file containing the molecular density.")
    compute_hash: bool = Field(default=True, description=(
        "Report the FCHK content hash and hashing time in the results manifest."
    ))


class DensityInput(myBaseModel):
    wave_function: WaveFunction | None = Field(default=None, description="Source wavefunction, plain or compressed.")
    density_file: str | None = Field(default=None, description="Previously evaluated density and integration grid (NPZ).")
    keep_density: bool = Field(default=False,
                               description="Keep the generated density checkpoint after a successful job.")
    clean_if_failed: bool = Field(default=False, description="Remove the generated checkpoint if the job fails.")

    @field_validator("wave_function", mode="before")
    @classmethod
    def accept_path(cls, value):
        # A path can stand alone when the reporting options use their defaults.
        return {"wfn_file": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def check_sources(self):
        # Either source supplies enough information to partition a density.
        if self.wave_function is None and not self.density_file:
            raise ValueError("Provide density.wave_function or density.density_file")
        return self


class output_files(controller_model):
    results_file: str = Field(default="store_results.yml", description="Results manifest with settings, timings, and output paths.")
    horton_atomic_moments: bool = Field(default=False, description="Also evaluate and save HORTON atomic-grid charges and moments.")
    moments_file: str='moment.mom'
    mom_file_decimals: int = Field(
        default=DEFAULT_MOMENT_DECIMALS, strict=True, ge=0,
        description="Decimal places for ORIENT moments. Site coordinates use at least 10 decimal places.",
    )
    solution_file: str='results_supp/solution.yml'
    kld_history_file: str='results_supp/kld_history.yml'
    __example_values__={}

    @classmethod
    def example(cls, exclude=None, **kwargs):
        # Show the precision override only when the example requests it.
        if "mom_file_decimals" not in kwargs:
            exclude = [*(exclude or []), "mom_file_decimals"]
        return super().example(exclude=exclude, **kwargs)

# from pydantic._internal._model_construction import ModelMetaclass
# class controller_meta(ModelMetaclass):
#     def __init__(self, *args,**kwargs):
#         super().__init__(*args,**kwargs)

class horton_wpart_controller(controller_model):
    _yaml_document: CommentedMap | None = PrivateAttr(default=None)
    method: str = Field(description="Partitioning method (ISA, LISA, GISA, or MBIS).")
    basis: str|None = Field(default=None, description="Radial pro-atom basis for LISA or GISA.")
    density: DensityInput = Field(description="Density inputs and checkpoint retention.")
    grid: MolecularGridSettings = Field(default_factory=MolecularGridSettings, description="Molecular integration grid. Radial distances are in bohr.")
    hardware_setup: HardwareSettings = Field(default_factory=HardwareSettings, description="Resources for the calculation.")
    solver_settings: SolverSettings = Field(default_factory=SolverSettings)
    kernel_settings: KernelSettings = Field(default_factory=KernelSettings, description="Batch and tile sizes for density evaluation and partitioning.")
    sc_warmup: SCWarmupSettings | None = Field(default=None, description="SC handoff settings for global-sc-cvxopt_custom.")
    overlap_screening_cutoff: float = Field(
        default=1e-20, ge=0., le=1., allow_inf_nan=False,
        description="Normalized Gaussian overlap cutoff for global LISA Hessian pairs. Zero disables screening.")
    lmax: Literal[4, 5] | None = Field(default=5, description="Maximum atomic multipole rank. Set null to skip moments.")
    output: output_files = Field(default=output_files(), description="Filenames for calculation outputs.")
    
    solver: str | None = None

    @field_validator("method")
    @classmethod
    def validate_method(cls, value):
        return partition_method(value)

    @model_validator(mode="after")
    def resolve_solver(self):
        # Warm-start settings control the transition between the two global solvers.
        if self.sc_warmup is not None and self.solver != "global-sc-cvxopt_custom":
            raise ValueError("sc_warmup requires solver global-sc-cvxopt_custom")
        if self.solver == "global-sc-cvxopt_custom" and self.sc_warmup is None:
            self.sc_warmup = SCWarmupSettings()

        # Other solvers keep their own defaults when the input omits the block size.
        if self.solver != "global-cvxopt_custom" and "solver_block_size" not in self.kernel_settings.model_fields_set:
            self.kernel_settings = self.kernel_settings.model_copy(update={"solver_block_size": None})

        # Only these global solvers support streaming the basis and its derivatives.
        if self.kernel_settings.solver_block_size is not None and (self.method != "LISA" or self.solver not in CUSTOM_GLOBAL_SOLVERS):
            raise ValueError("solver_block_size requires a global LISA solver")
        if self.kernel_settings.require_native and (
            self.method != "LISA" or not uses_blocked_solver(self.solver, self.kernel_settings.solver_block_size)
        ):
            raise ValueError("require_native requires a blocked custom global LISA solver")

        # Plain ISA updates radial densities directly on each atom's grid.
        if self.method == "ISA":
            if self.basis is not None or self.solver is not None:
                raise ValueError("Plain ISA requires basis and solver to be omitted or null")
            return self

        # Select the fitting solver for the requested partitioning method.
        if self.method != "LISA" and (self.solver in GLOBAL_LISA_SOLVERS or self.solver == "cvxopt-rescaled"):
            raise ValueError(f"The {self.solver} solver requires method LISA")
        if self.solver and self.solver.startswith("global-") and self.solver not in GLOBAL_LISA_SOLVERS:
            raise ValueError(f"Unknown global LISA solver {self.solver!r}. Choose from {', '.join(GLOBAL_LISA_SOLVERS)}.")
        if self.solver is None:
            self.solver = {"LISA": DEFAULT_LISA_SOLVER, "GISA": "quadprog", "MBIS": "sc"}[self.method]
        return self

    #__example_values__={}
    def __init__(self, *args,**kwargs):
        # Keep the YAML comment tree alongside the validated controller values.
        source = args[0] if args else kwargs.get("input")
        # Let the shared parser retain the source directory for positional YAML paths.
        if len(args) == 1 and isinstance(args[0], (str, Path)) and "input" not in kwargs:
            kwargs["input"] = str(args[0])
            args = ()
        super().__init__(*args,**kwargs)
        if isinstance(source, (str, Path)):
            path = Path(expandvars(str(source)))
            if path.suffix.lower() in (".yaml", ".yml"):
                self._yaml_document = YAML().load(path)

    @classmethod
    def example(cls, exclude=None, **kwargs):
        # Give new examples a partition method and an editable wavefunction path.
        kwargs.setdefault("method", "LISA")
        kwargs.setdefault("density", {"wave_function": WaveFunction.example()})
        return super().example(exclude=exclude, **kwargs)

    def results_metadata(self):
        # Hash the validated options, including defaults, in a stable order.
        options = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return {
            "hash_of_config_file": sha256(options.encode("utf-8")).hexdigest(),
            "qcp_run_horton_version": __version__,
        }

    def write(self, output_file=None):
        # Update nested mappings in place so comments stay on their original keys.
        def update(document, values, model):
            for key in document.keys() - values.keys():
                del document[key]
            for key, value in values.items():
                field_value = getattr(model, key) if model is not None else None
                if isinstance(value, dict):
                    if not isinstance(document.get(key), CommentedMap):
                        document[key] = CommentedMap()
                    update(document[key], value, field_value if isinstance(field_value, BaseModel) else None)
                else:
                    document[key] = value
                if model is not None:
                    description = type(model).model_fields[key].description
                    if description and not any(document.ca.items.get(key, [])):
                        document.yaml_add_eol_comment(description, key=key, column=24)

        # Add model defaults to the annotated document.
        writer = YAML()
        writer.indent(mapping=4, sequence=4, offset=2)
        destination = output_file or f"{type(self).__name__}.yml"
        document = self._yaml_document
        if document is None:
            document = CommentedMap()
            document.yaml_set_start_comment(generated_file_header(destination))
        values = self.model_dump()

        # Only expose Becke radii when the controller supplies an override.
        if self.grid.becke_radii is None:
            del values["grid"]["becke_radii"]
        if "mom_file_decimals" not in self.output.model_fields_set:
            del values["output"]["mom_file_decimals"]

        # Leave the block size open when editing a template for a different solver.
        if self.solver not in CUSTOM_GLOBAL_SOLVERS:
            del values["kernel_settings"]["solver_block_size"]

        update(document, values, self)

        writer.dump(document, Path(destination))
        return destination

    @classmethod
    def write_example(cls, output_file=None, **kwargs):
        # Validate the example with any explicit settings before writing it.
        return cls(**cls.example(**kwargs)).write(output_file)

        
