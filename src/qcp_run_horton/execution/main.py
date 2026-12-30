
from . import *
from qcp_run_horton.parse.controller import horton_wpart_controller

from pathlib import Path
from types import EllipsisType

from .run_horton import _prepare_job, run_horton
from .function_for_import_in_script import timed_section




def write_example_file(*, method=None, basis=None, wfn_file=None, **overrides):
    """Write an editable controller YAML and return its path."""
    # Let the controller supply defaults for settings the caller omitted.
    if method is not None:
        overrides["method"] = method
    if basis is not None:
        overrides["basis"] = basis
    if wfn_file is not None:
        overrides["density"] = {"wave_function": {"wfn_file": wfn_file}}

    # Validate and write the example before reporting its location.
    with timed_section("Writing example input"):
        path = horton_wpart_controller.write_example(**overrides)
    print(f"Wrote input file to {path}")
    return path


def main(
        inp_fi:file|None=None, 
        method:str|None=None, 
        basis:str|None=None, 
        wfn_file:file|None=None, 
        execute:bool=True,
        lmax: int | None | EllipsisType = ...,
        script_tobegenerated: str | None = None,
        density_block_size: int | None = None,
):
    """Prepare the input and log calculations in their working directory."""
    # Only a new example takes settings from the caller.
    settings = dict(method=method, basis=basis, wfn_file=wfn_file)
    if density_block_size is not None:
        settings["kernel_settings"] = {"density_block_size": density_block_size}
    supplied = {key: value for key, value in settings.items() if value is not None}
    # Omission uses the controller default, while an explicit None requests weights only.
    if lmax is not ...:
        supplied["lmax"] = lmax
    if inp_fi is not None and supplied:
        raise ValueError(f"Set {', '.join(supplied)} in the controller YAML")

    if inp_fi is None:
        inp_fi = write_example_file(**supplied)
        if not execute and not script_tobegenerated:
            return None

    if execute:
        return run_horton(inp_fi, script_name=script_tobegenerated)
    else:
        _, script, _ = _prepare_job(inp_fi, script_tobegenerated)
        return script
