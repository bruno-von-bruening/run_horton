
from . import *
from qcp_run_horton.methods import DEFAULT_LISA_SOLVER, partition_method
from qcp_run_horton.parse.controller import horton_wpart_controller

from qcp_run_horton.parse.parser import read_horton_wpart_file

from pathlib import Path

from .run_horton import _prepare_job, run_horton
from .function_for_import_in_script import timed_section




@val_call
def input_file_parser(inp_fi:file, printout=False):
    if inp_fi.lower().endswith(('.yml', '.yaml')):
        with open(inp_fi, 'r') as rd:
            content=yaml.safe_load(rd)
            dic=horton_wpart_controller(content).model_dump()
    else:
        reader=read_horton_wpart_file(inp_fi, printout=printout)
        dic=reader.value_dict
        dic.update({'out_name':reader.out_name})
        dic_keys=list(dic.keys())
        keys=[]
        for key in keys:
            key=key.upper()
            if not key in dic_keys:
                raise Exception(f"Could not find entry for {key}, available keys are {dic_keys}")
    return dic
def setup_partitioning(inp_dic):
    """ Setup calculation, generate supplementary tags and objects """
    method=partition_method(inp_dic['METHOD'])
    if method == "ISA":
        # Plain ISA constructs its pro-atoms on radial grids.
        return {"solver": None, "basis": None, "method": method}

    basis_type=inp_dic['BASIS']
    if method in ['LISA']:
        ### Setup
        if type(basis_type)==type(None):
            basis=None
        elif isinstance(basis_type, str):
            from qcp_run_horton.basis.load_basis import load_basis
            basis=load_basis(basis_tag=basis_type)
        else:
            raise Exception(f"Invalid type for basis: {type(basis_type)}\n{basis_type}")
        solver=DEFAULT_LISA_SOLVER
    elif method == "MBIS":
        solver='MBIS'
        basis=None
    else:
        solver = "quadprog"
        basis = None
    if type(basis)==type(None):
        basis_key='GISA'
    else:
        basis_key=basis
    print(f"Using basis of type: {basis_key}")
    return {'solver':solver, 'basis':basis, 'method':method}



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
        lmax: int | None = None,
        script_tobegenerated: str | None = None,
        density_block_size: int | None = None,
):
    """Prepare the input and log calculations in their working directory."""
    # Only a new example takes settings from the caller.
    settings = dict(method=method, basis=basis, wfn_file=wfn_file, lmax=lmax)
    if density_block_size is not None:
        settings["kernel_settings"] = {"density_block_size": density_block_size}
    supplied = {key: value for key, value in settings.items() if value is not None}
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
