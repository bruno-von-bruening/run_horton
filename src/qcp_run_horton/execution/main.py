from . import *
from qcp_run_horton.methods import partition_method
from qcp_run_horton.parse.controller import horton_wpart_controller

from qcp_run_horton.parse.parser import read_horton_wpart_file

from qcp_run_horton.execution.run_horton import run_horton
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
        solver='sc'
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

def write_example_file(*, method=None, basis=None, wfn_file=None, lmax=None):
    """Write the editable YAML controller and return its filename."""
    options = {"method": method or "LISA"}
    if basis is not None:
        options["basis"] = basis
    if lmax is not None:
        options["lmax"] = lmax
    options["density"] = {"wave_function": {"wfn_file": wfn_file or "input.fchk"}}
    controller = horton_wpart_controller(**horton_wpart_controller.example(**options))
    return controller.write_example("horton_wpart_controller.yml")


def main(
        inp_fi:file|None=None, 
        method:str|None=None, 
        basis:str|None=None, 
        wfn_file:file|None=None, 
        execute:bool=True,
        lmax: int | None = None,
        script_tobegenerated: str | None = None,
):
    """Generate an example, prepare a standalone job, or execute the controller."""
    if inp_fi is None:
        inp_fi = write_example_file(method=method, basis=basis, wfn_file=wfn_file, lmax=lmax)
        if not execute:
            return inp_fi
    elif any(value is not None for value in (method, basis, wfn_file, lmax)):
        raise ValueError("Set calculation options in the controller YAML")

    controller = horton_wpart_controller(str(inp_fi))

    # Resolve input paths relative to the controller while keeping its saved YAML portable.
    from pathlib import Path
    directory = Path(inp_fi).resolve().parent
    controller.density.wave_function.wfn_file = str(directory / controller.wfn_file)
    if controller.density.density_file:
        controller.density.density_file = str(directory / controller.density.density_file)

    if script_tobegenerated is not None:
        from .generate_script import prepare_script
        script, generated_density = prepare_script(controller, script_tobegenerated, input_directory=directory)
        if execute:
            import subprocess
            import sys
            from .postprocess import postprocess

            subprocess.run([sys.executable, str(script)], check=True)
            postprocess(controller, generated_density=generated_density)
        return

    # Dispatch the validated controller to the calculation runner.
    if execute:
        run_horton(controller)
