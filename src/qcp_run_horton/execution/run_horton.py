from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from threadpoolctl import threadpool_limits

import numpy as np
import os, sys , glob, re, json 

#; sys.path.insert(1,'/home/bruno/opt/lisa_cheng_test/docs/notebooks')
#from setup import prepare_argument_dict, prepare_grid_and_dens, print_results
from horton_part import BasisFuncHelper, GaussianISAWPart, LinearISAWPart, MBISWPart
import pickle 

import horton_part.core.basis as horton_basis
from qcp_density_operations.density_eval import DensityEvaluator
from qcp_density_operations.grid_settings import MolecularGridSettings
from iodata import load_one
from pydantic import FilePath
from scipy.special import gamma # for some HORTON style equation
import yaml

from .util import process_mp2_and_cc_file, stamp

from qcp_run_horton.util.import_helper import molecular_radial_basis, radial_atomic_basis
from qcp_run_horton.methods import partition_method
from qcp_run_horton.parse.controller import SolverSettings, horton_wpart_controller

from qcp_global_utils.encoding_and_conversion.encoding import nuclear_charge_to_element_symbol, element_symbol_to_nuclear_charge, get_nshells_for_nuclear_charge
from qcp_global_utils.environment import val_call

# setups
#
@val_call
def prepare_grid_and_dens(
    filename: FilePath,
    grid_settings: MolecularGridSettings | None = None,
    block_size: int = 10000,
):
    """Prepare molecular grid and density."""
    # Read the wavefunction from the validated path.
    mol = load_one(str(filename))

    # Specify the integration grid
    grid = (grid_settings or MolecularGridSettings()).build(mol)

    # Prefer the correlated spin-summed matrix when evaluating the density on this grid.
    for key in ("post_scf_ao", "post_scf", "scf"):
        if key in mol.one_rdms:
            evaluator = DensityEvaluator(mol, density_matrix=mol.one_rdms[key])
            break
    else:
        raise ValueError("The wavefunction contains no spin-summed density matrix")
    # Reuse the prepared evaluator while bounding the GBasis point batch.
    if block_size < 1:
        raise ValueError("Density block size must be positive")
    rho = np.empty(grid.size)
    for start in range(0, grid.size, block_size):
        batch = slice(start, start + block_size)
        rho[batch] = evaluator.evaluate(grid.points[batch])
    nelec = grid.integrate(rho)
    print(f"The number of electrons: {nelec}")
    print(f"Coordinates of the atoms \n {mol.atcoords}")
    print(f"Atomic numbers of the atom \n {mol.atnums}")
    return mol, grid, rho
#
def prepare_argument_dict(mol, grid, rho, lmax=4, solver_settings=None):
    """Prepare basic input arguments for all AIM methods."""
    limits = solver_settings or SolverSettings()
    kwargs = {
        "coordinates": mol.atcoords,
        "numbers": mol.atnums,
        "pseudo_numbers": mol.atnums,
        "grid": grid,
        "moldens": rho,
        "lmax": lmax,
        "maxiter": limits.maxiter,
        "threshold": limits.threshold,
    }
    return kwargs

# Readers
#
#

### SAVING
def save_histories(partition, output_file=None):
    """ Saves KLD values during iterations into file """
    # Default name of output file
    if type(output_file)==type(None):
        output_file='history_entropies.dat'
    
    # Save history of KLD
    history_entropies=partition.history_entropies
    with open(output_file,'w') as wr:
        if Path(output_file).suffix.lower() in (".yml", ".yaml"):
            yaml.safe_dump([float(x) for x in history_entropies], wr)
            return output_file
        wr.write(f"# KLD values | {stamp(__file__)}\n")
        wr.writelines( [ f"{x:.12f}\n" for x in history_entropies] )
    return output_file
#
def save_solution(partition, output_file=None):
    """ Saves shape functions """
    # Default name of output file
    if type(output_file)==type(None):
        output_file='solution.yml'

    # Get the required objects
    coefficient_raw= partition.history_propars[-1]
    coordinates=partition.coordinates
    atomic_numbers=partition.numbers

    if isinstance(partition, MBISWPart): pass
    elif isinstance(partition, GaussianISAWPart):
        basis=print_basis(partition.bs_helper, format='json')
    else: raise Exception()

    def get_lisa_func_info( basis, atomic_numbers, coefficient_list ):
        cur_index=0
        exponent_list, coefficients_list, normalization_list, orders_list = [ [] for i in range(4) ]
        for i,z in enumerate(atomic_numbers):
            local_exponents=basis.exponents[z]
            local_orders=basis.orders[z]
            
            new_index=cur_index+len(local_exponents)
            local_coeff=coefficient_list[cur_index:new_index]
            cur_index=new_index

            local_normalization=[]
            for i,alpha in enumerate(local_exponents):
                order=local_orders[i]
                # see /opt/miniconda3/envs/LISA_wpart/lib/python3.10/site-packages/horton_part/core/basis.py:l.137
                normalization=order*alpha**(3/order) / ( 4*np.pi* gamma(3 / order) )
                local_normalization.append(normalization)
            orders_list.append(local_orders)
            exponent_list.append(local_exponents)
            coefficients_list.append(local_coeff)
            normalization_list.append(local_normalization)
        # Sanity check
        assert len(coefficient_list)==cur_index, \
                f"Length of coefficients and basis does not work out: \'{len(coefficient_list)}\' \'{cur_index}\'"
        return exponent_list, orders_list, coefficients_list, normalization_list 
    def get_mbis_func_info(atomic_numbers, coefficient_list ):
        cur_index=0
        exponent_list, orders_list, coefficients_list, normalization_list = [ [] for i in range(4) ]
        coefficients, exponents = [ coefficient_list[i::2] for i in [0,1] ]

        for Z in atomic_numbers:
            nshell=get_nshells_for_nuclear_charge(Z)
            new_index=cur_index+nshell

            exponent_list+=[ exponents[cur_index:new_index].tolist() ]
            coefficients_list+=[ coefficients[cur_index:new_index].tolist() ]
            orders_list+=[ [1 for x in range(new_index-cur_index) ] ]
            local_normalization=[]
            for i,alpha in enumerate(exponent_list[-1]):
                order=1
                # see /opt/miniconda3/envs/LISA_wpart/lib/python3.10/site-packages/horton_part/core/basis.py:l.137
                normalization=order*alpha**(3/order) / ( 4*np.pi* gamma(3 / order) )
                local_normalization.append(normalization)
            normalization_list+=[ local_normalization ]

            cur_index=new_index

        return exponent_list, orders_list, coefficients_list, normalization_list 

        # Create atom
    if isinstance(partition, MBISWPart):
        exponent_list, orders_list, coefficient_list, normalization_list = get_mbis_func_info( atomic_numbers, coefficient_raw)
    elif isinstance(partition, GaussianISAWPart):
        exponent_list, orders_list, coefficient_list, normalization_list = get_lisa_func_info( basis, atomic_numbers, coefficient_raw)
    else:
        raise Exception()

    ### Save the solution
    #-- Get in the object style
    #   First get dict and lists
    coordinates=coordinates
    shape_functions, atom_types=[ [] for i in range(2) ]
    for i,z in enumerate(atomic_numbers):
        atom_type=nuclear_charge_to_element_symbol(z)
        at={
            'exponent_scales': [ [x] for x in exponent_list[i] ],
            'exponent_orders': [ [x] for x in orders_list[i] ],
            'normalizations':  [ [x] for x in normalization_list[i]],
            'coefficients':    coefficient_list[i],
        }

        rad_bas=radial_atomic_basis(**at)
        shape_functions.append(rad_bas)
        atom_types.append(atom_type)
    dic={
        'basis_expansions':shape_functions,
        'centers':coordinates,
        'atom_types':atom_types,
    }
    sol=molecular_radial_basis(**dic)
    with open(output_file, 'w') as wr:
        if Path(output_file).suffix.lower() == '.json':
            json.dump(sol.model_dump(mode='json'), wr)
        else:
            yaml.safe_dump(sol.model_dump(mode='json'), wr, sort_keys=False)
    #output_file=sol.to_json(output_file=output_file)
    return output_file
#
def print_basis(basis, format='CamCASP'):
    """ Print the basis to an output file (in CamCASP format) """
    # Get the important data
    #if type(basis) in [ horton_basis.BasisFuncHelper , horton_basis.ExpBasisFuncHelper ]:
    try:
        exponents=basis.exponents
    except Exception as ex:
        raise Exception(f"Unkown type: {type(basis)}")
    # Define atom names and check if mapping works
    for key in exponents.keys():
        try:
            nuclear_charge_to_element_symbol(key)
        except:
            raise Exception(f"What to do with Z=\'{key}\'")\


    # Output the exponents
    if format=='CamCASP':
        # Generate a file dir_name/at_ty for all atom types in the dictionary
        dir_name='Cheng_LISA'
        if os.path.isdir(dir_name):
            print(f"Path {os.path.realpath(dir_name)} already existed")
        else:
            os.mkdir(dir_name)
        from datetime import datetime
        for key in exponents.keys():
            at_ty=nuclear_charge_to_element_symbol(key)
            file_name=os.path.join(dir_name, at_ty)


            # Get the header
            lines=[f"! CamCASP : ISA/{file_name} : {at_ty}" ]
            date=datetime.today().strftime('%Y-%m-%d')
            lines.append(f"! B.V. von Bruening extracted from the L-ISA implementation, {date}")
            lines.append('!')

            # Print the s-type functions
            lead_line=4*' '+f"1 s"
            for exp in exponents[key]:
                line=' '*4+f"{exp:.1f}       1.0"
                lines+=[lead_line, line ]

            # Print
            with open(file_name, 'w') as wr:
                wr.writelines([ l+"\n" for l in lines])
            print(f"File written to {os.path.realpath(file_name)}")
    elif format=='json':
        return basis
#
def _write_rank_five_moments(filename, numbers, coordinates, moments, method):
    """Write complete ORIENT site blocks beyond the qcp_objects rank-four limit."""
    # HORTON stores each rank in Stone order (m=0, 1c, 1s, ..., lc, ls).
    if moments.shape != (len(numbers), 36):
        raise ValueError("Expected 36 spherical moments per site through rank five")

    # Write one row per rank, with coordinates and moments in atomic units.
    counts = {}
    with open(filename, "w", encoding="utf-8") as stream:
        stream.write(f"! {method} atomic multipoles in Stone order, coordinates and moments in atomic units\n\n")
        for number, xyz, site in zip(numbers, coordinates, moments):
            symbol = nuclear_charge_to_element_symbol(number)
            counts[symbol] = counts.get(symbol, 0) + 1
            position = " ".join(f"{value:14.8f}" for value in xyz)
            stream.write(f"{symbol}{counts[symbol]:03d} {position}   Type {symbol}  Rank 5\n")
            for rank in range(6):
                values = site[rank ** 2:(rank + 1) ** 2]
                stream.write(" ".join(f"{value:10.6f}" for value in values) + "\n")
            stream.write("\n")


def save_moments(wpart, output_nam=None, method=None):
    nuclear_charges=wpart.numbers
    coordinates=wpart.coordinates

    thres=1.e-16
    if any([np.abs(i%1)>1.e-16 for i in nuclear_charges]):
        raise Exception(f"Core charges not integers (thres: {thres}): {mol.atcorenums}")
    else:
        nuclear_charges=[ int(i) for i in nuclear_charges ]

    if type(method)==type(None):
        raise Exception(f"Provide method for naming!")
    if output_nam==None:
        output_nam=f"{method}_moments.mom"
    np.savetxt(f"{method}_charges.txt", wpart['charges'])
    np.savetxt(f"{method}_moments.txt", wpart['cartesian_multipoles'])

    from qcp_objects.objects.properties import custom_mtp_mom_file

    if wpart.lmax == 5:
        _write_rank_five_moments(output_nam, nuclear_charges, coordinates, wpart['pure_multipoles'], method)
    else:
        custom_mtp_mom_file(output_nam,nuclear_charges,wpart['pure_multipoles'],coords=coordinates, type=method)
    return output_nam
#
def save_part(wpart, cntrl:horton_wpart_controller, save_objs='all'):
    # Write the result to a file
    method=cntrl.method
    mom_nam=cntrl.output.moments_file
    his_nam=cntrl.output.kld_history_file
    sol_nam=cntrl.output.solution_file
    #pickle.dump(wpart, open('partition_dump.pkl','wb'))


    # Save information
    result_di={'files':{}, 'num_threads': cntrl.hardware_setup.num_threads}
    if isinstance(save_objs, list):
        raise Exception()
    elif isinstance(save_objs, str):
        if save_objs=='all':
            mom_file=save_moments(wpart, output_nam=mom_nam, method=method)
            his_file=save_histories(wpart, output_file=his_nam)
            sol_file=save_solution(wpart, output_file=sol_nam)
            result_di['files'].update({
                'moments':mom_file,
                'kld_history':his_file,
                'solution': sol_file,
            })
        else:
            raise Exception()
    else:
        raise Exception()
    with open('results.yml', 'w') as wr:
        yaml.safe_dump(result_di, wr, sort_keys=False)

### EXECUTION
@val_call
def exc_partition(mol, grid, rho, method:str, basis=None, solver=None, lmax=4, solver_settings: SolverSettings | None = None):
    """Local LISA by solving convex optimization problem."""

    kwargs=prepare_argument_dict(mol, grid, rho, lmax=lmax, solver_settings=solver_settings)
    method = partition_method(method)
    if method == "MBIS":
        part = MBISWPart(**kwargs)
    elif method == "GISA":
        part = GaussianISAWPart(solver=solver or "quadprog", **kwargs)
        if basis not in (None, "gbasis0"):
            from qcp_run_horton.execution.gisa import set_gisa_basis
            from qcp_run_horton.basis.load_basis import load_basis

            set_gisa_basis(part, load_basis(basis))
    else:  # LISA
        if type(solver)==type(None):
            raise Exception(f"Provide solver as option")
        
        from qcp_run_horton.basis.load_basis import load_basis
        if not basis is None:
            basis_func=load_basis(basis)
            kwargs['basis_func']=basis_func
        kwargs['solver']=solver
        part = LinearISAWPart(**kwargs)

    part.do_charges()
    part.do_moments()
    return part

def run_horton(controller: horton_wpart_controller):
    """Run one HORTON calculation using the controller's hardware settings.

    With a memory cap, launch this module in a scoped child process and wait
    for it to finish. Its entry point reads the saved controller and calls
    _execute_horton. A child failure propagates to the caller.
    Without a cap, call _execute_horton directly in the current process.
    """

    # A capped job runs this module as a script through its __main__ entry point.
    limit = controller.hardware_setup.memory_limit
    if limit is not None:
        from qcp_global_utils.shell_processes.memory_scope import run_in_memory_scope

        # Pass the current job options to the child process.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "job.json"
            path.write_text(controller.model_dump_json(exclude_unset=True), encoding="utf-8")
            run_in_memory_scope([sys.executable, "-m", "qcp_run_horton.execution.run_horton", str(path)], limit)
    else:
        _execute_horton(controller)


def _execute_horton(controller):
    # The density helper writes beside its input, so stage the FCHK in a private directory.
    source = Path(controller.wfn_file)
    with threadpool_limits(limits=controller.hardware_setup.num_threads), TemporaryDirectory() as directory:
        staged = Path(directory) / source.name
        copyfile(source, staged)
        wavefunction = process_mp2_and_cc_file(str(staged))
        mol, grid, rho = prepare_grid_and_dens(wavefunction, grid_settings=controller.grid,
                                               block_size=controller.density_block_size or 10000)

        # Fit the partition and write its outputs under the same limits.
        partition = exc_partition(mol, grid, rho, method=controller.method, basis=controller.basis,
                                  solver=controller.solver, lmax=controller.lmax, solver_settings=controller.solver_settings)
        save_part(partition, controller, save_objs='all')

if __name__ == "__main__":
    # Run the requested calculation inside the scope created by qcp_global_utils.
    controller = horton_wpart_controller.model_validate_json(Path(sys.argv[1]).read_text(encoding="utf-8"))
    _execute_horton(controller)
