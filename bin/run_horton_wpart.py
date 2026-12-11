#!/usr/bin/env python
import argparse

from qcp_run_horton import __version__
from qcp_run_horton.methods import PARTITION_METHODS

exc_flag='exc'

def parser():
    # ARGPARSE
    description='DESCRIPTION:\nThis script runs partitioning according to the HORTON wpart extension.'+ \
    'If not input file is provided a example input file will be printed. If excution is requested (see flag below) then defaults will be chosen'
    epilog=f"RUN INSTRUCTION:\nJust get a dummy input file by running:\n\t{__file__}\nChange the dummy input file and run\n\t"
    f"{__file__} -inp <*.inp>"
    par=argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter,
        description=description, epilog=epilog,
    )
    # Add the arguments
    addar=par.add_argument
    addar("--version", "--version-info", "--version_info", "-vinfo", action="version", version=__version__)
    addar('inp', nargs='?', help='Input file (a default input file will be generated if function is run without options)')
    addar('--method', help=f"Partitioning method", default=None, type=str.upper, choices=PARTITION_METHODS)
    addar('--basis', help='LISA or GISA radial basis, e.g. gbasis0 (HORTON-Part default) or set2-11-ravqz', default=None)
    addar('--wfn', type=str, help=f"Wave Function file")
    addar('--lmax', type=int, choices=(4, 5), help="Maximum atomic multipole rank (5 includes 32-poles)")
    addar(f"--{exc_flag}", action='store_true', help=f"Execute the calculation")
    
    # Parse the args
    args=par.parse_args()
    def get_args(tag):
        return vars(args)[tag]
    inp_fi=args.inp
    method=args.method
    basis=args.basis
    if not basis is None:
        if basis.lower()=='none': basis=None
    execute=get_args(exc_flag)
    wfn_file=args.wfn

    kwargs={}
    kwargs.update( take_defaults= (execute and inp_fi is None))


    # Load the calculation dependencies only when running the command.
    from qcp_run_horton.execution.main import main
    main(inp_fi, method=method, basis=basis,
         wfn_file=wfn_file, execute=execute, lmax=args.lmax, **kwargs)
    if not execute:
        print(f"Execution flag was not activated. (activate with --{exc_flag})")

if __name__=='__main__':
    parser()

