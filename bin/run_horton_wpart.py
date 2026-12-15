#!/usr/bin/env python
import argparse
import sys

from qcp_run_horton import __version__
from qcp_run_horton.methods import PARTITION_METHODS

exc_flag='exc'


def parser():
    # Describe the two ways to start a job.
    par = argparse.ArgumentParser(
        description="Generate and run HORTON-Part partitioning jobs from controller YAML."
    )

    # Add the arguments
    addar=par.add_argument
    addar("--version", "--version-info", "--version_info", "-vinfo", action="version", version=__version__)
    addar('inp', nargs='?', help='Controller YAML file')
    addar('--postprocess', action='store_true', help='Write ORIENT moments and QCP stockholder weights from existing job results')
    addar('--example', action='store_true', help='Write horton_wpart_controller.yml in the current directory')
    addar('--script-name', metavar='FILE', help='Filename for the standalone Python script (default: NAME_script.py for NAME.yml or NAME_controller.yml)')
    addar('--method', help=f"Partitioning method", default=None, type=str.upper, choices=PARTITION_METHODS)
    addar('--basis', help='LISA or GISA radial basis, e.g. gbasis0 (HORTON-Part default) or set2-11-ravqz', default=None)
    addar('--wfn', type=str, help=f"Wave Function file")
    addar('--lmax', type=int, choices=(4, 5), help="Maximum atomic multipole rank (5 includes 32-poles)")
    addar(f"--{exc_flag}", action='store_true', help=f"Execute the calculation")
    
    # Show usage before importing calculation dependencies.
    if len(sys.argv) == 1:
        par.print_help()
        return
    args = par.parse_args()
    if args.example and (args.inp or args.script_name or args.exc):
        par.error("--example cannot be combined with an input file, --script-name, or --exc")

    # Controller settings can be supplied when writing an example.
    settings = dict(method=args.method, basis=args.basis, wfn_file=args.wfn, lmax=args.lmax)
    supplied = {key: value for key, value in settings.items() if value is not None}
    if not args.example and supplied:
        paths = {"wfn_file": "density.wave_function.wfn_file"}
        fields = [paths.get(key, key) for key in supplied]
        par.error(f"Set {', '.join(fields)} in the controller YAML or supply these options with --example")
    if not args.example and not args.inp:
        par.error("Supply a controller YAML or use --example")

    if args.postprocess:
        if args.example or args.exc or args.script_name or not args.inp:
            par.error("--postprocess requires a controller and reads its saved results")
        from qcp_run_horton.execution.postprocess import postprocess
        from qcp_run_horton.parse.controller import horton_wpart_controller

        controller = horton_wpart_controller(args.inp)
        postprocess(controller)
        print(f"Wrote {controller.output.moments_file} and {controller.output.solution_file}")
        return

    # Generate the editable example or dispatch the requested calculation.
    from qcp_run_horton.execution.main import main

    if args.example:
        if str(supplied.get("basis")).lower() == "none":
            supplied.pop("basis", None)
        main(execute=False, **supplied)
    else:
        from pathlib import Path

        controller_path = Path(args.inp)
        stem = controller_path.stem.removesuffix("_controller")
        script = args.script_name or controller_path.with_name(f"{stem}_script.py")
        main(args.inp, execute=args.exc, script_tobegenerated=script)


if __name__ == "__main__":
    parser()
