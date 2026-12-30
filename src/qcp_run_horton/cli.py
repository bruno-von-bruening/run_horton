"""Command-line interface for HORTON-Part jobs."""

import argparse
import sys

from qcp_run_horton import __version__
from qcp_run_horton.methods import PARTITION_METHODS


def export_environment(arguments):
    from qcp_versioning import package_docu

    # Forward the exporter arguments to the shared parser.
    packages = ("qcp_global_utils", "qcp_objects")
    command = "qcp_run_horton export"
    return package_docu.main_parser("qcp_run_horton", packages, argv=arguments, command=command)


def main(argv=None):
    # Dispatch the export command without changing controller-file arguments.
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["export"]:
        return export_environment(arguments[1:])

    # Describe the two ways to start a job.
    par = argparse.ArgumentParser(
        prog="qcp_run_horton",
        description="Generate and run HORTON-Part partitioning jobs from controller YAML.",
        epilog="Use 'qcp_run_horton export --help' to see environment export options.",
    )

    # Add the arguments
    addar = par.add_argument
    addar("--version", action="version", version=__version__)
    addar('inp', nargs='?', help='Controller YAML file')
    addar('--postprocess', action='store_true', help='Write QCP stockholder weights and optional ORIENT moments from existing job results')
    addar('--example', action='store_true', help='Write horton_wpart_controller.yml in the current directory')
    addar('--script-name', metavar='FILE', help='Filename for the standalone Python script (default: NAME_script.py for NAME.yml or NAME_controller.yml)')
    addar('--method', help=f"Partitioning method", default=None, type=str.upper, choices=PARTITION_METHODS)
    addar('--basis', help='LISA or GISA radial basis, e.g. gbasis0 (HORTON-Part default) or set2-11-ravqz', default=None)
    addar('--wfn', type=str, help=f"Wave Function file")
    addar('--lmax', type=str.lower, choices=("4", "5", "null"),
          help="Maximum atomic multipole rank (5 includes 32-poles). Use null for weights only.")
    addar("--exc", action='store_true', help=f"Execute the calculation")

    # Show usage before importing calculation dependencies.
    if not arguments:
        par.print_help()
        return
    args = par.parse_args(arguments)
    if args.example and (args.inp or args.script_name or args.exc):
        par.error("--example cannot be combined with an input file, --script-name, or --exc")

    # Controller settings can be supplied when writing an example.
    settings = dict(method=args.method, basis=args.basis, wfn_file=args.wfn)
    supplied = {key: value for key, value in settings.items() if value is not None}
    if args.lmax is not None:
        supplied["lmax"] = None if args.lmax == "null" else int(args.lmax)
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
        moments = postprocess(controller)
        outputs = [name for name in (moments, controller.output.solution_file) if name]
        print("Wrote " + " and ".join(outputs))
        return

    # Generate the editable example or dispatch the requested calculation.
    from qcp_run_horton.execution.main import main as run_job

    if args.example:
        run_job(execute=False, **supplied)
    else:
        run_job(args.inp, execute=args.exc, script_tobegenerated=args.script_name)
