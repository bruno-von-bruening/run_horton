#!/usr/bin/env python
"""Export the QCP dependency revisions used by run_horton."""
from qcp_versioning.package_docu import main_parser


if __name__ == "__main__":
    # Track the QCP packages installed alongside the runner.
    main_parser("qcp_run_horton", ["qcp_global_utils", "qcp_objects"])
