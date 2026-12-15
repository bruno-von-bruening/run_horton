"""Build the optional C-compatible Fortran library into platform wheels."""
import os
from pathlib import Path
import shlex
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class FortranBuild(build_ext):
    def get_ext_filename(self, name):
        # This is a ctypes library and exports the same C ABI across Python versions.
        suffix = ".dll" if sys.platform == "win32" else ".so"
        return os.path.join(*name.split(".")) + suffix

    def build_extension(self, ext):
        # Keep compiler modules and intermediate files out of the source tree.
        target = Path(self.get_ext_fullpath(ext.name))
        target.parent.mkdir(parents=True, exist_ok=True)
        Path(self.build_temp).mkdir(parents=True, exist_ok=True)
        compiler = shlex.split(os.environ.get("FC") or "gfortran")
        flags = shlex.split(os.environ.get("FFLAGS", ""))
        self.spawn([*compiler, "-O3", "-fopenmp", "-shared", "-fPIC", *flags, "-J", self.build_temp,
                    "-o", str(target), *ext.sources])


setup(cmdclass={"build_ext": FortranBuild}, ext_modules=[
    Extension("qcp_run_horton.execution.liblisa_grid",
              sources=["src/qcp_run_horton/execution/lisa_grid.f90"], optional=True),
])
