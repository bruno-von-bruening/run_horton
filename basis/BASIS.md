# CamCASP radial basis for LISA

The package includes `set2-11-ravqz`. To supply a local override or a custom basis,
place its per-element YAML or JSON files in `$RUN_HORTON_HOME/basis/<basis-name>/`.
The loader uses that directory first when it exists.

| CamCASP auxiliary basis | Elements in the bundled basis |
| --- | --- |
| ISA/set2, below Z = 11 | H, Li, B, C, N, O, F, Ne |
| aug-cc-pVQZ s-functions, from Z = 11 | Na, Al, Si, P, S, Cl, Ar, Br |

The snapshot was generated with CamCASP 7.2.2, patch 003.
See the [source and attribution notes](../src/qcp_run_horton/basis/data/SOURCES.txt).

## Check against local CamCASP data

Activate the project's Conda environment and point `CAMCASP` at your local CamCASP
installation. From the repository root, run:

```sh
python -m pytest -q tests/test_lisa_bases.py
```

The comparison regenerates the basis in a temporary directory and checks every
filename and byte against the bundled YAML. Pytest reports a skip reason when
CamCASP is unavailable. The bundled-basis loading test runs in either case.

To regenerate a separate copy manually, run the following from an empty directory
with the project installed. It writes `set2-11-ravqz/` in the working directory.

```sh
python -m qcp_run_horton.basis.generate_basis CAMCASP
```
