Souce files are stored in the ```example_files``` directory and will serve to run tests

At the moment just run the ```basic_test``` tests by executing the ```bash``` script in each directory. 
It will just show you if this install runs or not (no unit tests yet).
* test_LISA_with_default_basis/ : run LISA with default basis (for H2 molecule)
* test_LISA_with_set2-11-ravqz/ : run LISA on H2 with the bundled set2-11-ravqz basis.

Run `pytest -q tests/test_molecular_moments.py` for the H₂O HF/STO-3G
fixture. It compares Cartesian moments through rank five with the Psi4 reference
and checks the exported atomic moments on the same sampled density.
The molecular orientation checker in
`tests/fixtures/molecular_moments/compare_orientations.py` accepts completed
jobs with `--case NAME JOB_DIR PSI4_STORAGE` and aligns their Cartesian frames.
