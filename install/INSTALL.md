# Install run_horton

Run these commands from the repository root. The Conda recipe installs HORTON-Part,
the pinned QCP dependencies, and this checkout, including the calculation and
environment-export commands. The QCP pins require GitHub SSH access.

```sh
conda env create -f install/run_horton_env.yaml
conda activate run_horton
run_horton_wpart.py --version
python -m pytest
```

To refresh an existing installation, run `conda env update -f install/run_horton_env.yaml`,
then activate the environment and run the same checks.

## Refresh the QCP dependency pins

With the tested `run_horton` environment active, use this checkout’s exporter
to record the installed QCP revisions in the recipe.

```sh
python bin/qcp_export_envo.py --in-place -f install/run_horton_env.yaml
git diff -- install/run_horton_env.yaml
```
