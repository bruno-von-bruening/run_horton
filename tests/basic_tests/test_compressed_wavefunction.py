import lzma
import tempfile
from hashlib import sha256
from pathlib import Path

import yaml

from qcp_run_horton.execution.main import main


def test_lisa_xz_matches_plain_checkpoint(tmp_path, monkeypatch):
    # Archive the H2 fixture and give temporary wavefunctions a dedicated directory.
    plain = Path(__file__).resolve().parents[1] / "example_files/pbe0_aug-cc-pVDZ_h2.fchk"
    archive = tmp_path / "hydrogen.fchk.xz"
    archive.write_bytes(lzma.compress(plain.read_bytes()))
    archive_hash = sha256(archive.read_bytes()).hexdigest()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    # Exercise custom-basis script generation, execution and postprocessing for both inputs.
    moments = []
    for name, wavefunction in (("plain", plain), ("xz", archive)):
        job = tmp_path / name
        job.mkdir()
        monkeypatch.chdir(job)
        settings = dict(method="LISA", basis="set2-11-ravqz", hardware_setup={"num_threads": 1},
                        density={"wave_function": {"wfn_file": str(wavefunction), "compute_hash": True}})
        Path("input.yml").write_text(yaml.safe_dump(settings))
        main("input.yml", execute=True)
        manifest = yaml.safe_load(Path("store_results.yml").read_text())
        moments.append(Path(manifest["files"]["moments"]).read_text())

    # The archive and its recorded identity survive the run, and its unpacked copy is gone.
    assert moments[0] == moments[1]
    assert manifest["settings"]["density"]["wave_function"]["wfn_file"] == str(archive)
    assert manifest["settings"]["density"]["wave_function"]["wfn_file_hash"] == sha256(plain.read_bytes()).hexdigest()
    assert sha256(archive.read_bytes()).hexdigest() == archive_hash
    assert list(scratch.iterdir()) == []
    assert not list(tmp_path.rglob("*.fchk"))
