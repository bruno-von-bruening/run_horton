from types import SimpleNamespace

import pytest

from qcp_run_horton.execution.density_checkpoint import checkpoint_lifetime


@pytest.mark.parametrize("converged,keep,clean,retained", [
    (True, False, False, False), (True, True, True, True),
    (False, False, False, True), (False, True, True, False),
])
def test_cleanup_owns_only_the_current_checkpoint(tmp_path, converged, keep, clean, retained):
    # Another job may have a temporary file in the same directory.
    other = tmp_path / "tmp.other"
    other.touch()
    checkpoint = tmp_path / "tmp.density-test.npz"
    density = SimpleNamespace(keep_density=keep, clean_if_failed=clean)
    with checkpoint_lifetime(density, lambda message: None) as state:
        checkpoint.touch()
        state.update(path=checkpoint, converged=converged)

    # Retention applies only to the checkpoint registered by this run.
    assert checkpoint.exists() == retained
    assert other.exists()


def test_cleanup_after_postprocessing_exception(tmp_path):
    # A failed output step still follows the failure policy after convergence.
    checkpoint = tmp_path / "tmp.density-test.npz"
    with pytest.raises(RuntimeError, match="postprocessing"):
        with checkpoint_lifetime(SimpleNamespace(keep_density=True, clean_if_failed=True), print) as state:
            checkpoint.touch()
            state.update(path=checkpoint, converged=True)
            raise RuntimeError("postprocessing failed")
    assert not checkpoint.exists()
