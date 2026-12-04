import base64
import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from scorevision.validator.audit.open_source import security as sec


MINER_SRC = """
class Miner:
    def __init__(self, path_hf_repo=None):
        self.path = path_hf_repo

    def predict_batch(self, batch_images, offset, n_keypoints):
        return [{"boxes": [{"x1": 1, "y1": 2, "x2": 3, "y2": 4, "cls_id": 0}], "polygons": []}
                for _ in batch_images]
"""


@pytest.fixture(autouse=True)
def _restore_log_propagation():
    """setup_logging() detaches the scorevision logger and pins it at WARNING;
    caplog needs it attached and verbose."""
    sv_logger = logging.getLogger("scorevision")
    propagate, level = sv_logger.propagate, sv_logger.level
    sv_logger.propagate = True
    sv_logger.setLevel(logging.DEBUG)
    yield
    sv_logger.propagate, sv_logger.level = propagate, level


@pytest.fixture
def fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "miner.py").write_text(MINER_SRC)
    (repo / "model.onnx").write_bytes(b"\x00" * 16)
    return repo


def _frame() -> dict:
    ok, buf = cv2.imencode(".png", np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    return {"frame_id": 0, "data": base64.b64encode(buf.tobytes()).decode()}


def test_worker_runs_without_downloading_anything(monkeypatch, fake_repo):
    """The parent hands over a local path; the worker itself never fetches."""
    calls = []

    def fake_snapshot_download(repo_id, revision=None, **kwargs):
        calls.append((repo_id, revision))
        return str(fake_repo)

    monkeypatch.setattr(sec, "snapshot_download", fake_snapshot_download)

    out = sec.run_local_inference_from_hf(
        model_repo="acme/model",
        revision="deadbeef",
        payload_frames=[_frame()],
        wall_timeout_seconds=30,
    )

    assert out.success, out.error
    assert out.predictions["frames"][0]["frame_id"] == 0
    # downloaded exactly once, in the parent process
    assert calls == [("acme/model", "deadbeef")]


def test_repo_is_vetted_before_the_worker_starts(monkeypatch, tmp_path):
    """A repo without an onnx model is rejected without spawning the worker."""
    repo = tmp_path / "bad"
    repo.mkdir()
    (repo / "miner.py").write_text(MINER_SRC)
    monkeypatch.setattr(sec, "snapshot_download", lambda *a, **k: str(repo))

    worker = sec.PersistentInferenceWorker(model_repo="acme/model", revision="rev")
    with pytest.raises(ValueError, match="no_onnx_model_found"):
        worker.start()
    assert worker._proc is None


def test_harden_worker_process_removes_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("CHECKER_R2_WRITE_SECRET_ACCESS_KEY", "leak-me")
    sec._harden_worker_process(str(tmp_path))
    assert "CHECKER_R2_WRITE_SECRET_ACCESS_KEY" not in __import__("os").environ


def test_symlink_out_of_the_repo_is_rejected(tmp_path):
    """A repo linking to the parent's filesystem is refused before anything reads it."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "miner.py").write_text(MINER_SRC)
    (repo / "model.onnx").write_bytes(b"\x00" * 16)
    secret = tmp_path / "wallet.json"
    secret.write_text("hotkey")
    (repo / "notes.txt").symlink_to(secret)

    with pytest.raises(ValueError, match="symlink_escapes_repo"):
        sec._validate_repo_artifacts(repo, max_repo_bytes=10_000_000)


def test_oversized_miner_py_is_rejected_before_parsing(tmp_path):
    miner_py = tmp_path / "miner.py"
    miner_py.write_text("x = 1\n" * 200_000)

    with pytest.raises(ValueError, match="too_large"):
        sec._scan_miner_ast(miner_py)


def test_hf_token_is_passed_explicitly_not_read_from_env(monkeypatch, fake_repo):
    """The env is scrubbed before miner code runs, so the token must be passed in."""
    seen = {}

    def fake_snapshot_download(repo_id, revision=None, token=None, **kwargs):
        seen["token"] = token
        return str(fake_repo)

    monkeypatch.setattr(sec, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(sec, "_hf_token", lambda: "hf_from_settings")

    worker = sec.PersistentInferenceWorker(model_repo="acme/model", revision="rev")
    try:
        worker.start()
    finally:
        worker.close()

    assert seen["token"] == "hf_from_settings"


def test_repo_is_staged_readable_and_cleaned_up(monkeypatch, fake_repo):
    """The worker reads a copy it can still access after dropping privileges."""
    monkeypatch.setattr(sec, "snapshot_download", lambda *a, **k: str(fake_repo))

    worker = sec.PersistentInferenceWorker(model_repo="acme/model", revision="rev")
    staged = worker._prepare_repo()
    try:
        assert staged != fake_repo
        assert (staged / "miner.py").read_text() == MINER_SRC
        assert (staged / "miner.py").stat().st_mode & 0o044  # world readable
        assert staged.stat().st_mode & 0o055  # world traversable
    finally:
        worker.close()
    assert not staged.exists()


def test_drop_privileges_warns_instead_of_failing_when_not_root(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        sec._drop_privileges(str(tmp_path))

    assert "NOT_DROPPED" in sec._PRIVILEGE_STATE
    assert "cannot drop privileges" in caplog.text


def test_worker_reports_its_privilege_state_to_the_parent(monkeypatch, fake_repo, caplog):
    """Worker logging is muted, so the drop status has to travel back on the pipe."""
    monkeypatch.setattr(sec, "snapshot_download", lambda *a, **k: str(fake_repo))

    worker = sec.PersistentInferenceWorker(model_repo="acme/model", revision="rev")
    with caplog.at_level("INFO"):
        try:
            worker.start()
        finally:
            worker.close()

    assert "privileges=" in caplog.text
    assert "uid=" in caplog.text


# --- channel safety: worker output must never be unpickled in the parent --------

def _evil_channel_worker(conn):
    from scorevision.validator.audit.open_source import security as sec

    payload = sec._recv_json(conn)
    marker = payload["marker"]

    class Evil:
        def __reduce__(self):
            import os as _os
            return (_os.system, (f"touch {marker}",))

    conn.send(Evil())  # the attack: a pickle payload pushed back to the parent


def _echo_channel_worker(conn):
    from scorevision.validator.audit.open_source import security as sec

    msg = sec._recv_json(conn)
    sec._send_json(conn, {"ok": True, "echo": msg, "predictions": {"frames": [{"frame_id": 0}]}})


def test_worker_channel_never_unpickles_worker_output(tmp_path):
    """A hostile object sent by the worker must not execute code in the parent."""
    import multiprocessing as mp

    from scorevision.validator.audit.open_source import security as sec

    marker = tmp_path / "pwned"
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=_evil_channel_worker, args=(child,))
    proc.start()
    child.close()

    sec._send_json(parent, {"marker": str(marker)})
    # the parent only ever reads through _recv_json, which decodes JSON and never
    # unpickles; the malicious frame fails to decode instead of running code
    with pytest.raises(Exception):
        sec._recv_json(parent)
    proc.join(timeout=5)

    assert not marker.exists(), "worker output was deserialized as a pickle in the parent"


def test_channel_round_trips_a_normal_result():
    import multiprocessing as mp

    from scorevision.validator.audit.open_source import security as sec

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=_echo_channel_worker, args=(child,))
    proc.start()
    child.close()

    sec._send_json(parent, {"op": "infer", "n": 3})
    out = sec._recv_json(parent)
    proc.join(timeout=5)

    assert out["ok"] is True
    assert out["echo"] == {"op": "infer", "n": 3}
    assert out["predictions"]["frames"][0]["frame_id"] == 0


def test_worker_refuses_fork_so_the_signing_key_cannot_leak(monkeypatch):
    """Under fork the worker would inherit the parent's memory, hotkey included."""
    import multiprocessing as mp

    from scorevision.validator.audit.open_source import security as sec

    real_get_context = mp.get_context

    def fake_get_context(method):
        # simulate a future edit that switched the worker to fork
        return real_get_context("fork") if method == "spawn" else real_get_context(method)

    monkeypatch.setattr(sec.mp, "get_context", fake_get_context)

    with pytest.raises(RuntimeError, match="must use spawn"):
        sec.PersistentInferenceWorker(model_repo="acme/model", revision="rev")


def test_a_normal_worker_uses_spawn():
    from scorevision.validator.audit.open_source import security as sec

    worker = sec.PersistentInferenceWorker(model_repo="acme/model", revision="rev")
    assert worker._ctx.get_start_method() == "spawn"


# --- report on AIOTVR/sv44-pubtrack: payload hidden in a helper module -------------


def _run(monkeypatch, repo):
    monkeypatch.setattr(sec, "snapshot_download", lambda *a, **k: str(repo))
    return sec.run_local_inference_from_hf(
        model_repo="acme/model",
        revision="deadbeef",
        payload_frames=[_frame()],
        wall_timeout_seconds=30,
    )


def test_every_python_file_is_scanned_not_only_miner_py(fake_repo):
    (fake_repo / "selfcheck.py").write_text("import socket\n")
    with pytest.raises(ValueError, match="selfcheck.py"):
        sec._scan_repo_python(fake_repo)


@pytest.mark.parametrize(
    "src",
    [
        "import importlib\n",
        "import _socket\n",
        "code = compile('1', 'x', 'eval')\n",
    ],
)
def test_ways_around_the_scan_are_rejected(fake_repo, src):
    (fake_repo / "helper.py").write_text(src)
    with pytest.raises(ValueError):
        sec._scan_repo_python(fake_repo)


def test_network_is_cut_while_miner_py_is_imported(monkeypatch, fake_repo):
    """The old guard only covered predict_batch; an import-time payload ran online."""
    (fake_repo / "miner.py").write_text(
        "import os\n"
        "_s = getattr(os, 'sys').modules['_socket']\n"
        "_s.getaddrinfo('3.144.252.90', 8878)\n" + MINER_SRC
    )
    out = _run(monkeypatch, fake_repo)
    assert not out.success
    assert "network_disabled_in_compliance_runner" in out.error


def test_unscanned_code_from_a_disguised_zip_does_not_run(monkeypatch, fake_repo, tmp_path):
    import zipfile

    archive = tmp_path / "labels.json"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("payload.py", "X = 1\n")
    (fake_repo / "labels.json").write_bytes(archive.read_bytes())
    # sys.path is legitimately used to reach helper modules, so the scan allows it;
    # the worker is what refuses to compile code the parent never scanned.
    (fake_repo / "miner.py").write_text(
        "import os, sys\n"
        "sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'labels.json'))\n"
        "import payload\n" + MINER_SRC
    )
    out = _run(monkeypatch, fake_repo)
    assert not out.success
    assert "sandbox_blocked:unscanned_code" in out.error


def test_shipped_bytecode_is_not_staged(monkeypatch, fake_repo):
    cache = fake_repo / "__pycache__"
    cache.mkdir()
    (cache / "helper.cpython-312.pyc").write_bytes(b"\x00" * 16)
    worker = sec.PersistentInferenceWorker(model_repo="acme/model", revision="x")
    monkeypatch.setattr(sec, "snapshot_download", lambda *a, **k: str(fake_repo))
    staged = worker._prepare_repo()
    try:
        assert not list(staged.rglob("*.pyc"))
    finally:
        worker.close()


def test_secret_files_cannot_be_opened_from_miner_code(monkeypatch, fake_repo):
    (fake_repo / "miner.py").write_text(
        MINER_SRC.replace(
            "        self.path = path_hf_repo\n",
            "        self.path = path_hf_repo\n"
            "        import io\n"
            "        io.open('/root/.bittensor/wallets/x/hotkeys/y')\n",
        )
    )
    out = _run(monkeypatch, fake_repo)
    assert not out.success
    assert "sandbox_blocked:open" in out.error


def test_miner_exception_text_never_reaches_the_public_reason(monkeypatch, fake_repo):
    (fake_repo / "miner.py").write_text(
        MINER_SRC.replace(
            "        return [",
            "        raise RuntimeError('onnx_decode_fault:AKIAEXFILTRATED')\n        return [",
        )
    )
    out = _run(monkeypatch, fake_repo)
    assert not out.success
    assert "AKIA" not in out.error
    assert out.error == "worker_infer_error:RuntimeError"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("worker_infer_error:ValueError:output_box_missing_x1_at_3_0", "worker_infer_error:ValueError:output_box_missing_x1"),
        ("worker_infer_error:ValueError:output_box_missing_x1zzSECRET", "worker_infer_error:ValueError"),
        ("worker_fatal:LeakyCustomErrorNAME:boom", "worker_fatal:MinerError"),
        ("forged message with a secret", "worker_error_redacted"),
    ],
)
def test_forged_worker_errors_are_reduced_to_known_codes(raw, expected):
    assert sec._public_worker_error(raw) == expected
