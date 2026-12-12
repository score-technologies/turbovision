import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from scorevision.spotcheck.orchestrator import audit_client, blacklist_client
from scorevision.spotcheck.orchestrator import main as orchestrator
from scorevision.spotcheck.orchestrator.config import (
    DEFAULT_AUDIT_R2_PREFIX,
    SpotcheckConfig,
    load_config,
)


class _NotFoundError(Exception):
    def __init__(self, code: str = "NoSuchKey"):
        super().__init__(code)
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": 404},
        }


class _PreconditionFailedError(Exception):
    def __init__(self, code: str = "PreconditionFailed"):
        super().__init__(code)
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": 412},
        }


class _FakeBody:
    def __init__(self, data: bytes):
        self._data = data
        self.closed = False

    async def read(self) -> bytes:
        return self._data

    def close(self) -> None:
        self.closed = True


class _FakeR2Client:
    def __init__(self, initial_objects: dict[str, bytes] | None = None):
        self.objects: dict[str, bytes] = dict(initial_objects or {})
        self.etags: dict[str, str] = {
            k: self._etag(v) for k, v in self.objects.items()
        }
        self.put_calls: list[tuple[str, str, str]] = []
        self.bodies: list[_FakeBody] = []
        self.conflict_count = 0

    @staticmethod
    def _etag(data: bytes) -> str:
        return f'"{hashlib.md5(data).hexdigest()}"'

    async def get_object(self, *, Bucket: str, Key: str):
        if Key not in self.objects:
            raise _NotFoundError()
        body = _FakeBody(self.objects[Key])
        self.bodies.append(body)
        return {"Body": body, "ETag": self.etags[Key]}

    async def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: str | bytes,
        ContentType: str = "",
        IfMatch: str | None = None,
        IfNoneMatch: str | None = None,
    ):
        if IfNoneMatch == "*" and Key in self.objects:
            self.conflict_count += 1
            raise _PreconditionFailedError()
        if IfMatch is not None and self.etags.get(Key) != IfMatch:
            self.conflict_count += 1
            raise _PreconditionFailedError()
        raw = Body.encode("utf-8") if isinstance(Body, str) else Body
        self.objects[Key] = raw
        self.etags[Key] = self._etag(raw)
        self.put_calls.append((Bucket, Key, ContentType))


def _make_client_factory(fake: _FakeR2Client):
    @asynccontextmanager
    async def _factory(_cfg: SpotcheckConfig):
        yield fake

    return _factory


def _cfg(**overrides) -> SpotcheckConfig:
    values = {
        "namespace": "spotcheck",
        "runner_image": "runner:latest",
        "ghcr_secret": "ghcr-creds",
        "ghcr_token": "ghp_super_secret_token",
        "runner_image_secret": "manakoai-registry",
        "match_threshold": "0.98",
        "miner_timeout_s": "30",
        "job_active_deadline_s": 600,
        "job_ttl_after_finished_s": 300,
        "spotcheck_api_url": "https://spotcheck.internal",
        "gt_api_url": "https://gt.internal",
        "blacklist_api_url": "https://blacklist.internal",
        "netuid": 44,
        "subtensor_network": "finney",
        "allowed_video_domains": "scoredata.me",
        "max_image_size_gb": 30.0,
        "miner_ready_timeout_s": 720,
        "max_spotcheck_retries": 1,
        "max_spotchecks_per_run": 20,
        "auth_token": "bearer_super_secret",
        "test_mode": False,
        "audit_r2_bucket": "scorevision-public",
        "audit_r2_account_id": "acct123",
        "audit_r2_access_key_id": "akid123",
        "audit_r2_secret_access_key": "r2_super_secret_key",
        "audit_r2_prefix": DEFAULT_AUDIT_R2_PREFIX,
    }
    values.update(overrides)
    return SpotcheckConfig(**values)


def _target(**overrides) -> dict:
    data = {
        "miner_hotkey": "5MinerHotkey1234567890",
        "challenge_id": "challenge-42",
        "image_repo": "ghcr.io/example/miner",
        "image_tag": "v1",
        "image_digest": "sha256:" + "a" * 64,
        "scoring_version": 1,
        "original_score": 0.424305,
        "video_url": "https://scoredata.me/private-secret-clip-99.mp4?sig=topsecret",
    }
    data.update(overrides)
    return data


def test_load_config_reads_audit_r2_env_and_hides_secret_from_repr(monkeypatch):
    for var in (
        "SPOTCHECK_AUDIT_R2_BUCKET",
        "AUDIT_R2_BUCKET",
        "SCOREVISION_BUCKET",
        "R2_BUCKET",
        "SPOTCHECK_AUDIT_R2_ACCOUNT_ID",
        "AUDIT_R2_ACCOUNT_ID",
        "CENTRAL_R2_ACCOUNT_ID",
        "R2_ACCOUNT_ID",
        "SPOTCHECK_AUDIT_R2_WRITE_ACCESS_KEY_ID",
        "AUDIT_R2_WRITE_ACCESS_KEY_ID",
        "CENTRAL_R2_WRITE_ACCESS_KEY_ID",
        "R2_WRITE_ACCESS_KEY_ID",
        "SPOTCHECK_AUDIT_R2_WRITE_SECRET_ACCESS_KEY",
        "AUDIT_R2_WRITE_SECRET_ACCESS_KEY",
        "CENTRAL_R2_WRITE_SECRET_ACCESS_KEY",
        "R2_WRITE_SECRET_ACCESS_KEY",
        "SPOTCHECK_AUDIT_R2_PREFIX",
    ):
        monkeypatch.delenv(var, raising=False)

    base_env = {
        "RUNNER_IMAGE": "runner:latest",
        "SPOTCHECK_API_URL": "https://spotcheck.example",
        "GT_API_URL": "https://gt.example",
        "BLACKLIST_API_URL": "https://blacklist.example",
        "SPOTCHECK_AUTH_TOKEN": "auth",
        "AUDIT_R2_BUCKET": "shared-audit-bucket",
        "AUDIT_R2_ACCOUNT_ID": "shared-acct",
        "AUDIT_R2_WRITE_ACCESS_KEY_ID": "shared-ak",
        "AUDIT_R2_WRITE_SECRET_ACCESS_KEY": "shared-secret-value",
        "SPOTCHECK_AUDIT_R2_PREFIX": "/custom/prefix/",
    }
    for key, value in base_env.items():
        monkeypatch.setenv(key, value)

    cfg = load_config()
    assert cfg.audit_r2_bucket == "shared-audit-bucket"
    assert cfg.audit_r2_account_id == "shared-acct"
    assert cfg.audit_r2_access_key_id == "shared-ak"
    assert cfg.audit_r2_secret_access_key == "shared-secret-value"
    assert cfg.audit_r2_prefix == "custom/prefix"
    assert "shared-secret-value" not in repr(cfg)

    monkeypatch.setenv("SPOTCHECK_AUDIT_R2_BUCKET", "override-bucket")
    cfg_override = load_config()
    assert cfg_override.audit_r2_bucket == "override-bucket"


def test_audit_key_sanitizes_path_traversal_and_is_unique():
    key_a = audit_client.build_spotcheck_audit_key(
        "/../manako/../../audit_logs/",
        "../../evil/challenge?x=1",
        "../5Hk/../../bad",
        timestamp=1700000000.123,
    )
    key_b = audit_client.build_spotcheck_audit_key(
        "/../manako/../../audit_logs/",
        "../../evil/challenge?x=1",
        "../5Hk/../../bad",
        timestamp=1700000000.123,
    )

    assert ".." not in key_a
    assert key_a.startswith("manako/audit_logs/")
    assert key_a != key_b
    assert key_a.endswith(".json")


def test_audit_record_whitelists_fields_and_sanitizes_non_finite_values():
    cfg = _cfg()
    target = _target(original_score=float("nan"))
    checker_result = {
        "spotcheck_score": 0.424305123,
        "score_diff": 0.0001,
        "elapsed_s": 3.4567,
        "prediction_count": 12,
        "processing_time": float("inf"),
        "internal_debug_token": "should-never-appear",
        "ground_truth": [{"frame": 1, "action": "pass"}],
    }

    record = audit_client.build_spotcheck_audit_record(
        cfg,
        target,
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
        image_size_gb=14.123456,
        checker_result=checker_result,
        timestamp=1700000000.5,
    )
    serialized = json.dumps([record], allow_nan=False)

    assert "should-never-appear" not in serialized
    assert "private-secret-clip-99" not in serialized
    assert "topsecret" not in serialized
    assert "ghp_super_secret_token" not in serialized
    assert "bearer_super_secret" not in serialized
    assert "r2_super_secret_key" not in serialized
    assert "ground_truth" not in serialized

    result = record["payload"]["result"]
    assert result["original_score"] is None
    assert result["spotcheck_score"] == 0.424305
    assert result["processing_time"] is None
    assert result["prediction_count"] == 12
    assert result["image_size_gb"] == 14.1235


@pytest.mark.asyncio
async def test_publish_spotcheck_audit_skips_in_test_mode_or_when_unconfigured():
    fake = _FakeR2Client()

    res_test = await audit_client.publish_spotcheck_audit(
        _cfg(test_mode=True),
        _target(),
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
        client_factory=_make_client_factory(fake),
    )
    assert res_test is None
    assert fake.put_calls == []

    res_unconfigured = await audit_client.publish_spotcheck_audit(
        _cfg(audit_r2_secret_access_key=""),
        _target(),
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
        client_factory=_make_client_factory(fake),
    )
    assert res_unconfigured is None
    assert fake.put_calls == []


@pytest.mark.asyncio
async def test_publish_spotcheck_audit_creates_and_appends_index():
    fake = _FakeR2Client()
    cfg = _cfg()

    key1 = await audit_client.publish_spotcheck_audit(
        cfg,
        _target(challenge_id="c-1"),
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
        image_size_gb=10.5,
        checker_result={"spotcheck_score": 0.4243, "score_diff": 0.0},
        client_factory=_make_client_factory(fake),
    )
    key2 = await audit_client.publish_spotcheck_audit(
        cfg,
        _target(challenge_id="c-2"),
        status="FAIL",
        passed=False,
        reason="spotcheck_score_mismatch",
        blacklisted=True,
        queued_for_retry=False,
        attempts=1,
        image_size_gb=10.5,
        checker_result={"spotcheck_score": 0.1, "score_diff": 0.3243},
        client_factory=_make_client_factory(fake),
    )

    assert key1 is not None and key2 is not None and key1 != key2
    index_key = f"{DEFAULT_AUDIT_R2_PREFIX}/index.json"
    index = json.loads(fake.objects[index_key].decode("utf-8"))
    assert index == sorted([key1, key2])
    assert all(body.closed for body in fake.bodies)

    shard1 = json.loads(fake.objects[key1].decode("utf-8"))
    assert isinstance(shard1, list) and len(shard1) == 1
    assert shard1[0]["payload"]["type"] == audit_client.AUDIT_RECORD_TYPE
    assert shard1[0]["payload"]["result"]["passed"] is True
    assert shard1[0]["payload"]["result"]["spotcheck_score"] == 0.4243


@pytest.mark.asyncio
async def test_publish_spotcheck_audit_preserves_corrupt_index_instead_of_overwriting():
    index_key = f"{DEFAULT_AUDIT_R2_PREFIX}/index.json"
    original_corrupt = b'{"not": "a list"}'
    fake = _FakeR2Client({index_key: original_corrupt})

    result = await audit_client.publish_spotcheck_audit(
        _cfg(),
        _target(),
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
        client_factory=_make_client_factory(fake),
    )

    assert result is None
    assert fake.objects[index_key] == original_corrupt
    assert all(body.closed for body in fake.bodies)


@pytest.mark.asyncio
async def test_publish_spotcheck_audit_swallows_r2_errors():
    class _BrokenR2Client:
        async def put_object(self, **_kwargs):
            raise RuntimeError("R2 unavailable")

    @asynccontextmanager
    async def _broken_factory(_cfg):
        yield _BrokenR2Client()

    result = await audit_client.publish_spotcheck_audit(
        _cfg(),
        _target(),
        status="FAIL",
        passed=False,
        reason="image_unavailable",
        blacklisted=True,
        queued_for_retry=False,
        attempts=0,
        client_factory=_broken_factory,
    )
    assert result is None


@pytest.mark.asyncio
async def test_orchestrator_publishes_audit_on_pass_with_checker_metrics(monkeypatch):
    fake = _FakeR2Client()
    monkeypatch.setattr(
        audit_client, "_create_r2_client", _make_client_factory(fake)
    )
    monkeypatch.setattr(
        orchestrator, "check_image_accessible", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_image_size_gb", AsyncMock(return_value=12.34)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_ground_truth", AsyncMock(return_value={"frames": []})
    )
    monkeypatch.setattr(
        orchestrator,
        "_attempt_spotcheck",
        AsyncMock(
            return_value=orchestrator.SpotcheckAttemptResult(
                reason=None,
                checker_result={
                    "status": "PASS",
                    "reason": "score_match",
                    "spotcheck_score": 0.424305,
                    "score_diff": 0.0,
                    "elapsed_s": 2.5,
                    "prediction_count": 7,
                    "processing_time": 2.1,
                },
            )
        ),
    )
    remove = AsyncMock(return_value=True)
    monkeypatch.setattr(orchestrator, "remove_completed_spotcheck", remove)

    await orchestrator._run_single_spotcheck(
        _cfg(),
        batch_api=object(),
        core_api=object(),
        target=_target(),
    )

    remove.assert_awaited_once()
    index = json.loads(
        fake.objects[f"{DEFAULT_AUDIT_R2_PREFIX}/index.json"].decode("utf-8")
    )
    assert len(index) == 1
    record = json.loads(fake.objects[index[0]].decode("utf-8"))[0]["payload"]
    assert record["challenge_id"] == "challenge-42"
    assert record["miner_hotkey"] == "5MinerHotkey1234567890"
    assert record["result"]["status"] == "PASS"
    assert record["result"]["passed"] is True
    assert record["result"]["reason"] == "score_match"
    assert record["result"]["blacklisted"] is False
    assert record["result"]["queued_for_retry"] is False
    assert record["result"]["attempts"] == 1
    assert record["result"]["image_size_gb"] == 12.34
    assert record["result"]["spotcheck_score"] == 0.424305
    assert record["result"]["prediction_count"] == 7


@pytest.mark.asyncio
async def test_orchestrator_publishes_audit_on_fail_and_records_blacklist_result(
    monkeypatch,
):
    fake = _FakeR2Client()
    monkeypatch.setattr(
        audit_client, "_create_r2_client", _make_client_factory(fake)
    )
    monkeypatch.setattr(
        orchestrator, "check_image_accessible", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_image_size_gb", AsyncMock(return_value=8.0)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_ground_truth", AsyncMock(return_value={"frames": []})
    )
    monkeypatch.setattr(
        orchestrator,
        "_attempt_spotcheck",
        AsyncMock(
            return_value=orchestrator.SpotcheckAttemptResult(
                reason="spotcheck_score_mismatch",
                checker_result={
                    "status": "FAIL",
                    "reason": "score_mismatch",
                    "spotcheck_score": 0.11,
                    "score_diff": 0.314305,
                },
            )
        ),
    )
    monkeypatch.setattr(orchestrator, "_is_gpu_preemption", Mock(return_value=False))
    report = AsyncMock(return_value=False)
    remove = AsyncMock(return_value=True)
    monkeypatch.setattr(orchestrator, "report_failed_spotcheck", report)
    monkeypatch.setattr(orchestrator, "remove_completed_spotcheck", remove)

    await orchestrator._run_single_spotcheck(
        _cfg(),
        batch_api=object(),
        core_api=object(),
        target=_target(),
    )

    report.assert_awaited_once()
    remove.assert_awaited_once()
    index = json.loads(
        fake.objects[f"{DEFAULT_AUDIT_R2_PREFIX}/index.json"].decode("utf-8")
    )
    record = json.loads(fake.objects[index[0]].decode("utf-8"))[0]["payload"]
    assert record["result"]["status"] == "FAIL"
    assert record["result"]["passed"] is False
    assert record["result"]["reason"] == "spotcheck_score_mismatch"
    assert record["result"]["blacklisted"] is False
    assert record["result"]["spotcheck_score"] == 0.11


@pytest.mark.asyncio
async def test_orchestrator_publishes_audit_on_precheck_and_infra_paths(monkeypatch):
    fake = _FakeR2Client()
    monkeypatch.setattr(
        audit_client, "_create_r2_client", _make_client_factory(fake)
    )
    report = AsyncMock(return_value=True)
    remove = AsyncMock(return_value=True)
    monkeypatch.setattr(orchestrator, "report_failed_spotcheck", report)
    monkeypatch.setattr(orchestrator, "remove_completed_spotcheck", remove)

    # 1. Invalid image digest
    bad_digest_target = _target(challenge_id="c-digest", image_digest="")
    await orchestrator._run_single_spotcheck(
        _cfg(), batch_api=object(), core_api=object(), target=bad_digest_target
    )

    # 2. Image size unavailable (infra failure, kept queued)
    monkeypatch.setattr(
        orchestrator, "check_image_accessible", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_image_size_gb", AsyncMock(return_value=None)
    )
    await orchestrator._run_single_spotcheck(
        _cfg(),
        batch_api=object(),
        core_api=object(),
        target=_target(challenge_id="c-size-infra"),
    )

    # 3. Missing ground truth (infra failure, kept queued)
    monkeypatch.setattr(
        orchestrator, "fetch_image_size_gb", AsyncMock(return_value=5.0)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_ground_truth", AsyncMock(return_value=None)
    )
    await orchestrator._run_single_spotcheck(
        _cfg(),
        batch_api=object(),
        core_api=object(),
        target=_target(challenge_id="c-no-gt"),
    )

    index = json.loads(
        fake.objects[f"{DEFAULT_AUDIT_R2_PREFIX}/index.json"].decode("utf-8")
    )
    assert len(index) == 3
    by_challenge = {}
    for key in index:
        payload = json.loads(fake.objects[key].decode("utf-8"))[0]["payload"]
        by_challenge[payload["challenge_id"]] = payload["result"]

    assert by_challenge["c-digest"]["status"] == "FAIL"
    assert by_challenge["c-digest"]["reason"] == "invalid_image_digest"
    assert by_challenge["c-digest"]["blacklisted"] is True

    assert by_challenge["c-size-infra"]["status"] == "INFRA_FAILURE"
    assert by_challenge["c-size-infra"]["reason"] == "image_size_unavailable"
    assert by_challenge["c-size-infra"]["queued_for_retry"] is True
    assert by_challenge["c-size-infra"]["blacklisted"] is False

    assert by_challenge["c-no-gt"]["status"] == "INFRA_FAILURE"
    assert by_challenge["c-no-gt"]["reason"] == "missing_ground_truth"
    assert by_challenge["c-no-gt"]["queued_for_retry"] is True


@pytest.mark.asyncio
async def test_attempt_spotcheck_preserves_checker_result_payload(monkeypatch):
    fake_job = Mock()
    fake_job.metadata.name = "miner-job-1"
    fake_svc = Mock()
    fake_svc.metadata.name = "miner-svc-1"
    fake_checker = Mock()
    fake_checker.metadata.name = "checker-job-1"

    checker_payload = {
        "status": "PASS",
        "reason": "score_match",
        "spotcheck_score": 0.424305,
        "score_diff": 0.0,
        "elapsed_s": 1.23,
        "prediction_count": 5,
        "processing_time": 1.0,
    }
    monkeypatch.setattr(orchestrator, "build_miner_job", Mock(return_value=fake_job))
    monkeypatch.setattr(orchestrator, "build_miner_service", Mock(return_value=fake_svc))
    monkeypatch.setattr(orchestrator, "build_checker_job", Mock(return_value=fake_checker))
    monkeypatch.setattr(orchestrator, "create_miner_job", Mock())
    monkeypatch.setattr(orchestrator, "create_miner_service", Mock())
    monkeypatch.setattr(orchestrator, "wait_for_miner_ready", Mock(return_value=True))
    monkeypatch.setattr(orchestrator, "submit_job", Mock(return_value="checker-job-1"))
    monkeypatch.setattr(orchestrator, "wait_for_completion", Mock(return_value="Complete"))
    monkeypatch.setattr(
        orchestrator, "read_checker_result", Mock(return_value=checker_payload)
    )
    monkeypatch.setattr(orchestrator, "cleanup_job", Mock())
    monkeypatch.setattr(orchestrator, "cleanup_miner", Mock())

    outcome = await orchestrator._attempt_spotcheck(
        _cfg(),
        batch_api=object(),
        core_api=object(),
        target=_target(),
        ground_truth_json="[]",
    )

    assert outcome.reason is None
    assert outcome.checker_result == checker_payload


@pytest.mark.asyncio
async def test_blacklist_client_returns_bool(monkeypatch):
    assert (
        await blacklist_client.report_failed_spotcheck("", "5Hk", "reason", "tok")
        is False
    )

    orig_cls = httpx.AsyncClient

    def _make_async_client(status_code: int):
        transport = httpx.MockTransport(lambda _req: httpx.Response(status_code))

        def _factory(*_args, **_kwargs):
            return orig_cls(transport=transport)

        return _factory

    monkeypatch.setattr(httpx, "AsyncClient", _make_async_client(200))
    assert (
        await blacklist_client.report_failed_spotcheck(
            "https://bl.example", "5Hk", "reason", "tok"
        )
        is True
    )

    monkeypatch.setattr(httpx, "AsyncClient", _make_async_client(500))
    assert (
        await blacklist_client.report_failed_spotcheck(
            "https://bl.example", "5Hk", "reason", "tok"
        )
        is False
    )


@pytest.mark.asyncio
async def test_corrupt_json_index_containing_not_found_is_not_overwritten():
    index_key = f"{DEFAULT_AUDIT_R2_PREFIX}/index.json"
    corrupt_html = b"<html>404 Not Found - upstream proxy glitch</html>"
    fake = _FakeR2Client({index_key: corrupt_html})

    result = await audit_client.publish_spotcheck_audit(
        _cfg(),
        _target(),
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
        client_factory=_make_client_factory(fake),
    )

    assert result is None
    assert fake.objects[index_key] == corrupt_html


@pytest.mark.asyncio
async def test_invalid_r2_account_id_is_rejected_without_raising():
    result = await audit_client.publish_spotcheck_audit(
        _cfg(audit_r2_account_id="evil.example.com/path#"),
        _target(),
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
    )
    assert result is None


@pytest.mark.asyncio
async def test_r2_outage_does_not_block_blacklisting_or_dequeue(monkeypatch):
    class _BrokenR2Client:
        async def put_object(self, **_kwargs):
            raise RuntimeError("R2 outage")

    @asynccontextmanager
    async def _broken_factory(_cfg):
        yield _BrokenR2Client()

    monkeypatch.setattr(audit_client, "_create_r2_client", _broken_factory)
    report = AsyncMock(return_value=True)
    remove = AsyncMock(return_value=True)
    monkeypatch.setattr(orchestrator, "report_failed_spotcheck", report)
    monkeypatch.setattr(orchestrator, "remove_completed_spotcheck", remove)

    await orchestrator._run_single_spotcheck(
        _cfg(),
        batch_api=object(),
        core_api=object(),
        target=_target(image_digest=""),
    )

    report.assert_awaited_once()
    remove.assert_awaited_once()


def test_load_config_falls_back_to_repo_r2_and_central_env_vars(monkeypatch):
    for var in (
        "SPOTCHECK_AUDIT_R2_BUCKET",
        "AUDIT_R2_BUCKET",
        "SCOREVISION_BUCKET",
        "R2_BUCKET",
        "SPOTCHECK_AUDIT_R2_ACCOUNT_ID",
        "AUDIT_R2_ACCOUNT_ID",
        "CENTRAL_R2_ACCOUNT_ID",
        "R2_ACCOUNT_ID",
        "SPOTCHECK_AUDIT_R2_WRITE_ACCESS_KEY_ID",
        "AUDIT_R2_WRITE_ACCESS_KEY_ID",
        "CENTRAL_R2_WRITE_ACCESS_KEY_ID",
        "R2_WRITE_ACCESS_KEY_ID",
        "SPOTCHECK_AUDIT_R2_WRITE_SECRET_ACCESS_KEY",
        "AUDIT_R2_WRITE_SECRET_ACCESS_KEY",
        "CENTRAL_R2_WRITE_SECRET_ACCESS_KEY",
        "R2_WRITE_SECRET_ACCESS_KEY",
        "SPOTCHECK_AUDIT_R2_PREFIX",
    ):
        monkeypatch.delenv(var, raising=False)

    for key, value in {
        "RUNNER_IMAGE": "runner:latest",
        "SPOTCHECK_API_URL": "https://spotcheck.example",
        "GT_API_URL": "https://gt.example",
        "BLACKLIST_API_URL": "https://blacklist.example",
        "SPOTCHECK_AUTH_TOKEN": "auth",
        "R2_BUCKET": "prod-r2-bucket",
        "R2_ACCOUNT_ID": "prod-acct",
        "R2_WRITE_ACCESS_KEY_ID": "prod-ak",
        "R2_WRITE_SECRET_ACCESS_KEY": "prod-sk",
    }.items():
        monkeypatch.setenv(key, value)

    cfg = load_config()
    assert cfg.audit_r2_bucket == "prod-r2-bucket"
    assert cfg.audit_r2_account_id == "prod-acct"
    assert cfg.audit_r2_access_key_id == "prod-ak"
    assert cfg.audit_r2_secret_access_key == "prod-sk"
    assert audit_client.is_audit_r2_configured(cfg) is True

    monkeypatch.setenv("SCOREVISION_BUCKET", "central-bucket")
    monkeypatch.setenv("CENTRAL_R2_ACCOUNT_ID", "central-acct")
    cfg_central = load_config()
    assert cfg_central.audit_r2_bucket == "central-bucket"
    assert cfg_central.audit_r2_account_id == "central-acct"


@pytest.mark.asyncio
async def test_overlapping_cronjob_index_updates_preserve_all_keys():
    fake = _FakeR2Client()
    barrier_hits = 0
    both_read = asyncio.Event()
    orig_get = fake.get_object

    async def _synchronized_get(*, Bucket: str, Key: str):
        nonlocal barrier_hits
        barrier_hits += 1
        try:
            return await orig_get(Bucket=Bucket, Key=Key)
        finally:
            if barrier_hits <= 2:
                if barrier_hits == 2:
                    both_read.set()
                await both_read.wait()

    fake.get_object = _synchronized_get  # type: ignore[method-assign]
    cfg = _cfg()

    # Race 1: two overlapping CronJobs create index.json at the same time (If-None-Match: *)
    k1, k2 = await asyncio.gather(
        audit_client.publish_spotcheck_audit(
            cfg,
            _target(challenge_id="race-init-1"),
            status="PASS",
            passed=True,
            reason="score_match",
            blacklisted=False,
            queued_for_retry=False,
            attempts=1,
            client_factory=_make_client_factory(fake),
        ),
        audit_client.publish_spotcheck_audit(
            cfg,
            _target(challenge_id="race-init-2"),
            status="PASS",
            passed=True,
            reason="score_match",
            blacklisted=False,
            queued_for_retry=False,
            attempts=1,
            client_factory=_make_client_factory(fake),
        ),
    )

    assert k1 is not None and k2 is not None
    assert fake.conflict_count >= 1

    # Race 2: two overlapping CronJobs read the same existing ETag and update concurrently (If-Match)
    barrier_hits = 0
    both_read = asyncio.Event()
    k3, k4 = await asyncio.gather(
        audit_client.publish_spotcheck_audit(
            cfg,
            _target(challenge_id="race-update-3"),
            status="FAIL",
            passed=False,
            reason="spotcheck_score_mismatch",
            blacklisted=True,
            queued_for_retry=False,
            attempts=1,
            client_factory=_make_client_factory(fake),
        ),
        audit_client.publish_spotcheck_audit(
            cfg,
            _target(challenge_id="race-update-4"),
            status="FAIL",
            passed=False,
            reason="spotcheck_timeout",
            blacklisted=True,
            queued_for_retry=False,
            attempts=1,
            client_factory=_make_client_factory(fake),
        ),
    )

    assert k3 is not None and k4 is not None
    assert fake.conflict_count >= 2
    index_key = f"{DEFAULT_AUDIT_R2_PREFIX}/index.json"
    index = json.loads(fake.objects[index_key].decode("utf-8"))
    assert index == sorted([k1, k2, k3, k4])


@pytest.mark.asyncio
async def test_failed_dequeue_marks_queued_for_retry_true(monkeypatch):
    fake = _FakeR2Client()
    monkeypatch.setattr(
        audit_client, "_create_r2_client", _make_client_factory(fake)
    )
    monkeypatch.setattr(
        orchestrator, "check_image_accessible", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_image_size_gb", AsyncMock(return_value=9.5)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_ground_truth", AsyncMock(return_value={"frames": []})
    )
    monkeypatch.setattr(
        orchestrator,
        "_attempt_spotcheck",
        AsyncMock(
            return_value=orchestrator.SpotcheckAttemptResult(
                reason=None,
                checker_result={"status": "PASS", "reason": "score_match"},
            )
        ),
    )
    monkeypatch.setattr(
        orchestrator, "remove_completed_spotcheck", AsyncMock(return_value=False)
    )

    await orchestrator._run_single_spotcheck(
        _cfg(),
        batch_api=object(),
        core_api=object(),
        target=_target(challenge_id="dequeue-fail-pass"),
    )

    # Also verify on a FAIL path when remove_completed_spotcheck fails
    monkeypatch.setattr(
        orchestrator, "report_failed_spotcheck", AsyncMock(return_value=True)
    )
    await orchestrator._run_single_spotcheck(
        _cfg(),
        batch_api=object(),
        core_api=object(),
        target=_target(challenge_id="dequeue-fail-digest", image_digest=""),
    )

    index = json.loads(
        fake.objects[f"{DEFAULT_AUDIT_R2_PREFIX}/index.json"].decode("utf-8")
    )
    by_challenge = {
        json.loads(fake.objects[k].decode("utf-8"))[0]["payload"]["challenge_id"]: json.loads(
            fake.objects[k].decode("utf-8")
        )[0]["payload"]["result"]
        for k in index
    }
    assert by_challenge["dequeue-fail-pass"]["passed"] is True
    assert by_challenge["dequeue-fail-pass"]["queued_for_retry"] is True
    assert by_challenge["dequeue-fail-digest"]["passed"] is False
    assert by_challenge["dequeue-fail-digest"]["blacklisted"] is True
    assert by_challenge["dequeue-fail-digest"]["queued_for_retry"] is True


@pytest.mark.asyncio
async def test_real_aiobotocore_signs_conditional_if_match_header():
    seen: dict[str, bytes] = {}
    async with audit_client._create_r2_client(_cfg()) as client:
        def _capture(request, **_kwargs):
            seen["if_match"] = request.headers.get("If-Match", b"")
            seen["auth"] = request.headers.get("Authorization", b"")
            raise RuntimeError("stop-before-network")

        client.meta.events.register(
            "before-send.s3.PutObject", _capture, unique_id="test-capture"
        )
        try:
            with pytest.raises(RuntimeError, match="stop-before-network"):
                await audit_client._put_conditional_object(
                    client,
                    bucket="scorevision-public",
                    key="manako/audit_private_container_spotcheck/index.json",
                    body="[]",
                    content_type="application/json",
                    timeout_s=5.0,
                    if_match='"etag-abc"',
                )
        finally:
            client.meta.events.unregister(
                "before-send.s3.PutObject", unique_id="test-capture"
            )

    assert seen["if_match"] == b'"etag-abc"'
    assert b"if-match" in seen["auth"].lower()


@pytest.mark.asyncio
async def test_missing_etag_skips_unconditional_index_overwrite():
    index_key = f"{DEFAULT_AUDIT_R2_PREFIX}/index.json"
    original = b'["existing/key.json"]'

    class _NoEtagClient(_FakeR2Client):
        async def get_object(self, *, Bucket: str, Key: str):
            body = _FakeBody(self.objects[Key])
            self.bodies.append(body)
            return {"Body": body}

    fake = _NoEtagClient({index_key: original})
    result = await audit_client.publish_spotcheck_audit(
        _cfg(),
        _target(),
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
        client_factory=_make_client_factory(fake),
    )

    assert result is None
    assert fake.objects[index_key] == original
    assert all(body.closed for body in fake.bodies)


@pytest.mark.asyncio
async def test_client_without_conditional_put_support_fails_safely():
    class _UnconditionalOnlyClient:
        def __init__(self):
            self.keys: list[str] = []

        async def get_object(self, *, Bucket: str, Key: str):
            raise _NotFoundError()

        async def put_object(self, *, Bucket: str, Key: str, Body: str, ContentType: str = ""):
            self.keys.append(Key)

    fake = _UnconditionalOnlyClient()

    @asynccontextmanager
    async def _factory(_cfg):
        yield fake

    result = await audit_client.publish_spotcheck_audit(
        _cfg(),
        _target(),
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
        client_factory=_factory,
    )

    assert result is None
    assert not any(k.endswith("/index.json") for k in fake.keys)


def test_error_classifiers_trust_explicit_s3_error_code():
    class _S3Error(Exception):
        def __init__(self, msg: str, code: str, status: int):
            super().__init__(msg)
            self.response = {
                "Error": {"Code": code},
                "ResponseMetadata": {"HTTPStatusCode": status},
            }

    assert audit_client._is_not_found_error(_S3Error("Not Found", "NoSuchBucket", 404)) is False
    assert audit_client._is_not_found_error(_S3Error("Role Not Found", "AccessDenied", 403)) is False
    assert audit_client._is_not_found_error(_S3Error("missing", "NoSuchKey", 404)) is True
    assert (
        audit_client._is_precondition_failed_error(
            _S3Error("PreconditionFailed text", "AccessDenied", 403)
        )
        is False
    )
    assert (
        audit_client._is_precondition_failed_error(
            _S3Error("conflict", "PreconditionFailed", 412)
        )
        is True
    )


def test_audit_key_handles_non_finite_timestamp():
    k_nan = audit_client.build_spotcheck_audit_key(
        DEFAULT_AUDIT_R2_PREFIX, "c1", "5Hk", timestamp=float("nan")
    )
    k_inf = audit_client.build_spotcheck_audit_key(
        DEFAULT_AUDIT_R2_PREFIX, "c1", "5Hk", timestamp=float("inf")
    )
    assert k_nan.endswith(".json") and "nan" not in k_nan.lower()
    assert k_inf.endswith(".json") and "inf" not in k_inf.lower()


@pytest.mark.asyncio
async def test_whitespace_config_and_hyphen_account_id_rejected():
    assert audit_client.is_audit_r2_configured(_cfg(audit_r2_bucket="   ")) is False
    result = await audit_client.publish_spotcheck_audit(
        _cfg(audit_r2_account_id="-leading-hyphen"),
        _target(),
        status="PASS",
        passed=True,
        reason="score_match",
        blacklisted=False,
        queued_for_retry=False,
        attempts=1,
    )
    assert result is None
