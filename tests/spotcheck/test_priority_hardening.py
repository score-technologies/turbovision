from unittest.mock import AsyncMock, Mock

import httpx
import pytest

import scorevision.spotcheck.orchestrator.main as orchestrator
import scorevision.spotcheck.runner.main as runner
import scorevision.validator.central.private_track.miners as live_miners
from scorevision.spotcheck.orchestrator.config import SpotcheckConfig
from scorevision.spotcheck.orchestrator.job_factory import _build_image_reference
from scorevision.spotcheck.runner.config import RunnerConfig
from scorevision.spotcheck.runner.miner_client import (
    LARGE_RESPONSE_BYTES,
    ResponseTooLargeError,
    _post_with_size_limit,
)
from scorevision.utils.schemas import ChallengeResponse, FramePrediction
from scorevision.validator.central.private_track.challenges import Challenge
from scorevision.validator.central.private_track.registry import RegisteredMiner


def _spotcheck_config(**overrides) -> SpotcheckConfig:
    values = {
        "namespace": "spotcheck",
        "runner_image": "runner:latest",
        "ghcr_secret": "ghcr",
        "ghcr_token": "token",
        "runner_image_secret": "runner-secret",
        "match_threshold": "0.98",
        "miner_timeout_s": "30",
        "job_active_deadline_s": 600,
        "job_ttl_after_finished_s": 300,
        "spotcheck_api_url": "https://spotcheck.example",
        "gt_api_url": "https://ground-truth.example",
        "blacklist_api_url": "https://blacklist.example",
        "netuid": 44,
        "subtensor_network": "finney",
        "allowed_video_domains": "scoredata.me",
        "max_image_size_gb": 30.0,
        "miner_ready_timeout_s": 720,
        "max_spotcheck_retries": 1,
        "max_spotchecks_per_run": 20,
        "auth_token": "auth",
        "test_mode": False,
    }
    values.update(overrides)
    return SpotcheckConfig(**values)


def _target() -> dict:
    return {
        "miner_hotkey": "5MinerHotkey",
        "challenge_id": "challenge-1",
        "image_repo": "ghcr.io/example/miner",
        "image_tag": "v1",
        "image_digest": "sha256:" + "a" * 64,
        "original_score": 0.9,
        "video_url": "https://scoredata.me/video.mp4",
    }


def _registered_miner(ip: str, port: int = 8000) -> RegisteredMiner:
    return RegisteredMiner(
        uid=1,
        hotkey="5MinerHotkey",
        ip=ip,
        port=port,
        image_repo="ghcr.io/example/miner",
        image_tag="v1",
        image_digest="sha256:" + "a" * 64,
        commit_block=100,
    )


def _challenge() -> Challenge:
    return Challenge(
        challenge_id="challenge-1",
        video_url="https://scoredata.me/video.mp4",
        ground_truth=[FramePrediction(frame=1, action="pass")],
    )


@pytest.mark.parametrize(
    "ip",
    ["127.0.0.1", "10.0.0.1", "169.254.169.254", "::1", "not-an-ip"],
)
def test_miner_challenge_url_rejects_non_public_destinations(ip):
    with pytest.raises(ValueError):
        live_miners._miner_challenge_url(_registered_miner(ip))


def test_miner_challenge_url_accepts_public_ip():
    assert (
        live_miners._miner_challenge_url(_registered_miner("93.184.216.34"))
        == "http://93.184.216.34:8000/challenge"
    )


@pytest.mark.asyncio
async def test_private_miner_ip_is_rejected_before_request_signing(monkeypatch):
    signer = Mock()
    monkeypatch.setattr(live_miners, "build_signed_headers", signer)

    attempt = await live_miners.send_challenge(
        _registered_miner("169.254.169.254"),
        _challenge(),
        hotkey=object(),
    )

    assert attempt.response is None
    assert attempt.timed_out is True
    signer.assert_not_called()


@pytest.mark.asyncio
async def test_live_response_must_match_requested_challenge_id(monkeypatch):
    response = httpx.Response(
        200,
        json={
            "challenge_id": "replayed-challenge",
            "predictions": [{"frame": 1, "action": "pass"}],
            "processing_time": 0.1,
        },
        request=httpx.Request("POST", "http://93.184.216.34:8000/challenge"),
    )
    monkeypatch.setattr(
        live_miners,
        "_post_with_size_limit",
        AsyncMock(return_value=(response, bytearray(response.content))),
    )
    monkeypatch.setattr(live_miners, "build_signed_headers", Mock(return_value={}))

    attempt = await live_miners.send_challenge(
        _registered_miner("93.184.216.34"),
        _challenge(),
        hotkey=object(),
    )

    assert attempt.response is None
    assert attempt.timed_out is True


def test_rewrite_video_url_validates_original_domain():
    allowed = frozenset({"scoredata.me"})

    assert (
        orchestrator._rewrite_video_url(
            "https://scoredata.me/path/video.mp4?token=abc",
            allowed,
        )
        == "http://video-proxy/path/video.mp4?token=abc"
    )

    with pytest.raises(ValueError):
        orchestrator._rewrite_video_url(
            "https://scoredata.me.attacker.example/video.mp4",
            allowed,
        )


class _OversizedStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b"x" * (LARGE_RESPONSE_BYTES // 2)
        yield b"x" * (LARGE_RESPONSE_BYTES // 2 + 1)


@pytest.mark.asyncio
async def test_spotcheck_rejects_declared_oversized_response():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-length": str(LARGE_RESPONSE_BYTES + 1)},
            request=request,
        )
    )
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(ResponseTooLargeError):
            await _post_with_size_limit(client, "https://miner/challenge", {}, {})


@pytest.mark.asyncio
async def test_spotcheck_accepts_response_within_size_limit():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"status": "ok"},
            request=request,
        )
    )
    async with httpx.AsyncClient(transport=transport) as client:
        response = await _post_with_size_limit(
            client,
            "https://miner/challenge",
            {},
            {},
        )

    assert response.json() == {"status": "ok"}


@pytest.mark.asyncio
async def test_spotcheck_rejects_chunked_oversized_response():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, stream=_OversizedStream(), request=request)
    )
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(ResponseTooLargeError):
            await _post_with_size_limit(client, "https://miner/challenge", {}, {})


@pytest.mark.asyncio
async def test_spotcheck_response_must_match_requested_challenge_id(monkeypatch):
    cfg = RunnerConfig(
        challenge_id="challenge-1",
        video_url="http://video-proxy/video.mp4",
        ground_truth=[FramePrediction(frame=1, action="pass")],
        original_score=1.0,
        miner_hotkey="5MinerHotkey",
        match_threshold=0.98,
        miner_timeout_s=30.0,
        allowed_video_domains=frozenset({"video-proxy"}),
        miner_url="http://miner:8000",
    )
    emitted = Mock()
    score_predictions = Mock()
    monkeypatch.setattr(runner, "wait_for_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(
        runner,
        "send_challenge",
        AsyncMock(
            return_value=(
                ChallengeResponse(
                    challenge_id="replayed-challenge",
                    predictions=[FramePrediction(frame=1, action="pass")],
                    processing_time=0.1,
                ),
                0.1,
                False,
            )
        ),
    )
    monkeypatch.setattr(runner, "emit", emitted)
    monkeypatch.setattr(runner, "score_predictions", score_predictions)

    with pytest.raises(SystemExit) as exc_info:
        await runner.run(cfg)

    assert exc_info.value.code == 1
    assert emitted.call_args.args[0]["reason"] == "challenge_id_mismatch"
    score_predictions.assert_not_called()


async def _run_failure_path(monkeypatch, reason: str):
    attempt = AsyncMock(return_value=reason)
    report = AsyncMock(return_value=True)
    remove = AsyncMock(return_value=True)
    monkeypatch.setattr(
        orchestrator, "check_image_accessible", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_image_size_gb", AsyncMock(return_value=1.0)
    )
    monkeypatch.setattr(
        orchestrator, "fetch_ground_truth", AsyncMock(return_value={"ok": True})
    )
    monkeypatch.setattr(orchestrator, "_attempt_spotcheck", attempt)
    monkeypatch.setattr(orchestrator, "_is_gpu_preemption", Mock(return_value=False))
    monkeypatch.setattr(orchestrator, "report_failed_spotcheck", report)
    monkeypatch.setattr(orchestrator, "remove_completed_spotcheck", remove)

    await orchestrator._run_single_spotcheck(
        _spotcheck_config(),
        batch_api=object(),
        core_api=object(),
        target=_target(),
    )
    return attempt, report, remove


@pytest.mark.asyncio
async def test_repeated_container_readiness_failure_is_reported(monkeypatch):
    attempt, report, remove = await _run_failure_path(monkeypatch, "miner_not_ready")

    assert attempt.await_count == 2
    report.assert_awaited_once()
    assert report.await_args.args[2] == "miner_not_ready"
    remove.assert_awaited_once()


@pytest.mark.asyncio
async def test_infrastructure_failure_remains_queued_after_retries(monkeypatch):
    attempt, report, remove = await _run_failure_path(
        monkeypatch, "infrastructure_failure"
    )

    assert attempt.await_count == 2
    report.assert_not_awaited()
    remove.assert_not_awaited()


@pytest.mark.parametrize("image_digest", ["", "sha256:abc123", "latest"])
def test_spotcheck_image_reference_never_falls_back_to_mutable_tag(image_digest):
    with pytest.raises(ValueError):
        _build_image_reference("ghcr.io/example/miner", "latest", image_digest)


def test_spotcheck_image_reference_uses_valid_digest():
    digest = "sha256:" + "a" * 64

    assert (
        _build_image_reference("ghcr.io/example/miner", "ignored-tag", digest)
        == f"ghcr.io/example/miner@{digest}"
    )


@pytest.mark.asyncio
async def test_pending_spotcheck_with_invalid_digest_is_rejected(monkeypatch):
    report = AsyncMock(return_value=True)
    remove = AsyncMock(return_value=True)
    monkeypatch.setattr(orchestrator, "report_failed_spotcheck", report)
    monkeypatch.setattr(orchestrator, "remove_completed_spotcheck", remove)
    target = _target()
    target["image_digest"] = ""

    await orchestrator._run_single_spotcheck(
        _spotcheck_config(),
        batch_api=object(),
        core_api=object(),
        target=target,
    )

    report.assert_awaited_once()
    assert report.await_args.args[2] == "invalid_image_digest"
    remove.assert_awaited_once()


@pytest.mark.asyncio
async def test_unavailable_image_size_keeps_spotcheck_queued(monkeypatch):
    report = AsyncMock(return_value=True)
    remove = AsyncMock(return_value=True)
    attempt = AsyncMock()
    monkeypatch.setattr(orchestrator, "check_image_accessible", AsyncMock(return_value=True))
    monkeypatch.setattr(orchestrator, "fetch_image_size_gb", AsyncMock(return_value=None))
    monkeypatch.setattr(orchestrator, "report_failed_spotcheck", report)
    monkeypatch.setattr(orchestrator, "remove_completed_spotcheck", remove)
    monkeypatch.setattr(orchestrator, "_attempt_spotcheck", attempt)

    await orchestrator._run_single_spotcheck(
        _spotcheck_config(),
        batch_api=object(),
        core_api=object(),
        target=_target(),
    )

    report.assert_not_awaited()
    remove.assert_not_awaited()
    attempt.assert_not_awaited()


def test_spotcheck_timeout_defaults_match_live_timeout(monkeypatch):
    monkeypatch.delenv("MINER_TIMEOUT_S", raising=False)
    for key, value in {
        "RUNNER_IMAGE": "runner:latest",
        "SPOTCHECK_API_URL": "https://spotcheck.example",
        "GT_API_URL": "https://ground-truth.example",
        "BLACKLIST_API_URL": "https://blacklist.example",
        "SPOTCHECK_AUTH_TOKEN": "auth",
    }.items():
        monkeypatch.setenv(key, value)

    assert orchestrator.load_config().miner_timeout_s == "30"

    for key, value in {
        "CHALLENGE_ID": "challenge-1",
        "VIDEO_URL": "http://video-proxy/video.mp4",
        "GROUND_TRUTH_JSON": '[{"frame": 1, "action": "pass"}]',
        "ORIGINAL_SCORE": "1.0",
        "MINER_HOTKEY": "5MinerHotkey",
    }.items():
        monkeypatch.setenv(key, value)

    assert runner.load_config().miner_timeout_s == 30.0
