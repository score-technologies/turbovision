import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from scorevision.spotcheck.orchestrator import miner_registry
from scorevision.spotcheck.orchestrator.config import SpotcheckConfig
from scorevision.spotcheck.orchestrator.job_factory import (
    build_checker_job,
    build_miner_job,
)
from scorevision.utils import docker_hub

VALID_DIGEST = "sha256:" + "a" * 64
ALT_DIGEST = "sha256:" + "b" * 64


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


@pytest.mark.asyncio
async def test_miner_registry_ignores_trailing_non_private_commitments(monkeypatch):
    class _FakeSubtensor:
        def __init__(self, network: str):
            self.network = network

        async def metagraph(self, _netuid: int):
            return SimpleNamespace(hotkeys=["hk-evader", "hk-digest-only", "hk-public"])

    async def _fake_commitments(_subtensor, _netuid: int):
        return {
            "hk-evader": [
                (
                    100,
                    json.dumps(
                        {
                            "role": "miner",
                            "track": "private",
                            "element_id": "football",
                            "image_repo": "ghcr.io/evader/older",
                            "image_tag": "v1",
                            "image_digest": VALID_DIGEST,
                        }
                    ),
                ),
                (
                    150,
                    json.dumps(
                        {
                            "role": "miner",
                            "track": "private",
                            "element_id": "football",
                            "image_repo": "ghcr.io/evader/latest",
                            "image_tag": "v2",
                            "image_digest": ALT_DIGEST,
                        }
                    ),
                ),
                (
                    200,
                    json.dumps({"role": "miner", "track": "public", "slug": "decoy"}),
                ),
                (210, "not-valid-json"),
            ],
            "hk-digest-only": [
                (
                    120,
                    json.dumps(
                        {
                            "role": "miner",
                            "track": "private",
                            "element_id": "football",
                            "image_repo": "ghcr.io/pinned/miner",
                            "image_digest": VALID_DIGEST,
                        }
                    ),
                ),
            ],
            "hk-public": [
                (90, json.dumps({"role": "miner", "track": "public"})),
            ],
        }

    monkeypatch.setattr(miner_registry.bt, "AsyncSubtensor", _FakeSubtensor)
    monkeypatch.setattr(miner_registry, "get_all_revealed_commitments", _fake_commitments)

    miners = await miner_registry.fetch_registered_miners(44, "finney")

    assert set(miners.keys()) == {"hk-evader", "hk-digest-only"}
    assert miners["hk-evader"].image_repo == "ghcr.io/evader/latest"
    assert miners["hk-evader"].image_tag == "v2"
    assert miners["hk-evader"].image_digest == ALT_DIGEST
    assert miners["hk-digest-only"].image_repo == "ghcr.io/pinned/miner"
    assert miners["hk-digest-only"].image_tag == ""
    assert miners["hk-digest-only"].image_digest == VALID_DIGEST


def test_parse_private_commitment_rejects_validator_role_and_non_dict():
    assert miner_registry._parse_private_commitment("[]") is None
    assert (
        miner_registry._parse_private_commitment(
            json.dumps(
                {
                    "role": "validator",
                    "track": "private",
                    "image_repo": "ghcr.io/x/y",
                    "image_digest": VALID_DIGEST,
                }
            )
        )
        is None
    )


@pytest.mark.asyncio
async def test_oci_image_index_resolves_amd64_child_layer_sizes(monkeypatch):
    amd64_digest = "sha256:" + "1" * 64
    attestation_digest = "sha256:" + "2" * 64
    layer_bytes = 40 * docker_hub.BYTES_PER_GB

    index_manifest = {
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "digest": amd64_digest,
                "size": 2048,
                "platform": {"architecture": "amd64", "os": "linux"},
            },
            {
                "digest": attestation_digest,
                "size": 1024,
                "platform": {"architecture": "unknown", "os": "unknown"},
                "annotations": {"vnd.docker.reference.type": "attestation-manifest"},
            },
        ],
    }
    child_manifest = {
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {"size": 4096},
        "layers": [{"size": layer_bytes}],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(f"/manifests/{VALID_DIGEST}"):
            return httpx.Response(200, json=index_manifest, request=request)
        if request.url.path.endswith(f"/manifests/{amd64_digest}"):
            return httpx.Response(200, json=child_manifest, request=request)
        raise AssertionError(f"Unexpected manifest fetch: {request.url}")

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        docker_hub.httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(*args, transport=transport, **kwargs),
    )
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="registry-token"))

    size_gb = await docker_hub.fetch_image_size_gb("org/bloated", VALID_DIGEST)

    assert size_gb is not None
    assert size_gb > 39.9
    assert docker_hub.exceeds_size_limit(size_gb, 30.0) is True


@pytest.mark.asyncio
async def test_oci_index_without_amd64_skips_attestation_and_uses_max_child_size(
    monkeypatch,
):
    arm64_digest = "sha256:" + "3" * 64
    attestation_digest = "sha256:" + "4" * 64

    index_manifest = {
        "mediaType": "application/vnd.docker.distribution.manifest.list.v2+json",
        "manifests": [
            {
                "digest": arm64_digest,
                "size": 1800,
                "platform": {"architecture": "arm64", "os": "linux"},
            },
            {
                "digest": attestation_digest,
                "size": 900,
                "platform": {"architecture": "unknown", "os": "unknown"},
                "annotations": {"vnd.docker.reference.type": "attestation-manifest"},
            },
        ],
    }
    arm64_manifest = {
        "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
        "config": {"size": 2048},
        "layers": [{"size": 12 * docker_hub.BYTES_PER_GB}],
    }

    fetched: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        fetched.append(request.url.path)
        if request.url.path.endswith(f"/manifests/{VALID_DIGEST}"):
            return httpx.Response(200, json=index_manifest, request=request)
        if request.url.path.endswith(f"/manifests/{arm64_digest}"):
            return httpx.Response(200, json=arm64_manifest, request=request)
        raise AssertionError(f"Should not fetch attestation manifest: {request.url}")

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        docker_hub.httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(*args, transport=transport, **kwargs),
    )
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="registry-token"))

    size_gb = await docker_hub.fetch_image_size_gb("org/arm-only", VALID_DIGEST)

    assert size_gb is not None
    assert 11.9 < size_gb < 12.1
    assert docker_hub.exceeds_size_limit(size_gb, 30.0) is False
    assert all(not path.endswith(attestation_digest) for path in fetched)


def test_miner_job_removes_spotcheck_mode_and_disables_service_links():
    cfg = _spotcheck_config()
    job = build_miner_job(
        cfg,
        spotcheck_id="abcd1234",
        image_repo="ghcr.io/example/miner",
        image_tag="v1",
        image_digest=VALID_DIGEST,
        miner_hotkey="5MinerHotkey1234567890",
    )

    pod_spec = job.spec.template.spec
    container = pod_spec.containers[0]
    env_map = {e.name: e.value for e in container.env}

    assert "SPOTCHECK_MODE" not in env_map
    assert env_map["NETUID"] == "44"
    assert env_map["VERIFY_ENABLED"] == "false"
    assert env_map["BLACKLIST_ENABLED"] == "false"
    assert container.image == f"ghcr.io/example/miner@{VALID_DIGEST}"
    assert container.image_pull_policy == "Always"
    assert container.security_context.seccomp_profile.type == "RuntimeDefault"
    assert pod_spec.automount_service_account_token is False
    assert pod_spec.enable_service_links is False


def test_checker_job_hardens_pod_and_disables_service_links():
    cfg = _spotcheck_config()
    job = build_checker_job(
        cfg,
        spotcheck_id="abcd1234",
        challenge_id="chal-1",
        video_url="http://video-proxy/v.mp4",
        ground_truth_json="[]",
        original_score=0.9,
        miner_hotkey="5MinerHotkey1234567890",
    )

    pod_spec = job.spec.template.spec
    container = pod_spec.containers[0]

    assert pod_spec.automount_service_account_token is False
    assert pod_spec.enable_service_links is False
    assert container.security_context.allow_privilege_escalation is False
    assert container.security_context.read_only_root_filesystem is True
    assert container.security_context.capabilities.drop == ["ALL"]
    assert container.security_context.seccomp_profile.type == "RuntimeDefault"


@pytest.mark.asyncio
async def test_spotcheck_loop_falls_back_to_miner_digest_when_result_omits_it(
    monkeypatch,
):
    from scorevision.validator.central.private_track import runner as pt_runner
    from scorevision.validator.central.private_track.registry import (
        RegisteredMiner as PrivateMiner,
    )

    pushed = []

    class _StopLoop(BaseException):
        pass

    class _FakeSubtensor:
        async def metagraph(self, _netuid: int):
            return SimpleNamespace(coldkeys=["5Coldkey0"])

    miner = PrivateMiner(
        uid=0,
        hotkey="5MinerHotkey0",
        ip="93.184.216.34",
        port=8000,
        image_repo="ghcr.io/org/miner",
        image_tag="v1",
        image_digest=VALID_DIGEST,
        commit_block=100,
    )

    monkeypatch.setattr(
        pt_runner,
        "get_settings",
        lambda: SimpleNamespace(
            BITTENSOR_WALLET_COLD="cold",
            BITTENSOR_WALLET_HOT="hot",
            BLACKLIST_API_URL="",
            SCOREVISION_NETUID=44,
            PRIVATE_SPOTCHECK_INTERVAL_S=1,
        ),
    )
    monkeypatch.setattr(pt_runner, "load_hotkey_keypair", lambda *a: object())
    monkeypatch.setattr(pt_runner, "get_subtensor", AsyncMock(return_value=_FakeSubtensor()))
    monkeypatch.setattr(pt_runner, "fetch_blacklisted_hotkeys", AsyncMock(return_value=set()))
    monkeypatch.setattr(pt_runner, "get_registered_miners", AsyncMock(return_value=[miner]))
    monkeypatch.setattr(
        pt_runner,
        "_fetch_recent_results",
        AsyncMock(
            return_value=[
                {
                    "miner_hotkey": miner.hotkey,
                    "challenge_id": "chal-99",
                    "video_url": "https://scoredata.me/clip.mp4",
                    "score": 0.75,
                    "image_repo": "",
                    "image_tag": "",
                    "image_digest": "",
                    "scoring_version": 1,
                }
            ]
        ),
    )
    monkeypatch.setattr(pt_runner, "_is_weight_eligible_result", lambda _r: True)
    monkeypatch.setattr(
        pt_runner,
        "_push_pending_spotcheck",
        AsyncMock(side_effect=lambda sc, _kp: pushed.append(sc)),
    )
    monkeypatch.setattr(pt_runner.asyncio, "sleep", AsyncMock(side_effect=_StopLoop()))

    with pytest.raises(_StopLoop):
        await pt_runner.spotcheck_loop()

    assert len(pushed) == 1
    assert pushed[0].miner_image_repo == "ghcr.io/org/miner"
    assert pushed[0].miner_image_tag == "v1"
    assert pushed[0].miner_image_digest == VALID_DIGEST
