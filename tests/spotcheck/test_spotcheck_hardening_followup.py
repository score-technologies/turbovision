import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from scorevision.spotcheck.orchestrator import main as orchestrator
from scorevision.spotcheck.orchestrator import miner_registry
from scorevision.spotcheck.orchestrator.config import SpotcheckConfig
from scorevision.spotcheck.orchestrator.job_factory import (
    _build_image_reference,
    build_checker_job,
    build_miner_job,
    generate_spotcheck_id,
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
async def test_miner_registry_enforces_latest_valid_commit_registration_and_digest(
    monkeypatch,
):
    class _FakeSubtensor:
        def __init__(self, network: str):
            self.network = network

        async def metagraph(self, _netuid: int):
            return SimpleNamespace(
                hotkeys=[
                    "hk-evader",
                    "hk-digest-only",
                    "hk-prereg",
                    "hk-tag-only",
                    "hk-evil-reg",
                    "hk-no-axon",
                ],
                block_at_registration=[100, 100, 200, 100, 100, 100],
                axons=[
                    SimpleNamespace(ip="93.184.216.34", port=8000),
                    SimpleNamespace(ip="93.184.216.35", port=8000),
                    SimpleNamespace(ip="93.184.216.36", port=8000),
                    SimpleNamespace(ip="93.184.216.37", port=8000),
                    SimpleNamespace(ip="93.184.216.38", port=8000),
                    SimpleNamespace(ip="0.0.0.0", port=0),
                ],
            )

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
                (200, json.dumps({"role": "miner", "track": "public", "slug": "decoy"})),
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
            "hk-prereg": [
                (
                    150,
                    json.dumps(
                        {
                            "role": "miner",
                            "track": "private",
                            "image_repo": "ghcr.io/stale/miner",
                            "image_digest": VALID_DIGEST,
                        }
                    ),
                ),
            ],
            "hk-tag-only": [
                (
                    150,
                    json.dumps(
                        {
                            "role": "miner",
                            "track": "private",
                            "image_repo": "ghcr.io/unpinned/miner",
                            "image_tag": "latest",
                        }
                    ),
                ),
            ],
            "hk-evil-reg": [
                (
                    150,
                    json.dumps(
                        {
                            "role": "miner",
                            "track": "private",
                            "image_repo": "evil.attacker.com/user/miner",
                            "image_digest": VALID_DIGEST,
                        }
                    ),
                ),
            ],
            "hk-no-axon": [
                (
                    150,
                    json.dumps(
                        {
                            "role": "miner",
                            "track": "private",
                            "image_repo": "ghcr.io/noaxon/miner",
                            "image_digest": VALID_DIGEST,
                        }
                    ),
                ),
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


def test_parse_private_commitment_rejects_validator_role_non_dict_and_non_ghcr():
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
    assert (
        miner_registry._parse_private_commitment(
            json.dumps(
                {
                    "role": "miner",
                    "track": "private",
                    "image_repo": "docker.io/library/ubuntu",
                    "image_digest": VALID_DIGEST,
                }
            )
        )
        is None
    )


@pytest.mark.parametrize(
    "bad_repo",
    [
        "",
        "evil.attacker.com/org/repo",
        "docker.io/library/ubuntu",
        "localhost:5000/org/repo",
        "ghcr.io/ghcr.io/org/repo",
        "ghcr.io/org/../escape",
        "ghcr.io/org/.",
        "single-segment",
    ],
)
def test_image_repo_validation_rejects_non_ghcr_or_malformed_repos(bad_repo):
    assert docker_hub.is_valid_image_repo(bad_repo) is False
    with pytest.raises(ValueError):
        _build_image_reference(bad_repo, "v1", VALID_DIGEST)


@pytest.mark.asyncio
async def test_oci_image_index_normalizes_ghcr_prefix_and_checks_all_amd64_variants(
    monkeypatch,
):
    small_amd64 = "sha256:" + "1" * 64
    large_amd64 = "sha256:" + "2" * 64
    attestation_digest = "sha256:" + "3" * 64

    index_manifest = {
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "digest": small_amd64,
                "size": 1024,
                "platform": {"architecture": "amd64", "os": "linux"},
            },
            {
                "digest": large_amd64,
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

    seen_paths: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        assert "/v2/ghcr.io/" not in request.url.path
        if request.url.path == f"/v2/org/bloated/manifests/{VALID_DIGEST}":
            return httpx.Response(200, json=index_manifest, request=request)
        if request.url.path == f"/v2/org/bloated/manifests/{small_amd64}":
            return httpx.Response(
                200,
                json={"config": {"size": 1024}, "layers": [{"size": 2 * docker_hub.BYTES_PER_GB}]},
                request=request,
            )
        if request.url.path == f"/v2/org/bloated/manifests/{large_amd64}":
            return httpx.Response(
                200,
                json={"config": {"size": 4096}, "layers": [{"size": 40 * docker_hub.BYTES_PER_GB}]},
                request=request,
            )
        raise AssertionError(f"Unexpected manifest fetch: {request.url}")

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        docker_hub.httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(*args, transport=transport, **kwargs),
    )
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="registry-token"))

    size_gb = await docker_hub.fetch_image_size_gb("ghcr.io/org/bloated", VALID_DIGEST)

    assert size_gb is not None
    assert size_gb > 39.9
    assert docker_hub.exceeds_size_limit(size_gb, 30.0) is True
    assert all(not p.endswith(attestation_digest) for p in seen_paths)


@pytest.mark.asyncio
async def test_oci_index_fail_closed_on_nested_depth_empty_index_and_negative_sizes(
    monkeypatch,
):
    child_index_digest = "sha256:" + "5" * 64
    grandchild_digest = "sha256:" + "6" * 64

    real_async_client = httpx.AsyncClient

    def _make_client(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            docker_hub.httpx,
            "AsyncClient",
            lambda *args, **kwargs: real_async_client(*args, transport=transport, **kwargs),
        )

    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))

    # 1. Nested index exceeding MAX_MANIFEST_INDEX_DEPTH (depth 2 -> raises InvalidManifestError)
    def _nested_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(VALID_DIGEST):
            return httpx.Response(
                200,
                json={
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [{"digest": child_index_digest}],
                },
                request=request,
            )
        if request.url.path.endswith(child_index_digest):
            return httpx.Response(
                200,
                json={
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [{"digest": grandchild_digest}],
                },
                request=request,
            )
        return httpx.Response(
            200,
            json={
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [{"digest": VALID_DIGEST}],
            },
            request=request,
        )

    _make_client(_nested_handler)
    with pytest.raises(docker_hub.InvalidManifestError):
        await docker_hub.fetch_image_size_gb("ghcr.io/org/nested", VALID_DIGEST)

    # 2. Empty manifests list -> raises InvalidManifestError
    _make_client(
        lambda req: httpx.Response(
            200,
            json={"mediaType": "application/vnd.oci.image.index.v1+json", "manifests": []},
            request=req,
        )
    )
    with pytest.raises(docker_hub.InvalidManifestError):
        await docker_hub.fetch_image_size_gb("ghcr.io/org/empty", VALID_DIGEST)

    # 3. Negative layer size -> raises InvalidManifestError
    _make_client(
        lambda req: httpx.Response(
            200,
            json={"layers": [{"size": -1000}], "config": {"size": 100}},
            request=req,
        )
    )
    with pytest.raises(docker_hub.InvalidManifestError):
        await docker_hub.fetch_image_size_gb("ghcr.io/org/negative", VALID_DIGEST)

    # 4. Child manifest HTTP 404 -> raises InvalidManifestError (not transient None)
    def _missing_child_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(VALID_DIGEST):
            return httpx.Response(
                200,
                json={
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [{"digest": child_index_digest}],
                },
                request=request,
            )
        return httpx.Response(404, text="not found", request=request)

    _make_client(_missing_child_handler)
    with pytest.raises(docker_hub.InvalidManifestError):
        await docker_hub.fetch_image_size_gb("ghcr.io/org/missing-child", VALID_DIGEST)

    # 5. Corrupt JSON -> raises InvalidManifestError
    _make_client(lambda req: httpx.Response(200, content=b"{not-json", request=req))
    with pytest.raises(docker_hub.InvalidManifestError):
        await docker_hub.fetch_image_size_gb("ghcr.io/org/corrupt", VALID_DIGEST)

    # 6. Decoy "layers" alongside "manifests" without mediaType still treated as index
    _make_client(
        lambda req: httpx.Response(
            200,
            json={"manifests": [], "layers": [{"size": 1}]},
            request=req,
        )
    )
    with pytest.raises(docker_hub.InvalidManifestError):
        await docker_hub.fetch_image_size_gb("ghcr.io/org/decoy", VALID_DIGEST)

    # 7. Attestation annotation on linux/amd64 descriptor CANNOT hide a 50 GB amd64 image
    spoofed_amd64 = "sha256:" + "7" * 64
    tiny_arm64 = "sha256:" + "8" * 64

    def _spoofed_attestation_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(VALID_DIGEST):
            return httpx.Response(
                200,
                json={
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [
                        {
                            "digest": spoofed_amd64,
                            "size": 1024,
                            "platform": {"architecture": "amd64", "os": "linux"},
                            "annotations": {"vnd.docker.reference.type": "attestation-manifest"},
                        },
                        {
                            "digest": tiny_arm64,
                            "size": 512,
                            "platform": {"architecture": "arm64", "os": "linux"},
                        },
                    ],
                },
                request=request,
            )
        if request.url.path.endswith(spoofed_amd64):
            return httpx.Response(
                200,
                json={"layers": [{"size": 50 * docker_hub.BYTES_PER_GB}], "config": {"size": 1024}},
                request=request,
            )
        raise AssertionError(f"Should have inspected spoofed amd64 first: {request.url}")

    _make_client(_spoofed_attestation_handler)
    spoof_size = await docker_hub.fetch_image_size_gb("ghcr.io/org/spoof-att", VALID_DIGEST)
    assert spoof_size is not None and spoof_size > 49.9

    # 8. Unhashable mediaType or non-dict platform/annotations -> InvalidManifestError (not None)
    for bad_manifest in [
        {"mediaType": [], "layers": [{"size": 10}]},
        {"manifests": [{"digest": spoofed_amd64, "platform": "bad"}]},
        {"manifests": [{"digest": spoofed_amd64, "annotations": ["bad"]}]},
    ]:
        _make_client(
            lambda req, payload=bad_manifest: httpx.Response(200, json=payload, request=req)
        )
        with pytest.raises(docker_hub.InvalidManifestError):
            await docker_hub.fetch_image_size_gb("ghcr.io/org/badtype", VALID_DIGEST)

    # 9. exceeds_size_limit(None, ...) fails closed
    assert docker_hub.exceeds_size_limit(None, 30.0) is True


@pytest.mark.asyncio
async def test_orchestrator_fails_closed_on_unknown_size_and_blacklists_invalid_manifest(
    monkeypatch,
):
    target = {
        "miner_hotkey": "5MinerHotkey1234567890",
        "challenge_id": "chal-1",
        "image_repo": "ghcr.io/org/miner",
        "image_tag": "v1",
        "image_digest": VALID_DIGEST,
        "original_score": 0.9,
        "video_url": "https://scoredata.me/v.mp4",
    }

    report = AsyncMock(return_value=True)
    remove = AsyncMock(return_value=True)
    gt_fetch = AsyncMock(return_value=[{"frame": 1, "action": "pass"}])
    monkeypatch.setattr(orchestrator, "check_image_accessible", AsyncMock(return_value=True))
    monkeypatch.setattr(orchestrator, "report_failed_spotcheck", report)
    monkeypatch.setattr(orchestrator, "remove_completed_spotcheck", remove)
    monkeypatch.setattr(orchestrator, "fetch_ground_truth", gt_fetch)

    # Transient None size -> skips without blacklisting and keeps queued (never pulls container)
    monkeypatch.setattr(orchestrator, "fetch_image_size_gb", AsyncMock(return_value=None))
    await orchestrator._run_single_spotcheck(_spotcheck_config(), object(), object(), target)
    report.assert_not_awaited()
    remove.assert_not_awaited()
    gt_fetch.assert_not_awaited()

    # Corrupt/nested manifest -> blacklists as invalid_image_manifest and clears queue
    monkeypatch.setattr(
        orchestrator,
        "fetch_image_size_gb",
        AsyncMock(side_effect=docker_hub.InvalidManifestError("nested")),
    )
    await orchestrator._run_single_spotcheck(_spotcheck_config(), object(), object(), target)
    report.assert_awaited_once()
    assert report.await_args.args[2] == "invalid_image_manifest"
    remove.assert_awaited_once()


def test_miner_and_checker_jobs_harden_pods_and_use_unique_ids():
    cfg = _spotcheck_config()
    id1 = generate_spotcheck_id("5Miner", "chal-1")
    id2 = generate_spotcheck_id("5Miner", "chal-1")
    assert len(id1) == 12
    assert id1 != id2

    miner_job = build_miner_job(
        cfg,
        spotcheck_id=id1,
        image_repo="org/miner",
        image_tag="v1",
        image_digest=VALID_DIGEST,
        miner_hotkey="5MinerHotkey1234567890",
    )
    miner_pod = miner_job.spec.template.spec
    miner_container = miner_pod.containers[0]
    env_map = {e.name: e.value for e in miner_container.env}

    assert "SPOTCHECK_MODE" not in env_map
    assert env_map["NETUID"] == "44"
    assert env_map["VERIFY_ENABLED"] == "false"
    assert env_map["BLACKLIST_ENABLED"] == "false"
    assert miner_container.image == f"ghcr.io/org/miner@{VALID_DIGEST}"
    assert miner_container.image_pull_policy == "Always"
    assert miner_container.security_context.seccomp_profile.type == "RuntimeDefault"
    assert miner_pod.automount_service_account_token is False
    assert miner_pod.enable_service_links is False

    checker_job = build_checker_job(
        cfg,
        spotcheck_id=id1,
        challenge_id="chal-1",
        video_url="http://video-proxy/v.mp4",
        ground_truth_json="[]",
        original_score=0.9,
        miner_hotkey="5MinerHotkey1234567890",
    )
    checker_pod = checker_job.spec.template.spec
    checker_container = checker_pod.containers[0]

    assert checker_pod.automount_service_account_token is False
    assert checker_pod.enable_service_links is False
    assert checker_container.security_context.run_as_non_root is True
    assert checker_container.security_context.run_as_user == 1000
    assert checker_container.security_context.allow_privilege_escalation is False
    assert checker_container.security_context.read_only_root_filesystem is True
    assert checker_container.security_context.capabilities.drop == ["ALL"]
    assert checker_container.security_context.seccomp_profile.type == "RuntimeDefault"


@pytest.mark.asyncio
async def test_spotcheck_loop_skips_unpinned_results_and_normalizes_username(monkeypatch):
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
        image_repo="ghcr.io/alice/miner",
        image_tag="v2",
        image_digest=ALT_DIGEST,
        commit_block=200,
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
                # Missing image_digest -> skip (never pair with newer miner digest)
                {
                    "miner_hotkey": miner.hotkey,
                    "challenge_id": "chal-old",
                    "video_url": "https://scoredata.me/old.mp4",
                    "score": 0.90,
                    "image_repo": "ghcr.io/alice/miner",
                    "image_digest": "",
                    "scoring_version": 1,
                },
                # Stripped public R2 shard (no video_url) with valid digest -> accepted!
                {
                    "miner_hotkey": miner.hotkey,
                    "challenge_id": "chal-stripped",
                    "score": 0.75,
                    "image_repo": "ghcr.io/alice/miner",
                    "image_tag": "v1",
                    "image_digest": VALID_DIGEST,
                    "scoring_version": 1,
                },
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
    assert pushed[0].challenge_id == "chal-stripped"
    assert pushed[0].challenge_url == ""
    assert pushed[0].miner_username == "alice"
    assert pushed[0].miner_image_digest == VALID_DIGEST


@pytest.mark.asyncio
async def test_oci_index_deduplicates_duplicate_child_digests(monkeypatch):
    child_digest = "sha256:" + "d" * 64
    child_fetches = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal child_fetches
        url = str(request.url)
        if "ghcr.io/token" in url:
            return httpx.Response(200, json={"token": "tok"})
        if url.endswith(f"/manifests/{VALID_DIGEST}"):
            return httpx.Response(
                200,
                json={
                    "schemaVersion": 2,
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [
                        {
                            "digest": child_digest,
                            "size": 1024,
                            "platform": {"os": "linux", "architecture": "arm64"},
                        }
                        for _ in range(25)
                    ],
                },
            )
        if url.endswith(f"/manifests/{child_digest}"):
            child_fetches += 1
            return httpx.Response(
                200,
                json={
                    "schemaVersion": 2,
                    "config": {"size": 1024},
                    "layers": [{"size": 2 * (1024**3)}],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        docker_hub.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, transport=transport, **kw),
    )

    size_gb = await docker_hub.fetch_image_size_gb("alice/dedup", VALID_DIGEST)
    assert size_gb == pytest.approx(2.0, abs=0.01)
    assert child_fetches == 1


@pytest.mark.asyncio
async def test_oci_index_rejects_excessive_fanout_and_cycles(monkeypatch):
    def _fanout_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "ghcr.io/token" in url:
            return httpx.Response(200, json={"token": "tok"})
        return httpx.Response(
            200,
            json={
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {
                        "digest": f"sha256:{i:064x}",
                        "size": 1024,
                        "platform": {"os": "linux", "architecture": f"arch{i}"},
                    }
                    for i in range(docker_hub.MAX_CHILD_MANIFESTS_PER_INDEX + 1)
                ],
            },
        )

    transport = httpx.MockTransport(_fanout_handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        docker_hub.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, transport=transport, **kw),
    )
    with pytest.raises(docker_hub.InvalidManifestError, match="too many child digests"):
        await docker_hub.fetch_image_size_gb("alice/fanout", VALID_DIGEST)

    def _cycle_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "ghcr.io/token" in url:
            return httpx.Response(200, json={"token": "tok"})
        if url.endswith(f"/manifests/{VALID_DIGEST}"):
            return httpx.Response(
                200,
                json={
                    "schemaVersion": 2,
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [
                        {
                            "digest": ALT_DIGEST,
                            "size": 1024,
                            "platform": {"os": "linux", "architecture": "amd64"},
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {
                        "digest": VALID_DIGEST,
                        "size": 1024,
                        "platform": {"os": "linux", "architecture": "amd64"},
                    }
                ],
            },
        )

    cycle_transport = httpx.MockTransport(_cycle_handler)
    monkeypatch.setattr(
        docker_hub.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, transport=cycle_transport, **kw),
    )
    with pytest.raises(docker_hub.InvalidManifestError, match="cyclic"):
        await docker_hub.fetch_image_size_gb("alice/cycle", VALID_DIGEST)


@pytest.mark.asyncio
async def test_oci_index_enforces_total_request_budget_and_traversal_timeout(monkeypatch):
    # 5 child indices x 5 grandchildren = 31 requests > MAX_TOTAL_MANIFEST_REQUESTS (16)
    def _budget_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "ghcr.io/token" in url:
            return httpx.Response(200, json={"token": "tok"})
        if url.endswith(f"/manifests/{VALID_DIGEST}"):
            return httpx.Response(
                200,
                json={
                    "schemaVersion": 2,
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [
                        {
                            "digest": f"sha256:{100 + i:064x}",
                            "size": 1024,
                            "platform": {"os": "linux", "architecture": f"arm{i}"},
                        }
                        for i in range(5)
                    ],
                },
            )
        if any(url.endswith(f"/manifests/sha256:{100 + i:064x}") for i in range(5)):
            idx = int(url.rsplit(":", 1)[1], 16) - 100
            return httpx.Response(
                200,
                json={
                    "schemaVersion": 2,
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [
                        {
                            "digest": f"sha256:{1000 + idx * 10 + j:064x}",
                            "size": 1024,
                            "platform": {"os": "linux", "architecture": f"sub{j}"},
                        }
                        for j in range(5)
                    ],
                },
            )
        return httpx.Response(
            200,
            json={"schemaVersion": 2, "config": {"size": 100}, "layers": [{"size": 1024}]},
        )

    transport = httpx.MockTransport(_budget_handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        docker_hub.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, transport=transport, **kw),
    )
    with pytest.raises(docker_hub.InvalidManifestError, match="request budget"):
        await docker_hub.fetch_image_size_gb("alice/nested-fanout", VALID_DIGEST)

    # Expired whole-traversal timeout returns None (transient) without hanging
    monkeypatch.setattr(docker_hub, "MAX_MANIFEST_INSPECTION_S", 0.0)
    size_gb = await docker_hub.fetch_image_size_gb("alice/timeout", VALID_DIGEST)
    assert size_gb is None


@pytest.mark.asyncio
async def test_spotcheck_loop_skips_missing_repo_when_miner_digest_changed(monkeypatch):
    from scorevision.validator.central.private_track import runner as pt_runner
    from scorevision.validator.central.private_track.registry import (
        RegisteredMiner as PrivateMiner,
    )

    class _StopLoop(Exception):
        pass

    pushed = []

    class _FakeSubtensor:
        async def metagraph(self, _netuid: int):
            return SimpleNamespace(coldkeys=["5Coldkey0"])

    miner = PrivateMiner(
        uid=0,
        hotkey="5MinerHotkey0",
        ip="93.184.216.34",
        port=8000,
        image_repo="ghcr.io/alice/new-repo",
        image_tag="v2",
        image_digest=ALT_DIGEST,
        commit_block=200,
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
                # Old digest + missing repo must NOT be paired with miner's newer repo!
                {
                    "miner_hotkey": miner.hotkey,
                    "challenge_id": "chal-stale-repo",
                    "score": 0.90,
                    "image_repo": "",
                    "image_digest": VALID_DIGEST,
                    "scoring_version": 1,
                },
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

    assert pushed == []
