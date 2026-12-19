import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

import scorevision.spotcheck.orchestrator.main as orchestrator
import scorevision.spotcheck.orchestrator.miner_registry as orchestrator_registry
from scorevision.spotcheck.orchestrator.config import SpotcheckConfig
from scorevision.utils import docker_hub
from scorevision.validator.central.private_track.runner import (
    _spotcheck_image_identity,
)

VALID_DIGEST = "sha256:" + "a" * 64
OTHER_DIGEST = "sha256:" + "b" * 64


def test_spotcheck_image_identity_requires_complete_result_identity():
    assert _spotcheck_image_identity(
        {
            "image_repo": "ghcr.io/example/miner",
            "image_tag": "v1",
            "image_digest": OTHER_DIGEST,
        }
    ) == ("ghcr.io/example/miner", "v1", OTHER_DIGEST)

    assert (
        _spotcheck_image_identity(
            {
                "image_repo": "ghcr.io/example/miner",
                "image_tag": "v1",
                "image_digest": "",
            }
        )
        is None
    )


@pytest.mark.parametrize("raw", ["null", "[]", '"private"', "not-json"])
def test_orchestrator_registry_rejects_non_object_commitments(raw):
    assert orchestrator_registry._parse_private_commitment(raw) is None


def test_orchestrator_registry_accepts_digest_pinned_commit_without_tag():
    parsed = orchestrator_registry._parse_private_commitment(
        json.dumps(
            {
                "role": "miner",
                "track": "private",
                "image_repo": "ghcr.io/example/miner",
                "image_digest": VALID_DIGEST,
            }
        )
    )

    assert parsed == ("ghcr.io/example/miner", "", VALID_DIGEST)


@pytest.mark.asyncio
async def test_orchestrator_registry_uses_latest_valid_private_commitment(monkeypatch):
    hotkey = "5MinerHotkey"
    metagraph = SimpleNamespace(hotkeys=[hotkey])
    subtensor = SimpleNamespace(metagraph=AsyncMock(return_value=metagraph))
    monkeypatch.setattr(
        orchestrator_registry.bt,
        "AsyncSubtensor",
        lambda network: subtensor,
    )
    monkeypatch.setattr(
        orchestrator_registry,
        "get_all_revealed_commitments",
        AsyncMock(
            return_value={
                hotkey: [
                    (
                        100,
                        json.dumps(
                            {
                                "track": "private",
                                "image_repo": "ghcr.io/example/miner",
                                "image_digest": VALID_DIGEST,
                            }
                        ),
                    ),
                    (110, json.dumps({"track": "public"})),
                    (120, "null"),
                ]
            }
        ),
    )

    miners = await orchestrator_registry.fetch_registered_miners(44, "finney")

    assert miners[hotkey].image_repo == "ghcr.io/example/miner"
    assert miners[hotkey].image_tag == ""
    assert miners[hotkey].image_digest == VALID_DIGEST


@pytest.mark.asyncio
async def test_multiarch_size_uses_amd64_child_layers(monkeypatch):
    index_digest = "sha256:" + "1" * 64
    manifests = {
        "root": {
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": index_digest,
                    "size": 2_048,
                    "platform": {"os": "linux", "architecture": "amd64"},
                }
            ],
        },
        index_digest: {
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {"size": 1_024},
            "layers": [{"size": 40 * docker_hub.BYTES_PER_GB}],
        },
    }
    monkeypatch.setattr(
        docker_hub,
        "_fetch_manifest_json",
        AsyncMock(side_effect=lambda _repo, reference, _token: manifests[reference]),
    )

    size_gb = await docker_hub._get_manifest_size("example/miner", "root", "token")

    assert size_gb is not None
    assert size_gb > 40.0
    assert docker_hub.exceeds_size_limit(size_gb, 30.0) is True


@pytest.mark.asyncio
async def test_nested_index_skips_spoofed_attestation(monkeypatch):
    nested_digest = "sha256:" + "2" * 64
    attestation_digest = "sha256:" + "3" * 64
    image_digest = "sha256:" + "4" * 64
    manifests = {
        "root": {
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "digest": nested_digest,
                }
            ]
        },
        nested_digest: {
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": attestation_digest,
                    "platform": {"os": "linux", "architecture": "amd64"},
                    "annotations": {
                        "vnd.docker.reference.type": "attestation-manifest"
                    },
                },
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": image_digest,
                    "platform": {"os": "linux", "architecture": "amd64"},
                },
            ],
        },
        image_digest: {
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {"size": 512},
            "layers": [{"size": 5 * docker_hub.BYTES_PER_GB}],
        },
    }
    monkeypatch.setattr(
        docker_hub,
        "_fetch_manifest_json",
        AsyncMock(side_effect=lambda _repo, reference, _token: manifests[reference]),
    )

    size_gb = await docker_hub._get_manifest_size("example/miner", "root", "token")

    assert size_gb is not None
    assert size_gb > 5.0


@pytest.mark.asyncio
async def test_multiarch_size_rejects_index_without_amd64_image(monkeypatch):
    arm_digest = "sha256:" + "5" * 64
    manifest = {
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "digest": arm_digest,
                "platform": {"os": "linux", "architecture": "arm64"},
            }
        ],
    }
    monkeypatch.setattr(
        docker_hub,
        "_fetch_manifest_json",
        AsyncMock(return_value=manifest),
    )

    with pytest.raises(docker_hub.InvalidManifestError):
        await docker_hub._get_manifest_size("example/miner", "root", "token")


@pytest.mark.parametrize("invalid_size", [-1, True, "1024", 1.5, None])
def test_manifest_size_rejects_invalid_descriptor_sizes(invalid_size):
    manifest = {
        "config": {"size": 1},
        "layers": [{"size": invalid_size}],
    }

    assert docker_hub._sum_layer_sizes(manifest) is None


def test_manifest_size_rejects_empty_layers():
    manifest = {"config": {"size": 1}, "layers": []}
    assert docker_hub._sum_layer_sizes(manifest) is None


def test_unknown_image_size_fails_closed():
    assert docker_hub.exceeds_size_limit(None, 30.0) is True


def test_ghcr_repository_prefix_is_normalized():
    assert docker_hub._normalize_image_repo("ghcr.io/example/miner") == "example/miner"
    assert docker_hub._normalize_image_repo("example/miner") == "example/miner"


@pytest.mark.asyncio
async def test_fetch_image_size_raises_invalid_manifest_on_excessive_nesting(
    monkeypatch,
):
    digests = [f"sha256:{str(i) * 64}" for i in range(5)]
    index_mt = "application/vnd.oci.image.index.v1+json"
    man_mt = "application/vnd.oci.image.manifest.v1+json"
    manifests = {
        digests[i]: {
            "mediaType": index_mt,
            "manifests": [
                {
                    "mediaType": index_mt if i < 3 else man_mt,
                    "digest": digests[i + 1],
                    "size": 512,
                    "platform": {"os": "linux", "architecture": "amd64"},
                }
            ],
        }
        for i in range(4)
    }
    manifests[digests[4]] = {
        "mediaType": man_mt,
        "config": {"size": 1024},
        "layers": [{"size": 100 * docker_hub.BYTES_PER_GB}],
    }
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))
    monkeypatch.setattr(
        docker_hub,
        "_fetch_manifest_json",
        AsyncMock(side_effect=lambda _repo, ref, _tok: manifests[ref]),
    )

    with pytest.raises(docker_hub.InvalidManifestError, match="depth"):
        await docker_hub.fetch_image_size_gb("ghcr.io/evil/miner", digests[0])


@pytest.mark.asyncio
async def test_fetch_image_size_raises_invalid_manifest_on_cycle(monkeypatch):
    d0 = "sha256:" + "1" * 64
    d1 = "sha256:" + "2" * 64
    index_mt = "application/vnd.oci.image.index.v1+json"
    manifests = {
        d0: {
            "mediaType": index_mt,
            "manifests": [
                {
                    "mediaType": index_mt,
                    "digest": d1,
                    "platform": {"os": "linux", "architecture": "amd64"},
                }
            ],
        },
        d1: {
            "mediaType": index_mt,
            "manifests": [
                {
                    "mediaType": index_mt,
                    "digest": d0,
                    "platform": {"os": "linux", "architecture": "amd64"},
                }
            ],
        },
    }
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))
    monkeypatch.setattr(
        docker_hub,
        "_fetch_manifest_json",
        AsyncMock(side_effect=lambda _repo, ref, _tok: manifests[ref]),
    )

    with pytest.raises(docker_hub.InvalidManifestError, match="cyclic"):
        await docker_hub.fetch_image_size_gb("ghcr.io/evil/miner", d0)


@pytest.mark.asyncio
async def test_fetch_image_size_accepts_large_valid_multiarch_index(monkeypatch):
    attestations = [
        {
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "digest": f"sha256:{i:064x}",
            "annotations": {"vnd.docker.reference.type": "attestation-manifest"},
            "platform": {"os": "unknown", "architecture": "unknown"},
        }
        for i in range(70)
    ]
    root = {
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            *attestations,
            {
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "digest": OTHER_DIGEST,
                "platform": {"os": "linux", "architecture": "amd64"},
            },
        ],
    }
    leaf = {
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {"size": 256},
        "layers": [{"size": 2 * docker_hub.BYTES_PER_GB}],
    }

    async def fake_fetch(_repo, ref, _tok):
        return root if ref == VALID_DIGEST else leaf

    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))
    monkeypatch.setattr(docker_hub, "_fetch_manifest_json", fake_fetch)

    size_gb = await docker_hub.fetch_image_size_gb("ghcr.io/honest/miner", VALID_DIGEST)
    assert size_gb is not None
    assert size_gb == pytest.approx(2.0, abs=1e-4)


@pytest.mark.asyncio
async def test_fetch_image_size_treats_html_proxy_200_as_transient_not_ban(monkeypatch):
    orig_client = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"Content-Type": "text/html"},
            text="<html>upstream gateway error</html>",
        )
    )
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: orig_client(transport=transport)
    )
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))

    assert (
        await docker_hub.fetch_image_size_gb("ghcr.io/honest/miner", VALID_DIGEST) is None
    )


@pytest.mark.asyncio
async def test_fetch_image_size_rejects_oversized_manifest_body(monkeypatch):
    orig_client = httpx.AsyncClient
    monkeypatch.setattr(docker_hub, "MAX_MANIFEST_BYTES", 64)
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"Content-Type": "application/vnd.oci.image.manifest.v1+json"},
            content=b"{" + b" " * 128 + b"}",
        )
    )
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: orig_client(transport=transport)
    )
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))

    with pytest.raises(docker_hub.InvalidManifestError, match="exceeded"):
        await docker_hub.fetch_image_size_gb("ghcr.io/evil/miner", VALID_DIGEST)


@pytest.mark.asyncio
async def test_fetch_image_size_finds_amd64_in_second_nested_index(monkeypatch):
    arm_idx_digest = "sha256:" + "1" * 64
    amd_idx_digest = "sha256:" + "2" * 64
    arm_leaf_digest = "sha256:" + "3" * 64
    amd_leaf_digest = "sha256:" + "4" * 64
    manifests = {
        VALID_DIGEST: {
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "digest": arm_idx_digest,
                },
                {
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "digest": amd_idx_digest,
                },
            ],
        },
        arm_idx_digest: {
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": arm_leaf_digest,
                    "platform": {"os": "linux", "architecture": "arm64"},
                }
            ],
        },
        amd_idx_digest: {
            "mediaType": "application/vnd.oci.image.index.v1+json",
            "manifests": [
                {
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "digest": amd_leaf_digest,
                    "platform": {"os": "linux", "architecture": "amd64"},
                }
            ],
        },
        amd_leaf_digest: {
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {"size": 100},
            "layers": [{"size": 3 * docker_hub.BYTES_PER_GB}],
        },
    }

    async def fake_fetch(_repo, ref, _tok):
        return manifests[ref]

    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))
    monkeypatch.setattr(docker_hub, "_fetch_manifest_json", fake_fetch)

    size_gb = await docker_hub.fetch_image_size_gb("ghcr.io/honest/miner", VALID_DIGEST)
    assert size_gb is not None
    assert size_gb == pytest.approx(3.0, abs=1e-4)


@pytest.mark.asyncio
async def test_fetch_image_size_bounds_nested_index_fetch_fanout(monkeypatch):
    monkeypatch.setattr(docker_hub, "MAX_MANIFEST_FETCHES", 4)
    children = [f"sha256:{i:064x}" for i in range(10)]
    root = {
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "digest": d,
            }
            for d in children
        ],
    }
    arm_only = {
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "digest": OTHER_DIGEST,
                "platform": {"os": "linux", "architecture": "arm64"},
            }
        ],
    }
    calls = 0

    async def fake_fetch(_repo, ref, _tok):
        nonlocal calls
        calls += 1
        return root if ref == VALID_DIGEST else arm_only

    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))
    monkeypatch.setattr(docker_hub, "_fetch_manifest_json", fake_fetch)

    with pytest.raises(docker_hub.InvalidManifestError, match="fetches"):
        await docker_hub.fetch_image_size_gb("ghcr.io/evil/miner", VALID_DIGEST)
    assert calls == 4


@pytest.mark.asyncio
async def test_fetch_image_size_streams_and_aborts_chunked_oversized_body(monkeypatch):
    orig_client = httpx.AsyncClient
    monkeypatch.setattr(docker_hub, "MAX_MANIFEST_BYTES", 64)
    chunks_yielded = 0

    class _HugeStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal chunks_yielded
            for _ in range(100):
                chunks_yielded += 1
                yield b"a" * 32

    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"Content-Type": "application/vnd.oci.image.manifest.v1+json"},
            stream=_HugeStream(),
        )
    )
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: orig_client(transport=transport)
    )
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))

    with pytest.raises(docker_hub.InvalidManifestError, match="exceeded"):
        await docker_hub.fetch_image_size_gb("ghcr.io/evil/miner", VALID_DIGEST)
    assert chunks_yielded == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers,content",
    [
        ({}, b"proxy error without content-type"),
        ({}, b'{"error":"gateway"}'),
        ({"Content-Type": "application/json"}, b'{"error":"gateway"}'),
    ],
)
async def test_fetch_image_size_non_manifest_200_is_transient(
    monkeypatch, headers, content
):
    orig_client = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, headers=headers, content=content)
    )
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: orig_client(transport=transport)
    )
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))

    assert (
        await docker_hub.fetch_image_size_gb("ghcr.io/honest/miner", VALID_DIGEST) is None
    )


@pytest.mark.asyncio
async def test_fetch_image_size_oci_artifact_content_type_still_fails_closed(
    monkeypatch,
):
    orig_client = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            headers={"Content-Type": "application/vnd.oci.artifact.manifest.v1+json"},
            json={
                "mediaType": "application/vnd.oci.artifact.manifest.v1+json",
                "artifactType": "application/vnd.example.sbom+json",
            },
        )
    )
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda *a, **kw: orig_client(transport=transport)
    )
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))

    with pytest.raises(docker_hub.InvalidManifestError):
        await docker_hub.fetch_image_size_gb("ghcr.io/evil/miner", VALID_DIGEST)


@pytest.mark.asyncio
async def test_fetch_image_size_raises_invalid_manifest_on_dangling_child_404(
    monkeypatch,
):
    root = {
        "mediaType": "application/vnd.oci.image.index.v1+json",
        "manifests": [
            {
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "digest": OTHER_DIGEST,
                "platform": {"os": "linux", "architecture": "amd64"},
            }
        ],
    }
    req = httpx.Request("GET", "https://ghcr.io/v2/evil/miner/manifests/" + OTHER_DIGEST)
    resp_404 = httpx.Response(404, request=req)

    async def fake_fetch(_repo, ref, _tok):
        if ref == VALID_DIGEST:
            return root
        raise httpx.HTTPStatusError("not found", request=req, response=resp_404)

    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))
    monkeypatch.setattr(docker_hub, "_fetch_manifest_json", fake_fetch)

    with pytest.raises(docker_hub.InvalidManifestError, match="not found"):
        await docker_hub.fetch_image_size_gb("ghcr.io/evil/miner", VALID_DIGEST)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_manifest",
    [
        {
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "artifactType": "application/vnd.example.sbom+json",
            "config": {"size": 10},
            "layers": [{"size": 10}],
        },
        {
            "mediaType": "application/vnd.example.bogus+json",
            "config": {"size": 10},
            "layers": [{"size": 10}],
        },
        {
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "config": {"size": 10},
            "layers": [],
        },
    ],
)
async def test_fetch_image_size_raises_invalid_manifest_on_bad_leaf(
    monkeypatch, bad_manifest
):
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))
    monkeypatch.setattr(
        docker_hub, "_fetch_manifest_json", AsyncMock(return_value=bad_manifest)
    )

    with pytest.raises(docker_hub.InvalidManifestError):
        await docker_hub.fetch_image_size_gb("ghcr.io/evil/miner", VALID_DIGEST)


@pytest.mark.asyncio
async def test_fetch_image_size_returns_none_on_transient_registry_503(monkeypatch):
    req = httpx.Request("GET", "https://ghcr.io/v2/example/miner/manifests/" + VALID_DIGEST)
    resp_503 = httpx.Response(503, request=req)
    monkeypatch.setattr(docker_hub, "_get_auth_token", AsyncMock(return_value="tok"))
    monkeypatch.setattr(
        docker_hub,
        "_fetch_manifest_json",
        AsyncMock(
            side_effect=httpx.HTTPStatusError("unavailable", request=req, response=resp_503)
        ),
    )

    assert await docker_hub.fetch_image_size_gb("ghcr.io/example/miner", VALID_DIGEST) is None


def _orchestrator_cfg(**overrides) -> SpotcheckConfig:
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
@pytest.mark.parametrize("test_mode", [False, True])
async def test_invalid_manifest_blacklists_and_dequeues_spotcheck(
    monkeypatch, test_mode
):
    report = AsyncMock(return_value=True)
    remove = AsyncMock(return_value=True)
    fetch_gt = AsyncMock()
    monkeypatch.setattr(
        orchestrator, "check_image_accessible", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        orchestrator,
        "fetch_image_size_gb",
        AsyncMock(side_effect=docker_hub.InvalidManifestError("nesting depth exceeded")),
    )
    monkeypatch.setattr(orchestrator, "fetch_ground_truth", fetch_gt)
    monkeypatch.setattr(orchestrator, "report_failed_spotcheck", report)
    monkeypatch.setattr(orchestrator, "remove_completed_spotcheck", remove)

    target = {
        "miner_hotkey": "5EvilMinerHotkey",
        "challenge_id": "challenge-nested-oci",
        "image_repo": "ghcr.io/evil/miner",
        "image_tag": "v1",
        "image_digest": VALID_DIGEST,
        "original_score": 0.99,
    }
    await orchestrator._run_single_spotcheck(
        _orchestrator_cfg(test_mode=test_mode),
        batch_api=object(),
        core_api=object(),
        target=target,
    )

    fetch_gt.assert_not_awaited()
    if test_mode:
        report.assert_not_awaited()
        remove.assert_not_awaited()
    else:
        report.assert_awaited_once_with(
            "https://blacklist.example",
            "5EvilMinerHotkey",
            "image_invalid_manifest",
            "auth",
        )
        remove.assert_awaited_once_with(
            "https://spotcheck.example",
            "challenge-nested-oci",
            "auth",
        )
