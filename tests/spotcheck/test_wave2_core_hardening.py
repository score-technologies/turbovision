import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import scorevision.spotcheck.orchestrator.miner_registry as orchestrator_registry
import scorevision.utils.docker_hub as docker_hub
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

    assert await docker_hub._get_manifest_size("example/miner", "root", "token") is None


@pytest.mark.parametrize("invalid_size", [-1, True, "1024", 1.5, None])
def test_manifest_size_rejects_invalid_descriptor_sizes(invalid_size):
    manifest = {
        "config": {"size": 1},
        "layers": [{"size": invalid_size}],
    }

    assert docker_hub._sum_layer_sizes(manifest) is None


def test_unknown_image_size_fails_closed():
    assert docker_hub.exceeds_size_limit(None, 30.0) is True


def test_ghcr_repository_prefix_is_normalized():
    assert docker_hub._normalize_image_repo("ghcr.io/example/miner") == "example/miner"
    assert docker_hub._normalize_image_repo("example/miner") == "example/miner"
