import logging
import re

import httpx

logger = logging.getLogger(__name__)

GHCR_AUTH_URL = "https://ghcr.io/token"
GHCR_REGISTRY_URL = "https://ghcr.io/v2"
BYTES_PER_GB = 1024**3
IMAGE_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

MANIFEST_ACCEPT = (
    "application/vnd.docker.distribution.manifest.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.index.v1+json"
)


def is_valid_image_digest(value: object) -> bool:
    return bool(IMAGE_DIGEST_RE.fullmatch(str(value or "")))


async def _get_auth_token(image_repo: str, ghcr_pat: str = "") -> str | None:
    params = {
        "service": "ghcr.io",
        "scope": f"repository:{image_repo}:pull",
    }
    auth = ("token", ghcr_pat) if ghcr_pat else None
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(GHCR_AUTH_URL, params=params, auth=auth)
        resp.raise_for_status()
        return resp.json().get("token")


async def check_image_accessible(image_repo: str, reference: str, ghcr_pat: str = "") -> bool:
    try:
        token = await _get_auth_token(image_repo, ghcr_pat=ghcr_pat)
        if not token:
            return False
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": MANIFEST_ACCEPT,
        }
        url = f"{GHCR_REGISTRY_URL}/{image_repo}/manifests/{reference}"
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.head(url, headers=headers)
            return resp.status_code == 200
    except Exception as exc:
        logger.warning("Image access check failed for %s:%s: %s", image_repo, reference, exc)
        return False


async def fetch_image_digest(image_repo: str, image_tag: str) -> str:
    try:
        token = await _get_auth_token(image_repo)
        if not token:
            return ""
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": MANIFEST_ACCEPT,
        }
        url = f"{GHCR_REGISTRY_URL}/{image_repo}/manifests/{image_tag}"
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.head(url, headers=headers)
            resp.raise_for_status()
            return resp.headers.get("docker-content-digest", "")
    except Exception as exc:
        logger.warning("Failed to fetch digest for %s:%s: %s", image_repo, image_tag, exc)
        return ""


async def fetch_image_size_gb(image_repo: str, reference: str, ghcr_pat: str = "") -> float | None:
    try:
        token = await _get_auth_token(image_repo, ghcr_pat=ghcr_pat)
        if not token:
            return None
        return await _get_manifest_size(image_repo, reference, token)
    except Exception as exc:
        logger.warning("Failed to inspect image %s:%s: %s", image_repo, reference, exc)
        return None


def exceeds_size_limit(size_gb: float | None, max_gb: float) -> bool:
    if size_gb is None:
        return False
    return size_gb > max_gb


MANIFEST_LIST_MEDIA_TYPES = frozenset(
    {
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.index.v1+json",
    }
)
MAX_MANIFEST_INDEX_DEPTH = 2


async def _get_manifest_size(
    image_repo: str,
    reference: str,
    token: str,
) -> float | None:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": MANIFEST_ACCEPT,
    }
    async with httpx.AsyncClient(timeout=15) as client:
        return await _fetch_manifest_size(
            client,
            image_repo,
            reference,
            headers,
            depth=0,
        )


async def _fetch_manifest_size(
    client: httpx.AsyncClient,
    image_repo: str,
    reference: str,
    headers: dict[str, str],
    *,
    depth: int,
) -> float | None:
    url = f"{GHCR_REGISTRY_URL}/{image_repo}/manifests/{reference}"
    resp = await client.get(url, headers=headers)
    resp.raise_for_status()
    manifest = resp.json()

    is_index = manifest.get("mediaType") in MANIFEST_LIST_MEDIA_TYPES or (
        "manifests" in manifest and "layers" not in manifest
    )
    if not is_index:
        return _sum_layer_sizes(manifest)

    if depth >= MAX_MANIFEST_INDEX_DEPTH:
        logger.warning(
            "Exceeded max manifest index nesting depth (%d) for %s:%s",
            MAX_MANIFEST_INDEX_DEPTH,
            image_repo,
            reference,
        )
        return None

    target_digests = _select_child_manifest_digests(manifest)
    if not target_digests:
        return None

    child_sizes: list[float] = []
    for digest in target_digests:
        size_gb = await _fetch_manifest_size(
            client,
            image_repo,
            digest,
            headers,
            depth=depth + 1,
        )
        if size_gb is not None:
            child_sizes.append(size_gb)

    return max(child_sizes) if child_sizes else None


def _is_attestation_descriptor(descriptor: dict) -> bool:
    annotations = descriptor.get("annotations") or {}
    if annotations.get("vnd.docker.reference.type") == "attestation-manifest":
        return True
    platform = descriptor.get("platform") or {}
    return platform.get("architecture") == "unknown" and platform.get("os") == "unknown"


def _select_child_manifest_digests(index: dict) -> list[str]:
    amd64_digest = _find_amd64_digest(index)
    if amd64_digest:
        return [amd64_digest]

    descriptors = [m for m in index.get("manifests", []) if m.get("digest")]
    non_attestation = [m for m in descriptors if not _is_attestation_descriptor(m)]
    chosen = non_attestation or descriptors
    return [str(m["digest"]) for m in chosen]


def _find_amd64_digest(index: dict) -> str | None:
    for m in index.get("manifests", []):
        if _is_attestation_descriptor(m):
            continue
        platform = m.get("platform") or {}
        if platform.get("architecture") == "amd64" and platform.get("os") == "linux":
            return m.get("digest")
    return None


def _sum_layer_sizes(manifest: dict) -> float:
    layers = manifest.get("layers", [])
    total_bytes = sum(layer.get("size", 0) for layer in layers)
    config_size = manifest.get("config", {}).get("size", 0)
    return (total_bytes + config_size) / BYTES_PER_GB
