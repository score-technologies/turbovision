import json
import logging
import re

import httpx

logger = logging.getLogger(__name__)

GHCR_AUTH_URL = "https://ghcr.io/token"
GHCR_REGISTRY_URL = "https://ghcr.io/v2"
BYTES_PER_GB = 1024**3
IMAGE_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
MAX_MANIFEST_DEPTH = 3
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_FETCHES = 16


class InvalidManifestError(ValueError):
    """Raised when a miner-controlled OCI/Docker manifest is structurally invalid."""


class _NoAmd64DescriptorError(InvalidManifestError):
    """Raised when a valid OCI index contains no runnable linux/amd64 entry."""


INDEX_MEDIA_TYPES = frozenset(
    {
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.index.v1+json",
    }
)
IMAGE_MANIFEST_MEDIA_TYPES = frozenset(
    {
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
    }
)

MANIFEST_ACCEPT = (
    "application/vnd.docker.distribution.manifest.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.index.v1+json"
)


def is_valid_image_digest(value: object) -> bool:
    return bool(IMAGE_DIGEST_RE.fullmatch(str(value or "")))


def _normalize_image_repo(image_repo: str) -> str:
    normalized = str(image_repo or "").strip().removeprefix("ghcr.io/")
    return normalized.strip("/")


async def _get_auth_token(image_repo: str, ghcr_pat: str = "") -> str | None:
    image_repo = _normalize_image_repo(image_repo)
    params = {
        "service": "ghcr.io",
        "scope": f"repository:{image_repo}:pull",
    }
    auth = ("token", ghcr_pat) if ghcr_pat else None
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(GHCR_AUTH_URL, params=params, auth=auth)
        resp.raise_for_status()
        return resp.json().get("token")


async def check_image_accessible(
    image_repo: str, reference: str, ghcr_pat: str = ""
) -> bool:
    try:
        image_repo = _normalize_image_repo(image_repo)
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
        logger.warning(
            "Image access check failed for %s:%s: %s", image_repo, reference, exc
        )
        return False


async def fetch_image_digest(image_repo: str, image_tag: str) -> str:
    try:
        image_repo = _normalize_image_repo(image_repo)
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
        logger.warning(
            "Failed to fetch digest for %s:%s: %s", image_repo, image_tag, exc
        )
        return ""


async def fetch_image_size_gb(
    image_repo: str, reference: str, ghcr_pat: str = ""
) -> float | None:
    try:
        image_repo = _normalize_image_repo(image_repo)
        token = await _get_auth_token(image_repo, ghcr_pat=ghcr_pat)
        if not token:
            return None
        return await _get_manifest_size(image_repo, reference, token)
    except InvalidManifestError:
        raise
    except Exception as exc:
        logger.warning("Failed to inspect image %s:%s: %s", image_repo, reference, exc)
        return None


def exceeds_size_limit(size_gb: float | None, max_gb: float) -> bool:
    if size_gb is None:
        return True
    return size_gb > max_gb


def _is_manifest_content_type(content_type: str) -> bool:
    lowered = content_type.lower()
    return "json" in lowered or "docker" in lowered or "oci" in lowered


async def _fetch_manifest_json(
    image_repo: str,
    reference: str,
    token: str,
) -> dict:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": MANIFEST_ACCEPT,
    }
    url = f"{GHCR_REGISTRY_URL}/{image_repo}/manifests/{reference}"
    async with (
        httpx.AsyncClient(timeout=15) as client,
        client.stream("GET", url, headers=headers) as resp,
    ):
        resp.raise_for_status()
        content_type = resp.headers.get("content-type") or ""
        is_manifest_ct = _is_manifest_content_type(content_type)

        content_length = resp.headers.get("content-length")
        if content_length is not None:
            try:
                declared_bytes = int(content_length)
            except ValueError:
                declared_bytes = 0
            if declared_bytes > MAX_MANIFEST_BYTES:
                msg = f"registry manifest exceeded {MAX_MANIFEST_BYTES} bytes"
                if is_manifest_ct:
                    raise InvalidManifestError(msg)
                raise ValueError(msg)

        chunks: list[bytes] = []
        total = 0
        async for chunk in resp.aiter_bytes():
            total += len(chunk)
            if total > MAX_MANIFEST_BYTES:
                msg = f"registry manifest exceeded {MAX_MANIFEST_BYTES} bytes"
                if is_manifest_ct:
                    raise InvalidManifestError(msg)
                raise ValueError(msg)
            chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        if is_manifest_ct:
            raise InvalidManifestError(
                "registry manifest response is not valid JSON"
            ) from exc
        raise ValueError(
            f"unexpected non-JSON registry response ({content_type or 'missing content-type'})"
        ) from exc
    if not isinstance(payload, dict):
        if is_manifest_ct:
            raise InvalidManifestError(
                "registry manifest response must be a JSON object"
            )
        raise TypeError("unexpected non-object registry response")
    return payload


async def _get_manifest_size(
    image_repo: str,
    reference: str,
    token: str,
    *,
    _depth: int = 0,
    _seen: frozenset[str] = frozenset(),
    _budget: list[int] | None = None,
) -> float:
    if _depth > MAX_MANIFEST_DEPTH:
        raise InvalidManifestError(
            f"manifest nesting depth exceeded limit ({MAX_MANIFEST_DEPTH})"
        )
    if reference in _seen:
        raise InvalidManifestError(f"cyclic manifest reference: {reference}")

    budget = _budget if _budget is not None else [MAX_MANIFEST_FETCHES]
    if budget[0] <= 0:
        raise InvalidManifestError(
            f"manifest inspection exceeded {MAX_MANIFEST_FETCHES} fetches"
        )
    budget[0] -= 1

    image_repo = _normalize_image_repo(image_repo)
    try:
        manifest = await _fetch_manifest_json(image_repo, reference, token)
    except httpx.HTTPStatusError as exc:
        if (
            _depth > 0
            and exc.response is not None
            and exc.response.status_code == 404
        ):
            raise InvalidManifestError(
                f"referenced child manifest not found: {reference}"
            ) from exc
        raise

    media_type = str(manifest.get("mediaType") or "")

    if media_type in INDEX_MEDIA_TYPES or isinstance(manifest.get("manifests"), list):
        manifests = manifest.get("manifests")
        if not isinstance(manifests, list) or not manifests:
            raise InvalidManifestError("manifest index contains no descriptors")
        direct_digest, nested_digests = _find_amd64_candidates(manifest)
        if direct_digest:
            return await _get_manifest_size(
                image_repo,
                direct_digest,
                token,
                _depth=_depth + 1,
                _seen=_seen | {reference},
                _budget=budget,
            )
        if not nested_digests:
            raise _NoAmd64DescriptorError(
                "manifest index has no usable linux/amd64 image descriptor"
            )
        last_error: _NoAmd64DescriptorError | None = None
        for child_digest in nested_digests:
            try:
                return await _get_manifest_size(
                    image_repo,
                    child_digest,
                    token,
                    _depth=_depth + 1,
                    _seen=_seen | {reference},
                    _budget=budget,
                )
            except _NoAmd64DescriptorError as exc:
                last_error = exc
                continue
        raise last_error or _NoAmd64DescriptorError(
            "manifest index has no usable linux/amd64 image descriptor"
        )

    if manifest.get("artifactType"):
        raise InvalidManifestError("artifact manifests are not runnable miner images")
    if media_type and media_type not in IMAGE_MANIFEST_MEDIA_TYPES:
        raise InvalidManifestError(
            f"unsupported image manifest mediaType: {media_type}"
        )

    size_gb = _sum_layer_sizes(manifest)
    if size_gb is None:
        raise InvalidManifestError(
            "image manifest has missing or invalid config/layer sizes"
        )
    return size_gb


def _find_amd64_candidates(index: dict) -> tuple[str | None, list[str]]:
    manifests = index.get("manifests")
    if not isinstance(manifests, list):
        return None, []

    for descriptor in manifests:
        if not isinstance(descriptor, dict):
            continue
        platform = descriptor.get("platform")
        if not isinstance(platform, dict):
            continue
        if platform.get("architecture") == "amd64" and platform.get("os") == "linux":
            annotations = descriptor.get("annotations")
            if isinstance(annotations, dict) and annotations.get(
                "vnd.docker.reference.type"
            ) == "attestation-manifest":
                continue
            if descriptor.get("artifactType"):
                continue
            media_type = str(descriptor.get("mediaType") or "")
            if media_type and media_type not in (
                INDEX_MEDIA_TYPES | IMAGE_MANIFEST_MEDIA_TYPES
            ):
                continue
            digest = str(descriptor.get("digest") or "")
            if is_valid_image_digest(digest):
                return digest, []

    nested: list[str] = []
    seen_nested: set[str] = set()
    for descriptor in manifests:
        if not isinstance(descriptor, dict):
            continue
        if descriptor.get("mediaType") not in INDEX_MEDIA_TYPES:
            continue
        annotations = descriptor.get("annotations")
        if isinstance(annotations, dict) and annotations.get(
            "vnd.docker.reference.type"
        ) == "attestation-manifest":
            continue
        if descriptor.get("artifactType"):
            continue
        platform = descriptor.get("platform")
        if isinstance(platform, dict) and (
            platform.get("os") not in (None, "", "unknown")
            or platform.get("architecture") not in (None, "", "unknown")
        ):
            continue
        digest = str(descriptor.get("digest") or "")
        if is_valid_image_digest(digest) and digest not in seen_nested:
            seen_nested.add(digest)
            nested.append(digest)
    return None, nested


def _find_amd64_digest(index: dict) -> str | None:
    direct, nested = _find_amd64_candidates(index)
    if direct:
        return direct
    return nested[0] if nested else None


def _descriptor_size(descriptor: object) -> int | None:
    if not isinstance(descriptor, dict):
        return None
    size = descriptor.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        return None
    return size


def _sum_layer_sizes(manifest: dict) -> float | None:
    layers = manifest.get("layers")
    config = manifest.get("config")
    if not isinstance(layers, list) or not layers or not isinstance(config, dict):
        return None

    layer_sizes = [_descriptor_size(layer) for layer in layers]
    config_size = _descriptor_size(config)
    if config_size is None or any(size is None for size in layer_sizes):
        return None

    total_bytes = sum(size for size in layer_sizes if size is not None)
    total_bytes += config_size
    return total_bytes / BYTES_PER_GB
