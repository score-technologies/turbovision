import logging
import re
import time

import httpx

logger = logging.getLogger(__name__)

GHCR_AUTH_URL = "https://ghcr.io/token"
GHCR_REGISTRY_URL = "https://ghcr.io/v2"
BYTES_PER_GB = 1024**3
IMAGE_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
IMAGE_REPO_RE = re.compile(
    r"^(?:ghcr\.io/)?[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,38})"
    r"(?:/[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?)+$"
)

MANIFEST_ACCEPT = (
    "application/vnd.docker.distribution.manifest.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.index.v1+json"
)
MANIFEST_LIST_MEDIA_TYPES = frozenset(
    {
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.index.v1+json",
    }
)
MAX_MANIFEST_INDEX_DEPTH = 2
MAX_INDEX_DESCRIPTORS = 64
MAX_CHILD_MANIFESTS_PER_INDEX = 8
MAX_TOTAL_MANIFEST_REQUESTS = 16
MAX_MANIFEST_INSPECTION_S = 30.0


class InvalidManifestError(ValueError):
    """Raised when a container manifest or OCI index is malformed or unsafe."""


def is_valid_image_digest(value: object) -> bool:
    return bool(IMAGE_DIGEST_RE.fullmatch(str(value or "")))


def is_valid_image_repo(value: object) -> bool:
    raw = str(value or "").strip()
    if not raw or ".." in raw:
        return False
    return bool(IMAGE_REPO_RE.fullmatch(raw))


def normalize_ghcr_repo(image_repo: str) -> str:
    raw = str(image_repo or "").strip()
    if not is_valid_image_repo(raw):
        raise InvalidManifestError(f"invalid GHCR image repository: {image_repo!r}")
    return raw.removeprefix("ghcr.io/")


async def _get_auth_token(image_repo: str, ghcr_pat: str = "") -> str | None:
    repo = normalize_ghcr_repo(image_repo)
    params = {
        "service": "ghcr.io",
        "scope": f"repository:{repo}:pull",
    }
    auth = ("token", ghcr_pat) if ghcr_pat else None
    async with httpx.AsyncClient(timeout=15) as client:
        resp = await client.get(GHCR_AUTH_URL, params=params, auth=auth)
        resp.raise_for_status()
        return resp.json().get("token")


async def check_image_accessible(image_repo: str, reference: str, ghcr_pat: str = "") -> bool:
    try:
        repo = normalize_ghcr_repo(image_repo)
        token = await _get_auth_token(repo, ghcr_pat=ghcr_pat)
        if not token:
            return False
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": MANIFEST_ACCEPT,
        }
        url = f"{GHCR_REGISTRY_URL}/{repo}/manifests/{reference}"
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.head(url, headers=headers)
            return resp.status_code == 200
    except Exception as exc:
        logger.warning("Image access check failed for %s:%s: %s", image_repo, reference, exc)
        return False


async def fetch_image_digest(image_repo: str, image_tag: str) -> str:
    try:
        repo = normalize_ghcr_repo(image_repo)
        token = await _get_auth_token(repo)
        if not token:
            return ""
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": MANIFEST_ACCEPT,
        }
        url = f"{GHCR_REGISTRY_URL}/{repo}/manifests/{image_tag}"
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.head(url, headers=headers)
            resp.raise_for_status()
            return resp.headers.get("docker-content-digest", "")
    except Exception as exc:
        logger.warning("Failed to fetch digest for %s:%s: %s", image_repo, image_tag, exc)
        return ""


async def fetch_image_size_gb(image_repo: str, reference: str, ghcr_pat: str = "") -> float | None:
    repo = normalize_ghcr_repo(image_repo)
    try:
        token = await _get_auth_token(repo, ghcr_pat=ghcr_pat)
        if not token:
            return None
        return await _get_manifest_size(repo, reference, token)
    except InvalidManifestError:
        raise
    except Exception as exc:
        logger.warning("Failed to inspect image %s:%s: %s", image_repo, reference, exc)
        return None


def exceeds_size_limit(size_gb: float | None, max_gb: float) -> bool:
    if size_gb is None:
        return True
    return size_gb > max_gb


async def _get_manifest_size(
    image_repo: str,
    reference: str,
    token: str,
) -> float:
    repo = normalize_ghcr_repo(image_repo)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": MANIFEST_ACCEPT,
    }
    state: dict[str, object] = {
        "requests": 0,
        "deadline": time.monotonic() + MAX_MANIFEST_INSPECTION_S,
        "visited": {},
        "in_progress": set(),
    }
    async with httpx.AsyncClient(timeout=15) as client:
        return await _fetch_manifest_size(
            client,
            repo,
            reference,
            headers,
            depth=0,
            state=state,
        )


async def _fetch_manifest_size(
    client: httpx.AsyncClient,
    image_repo: str,
    reference: str,
    headers: dict[str, str],
    *,
    depth: int,
    state: dict[str, object] | None = None,
) -> float:
    if state is None:
        state = {
            "requests": 0,
            "deadline": time.monotonic() + MAX_MANIFEST_INSPECTION_S,
            "visited": {},
            "in_progress": set(),
        }
    visited: dict[str, float] = state["visited"]  # type: ignore[assignment]
    in_progress: set[str] = state["in_progress"]  # type: ignore[assignment]
    deadline: float = state["deadline"]  # type: ignore[assignment]

    if reference in visited:
        return visited[reference]
    if reference in in_progress:
        raise InvalidManifestError(
            f"cyclic manifest index reference detected at {image_repo}@{reference}"
        )

    remaining_s = deadline - time.monotonic()
    if remaining_s <= 0:
        raise httpx.TimeoutException(
            f"manifest inspection exceeded whole-traversal budget ({MAX_MANIFEST_INSPECTION_S}s)"
        )

    requests_used = int(state["requests"]) + 1  # type: ignore[arg-type]
    if requests_used > MAX_TOTAL_MANIFEST_REQUESTS:
        raise InvalidManifestError(
            f"manifest index traversal exceeded request budget ({MAX_TOTAL_MANIFEST_REQUESTS})"
        )
    state["requests"] = requests_used

    in_progress.add(reference)
    try:
        url = f"{GHCR_REGISTRY_URL}/{image_repo}/manifests/{reference}"
        resp = await client.get(url, headers=headers, timeout=min(15.0, remaining_s))
        if resp.status_code in (400, 404, 405, 410):
            raise InvalidManifestError(
                f"manifest {image_repo}@{reference} returned permanent HTTP {resp.status_code}"
            )
        resp.raise_for_status()
        try:
            manifest = resp.json()
        except ValueError as exc:
            raise InvalidManifestError(
                f"manifest for {image_repo}@{reference} is not valid JSON"
            ) from exc
        if not isinstance(manifest, dict):
            raise InvalidManifestError(
                f"manifest for {image_repo}@{reference} is not a JSON object"
            )

        media_type = manifest.get("mediaType")
        if media_type is not None and not isinstance(media_type, str):
            raise InvalidManifestError(
                f"manifest mediaType must be a string (got {type(media_type).__name__})"
            )
        content_type = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()

        is_index = (
            media_type in MANIFEST_LIST_MEDIA_TYPES
            or content_type in MANIFEST_LIST_MEDIA_TYPES
            or "manifests" in manifest
        )
        if not is_index:
            size_gb = _sum_layer_sizes(manifest)
            visited[reference] = size_gb
            return size_gb

        if depth >= MAX_MANIFEST_INDEX_DEPTH:
            raise InvalidManifestError(
                f"manifest index nesting depth exceeded limit ({MAX_MANIFEST_INDEX_DEPTH})"
            )

        target_digests = _select_child_manifest_digests(manifest)
        if not target_digests:
            raise InvalidManifestError(
                f"manifest index for {image_repo}@{reference} has no resolvable child digests"
            )

        child_sizes: list[float] = []
        for digest in target_digests:
            child_sizes.append(
                await _fetch_manifest_size(
                    client,
                    image_repo,
                    digest,
                    headers,
                    depth=depth + 1,
                    state=state,
                )
            )

        max_size_gb = max(child_sizes)
        visited[reference] = max_size_gb
        return max_size_gb
    finally:
        in_progress.discard(reference)


def _get_optional_dict(obj: dict, field_name: str) -> dict:
    val = obj.get(field_name)
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise InvalidManifestError(
            f"manifest descriptor field {field_name!r} must be an object (got {type(val).__name__})"
        )
    return val


def _is_attestation_descriptor(descriptor: dict) -> bool:
    platform = _get_optional_dict(descriptor, "platform")
    annotations = _get_optional_dict(descriptor, "annotations")
    is_unknown_platform = (
        platform.get("architecture") == "unknown" and platform.get("os") == "unknown"
    )
    if is_unknown_platform:
        return True
    # Only skip attestation-manifest descriptors when they do NOT target an executable platform.
    if annotations.get("vnd.docker.reference.type") == "attestation-manifest":
        return not (platform.get("architecture") and platform.get("os"))
    return False


def _deduplicate_digests(digests: list[str]) -> list[str]:
    unique = list(dict.fromkeys(digests))
    if len(unique) > MAX_CHILD_MANIFESTS_PER_INDEX:
        raise InvalidManifestError(
            f"manifest index references too many child digests ({len(unique)} > {MAX_CHILD_MANIFESTS_PER_INDEX})"
        )
    return unique


def _select_child_manifest_digests(index: dict) -> list[str]:
    raw_manifests = index.get("manifests")
    if not isinstance(raw_manifests, list):
        raise InvalidManifestError("manifest index 'manifests' field must be a list")
    if len(raw_manifests) > MAX_INDEX_DESCRIPTORS:
        raise InvalidManifestError(
            f"manifest index contains too many descriptors ({len(raw_manifests)} > {MAX_INDEX_DESCRIPTORS})"
        )

    descriptors: list[dict] = []
    for m in raw_manifests:
        if not isinstance(m, dict):
            raise InvalidManifestError("manifest index entry must be an object")
        _get_optional_dict(m, "platform")
        _get_optional_dict(m, "annotations")
        if is_valid_image_digest(m.get("digest")):
            descriptors.append(m)

    # Always inspect all linux/amd64 descriptors first regardless of annotations.
    amd64_digests = _find_amd64_digests(descriptors)
    if amd64_digests:
        return _deduplicate_digests(amd64_digests)

    non_attestation = [m for m in descriptors if not _is_attestation_descriptor(m)]
    chosen = non_attestation or descriptors
    return _deduplicate_digests([str(m["digest"]) for m in chosen])


def _find_amd64_digests(descriptors: list[dict]) -> list[str]:
    digests: list[str] = []
    for m in descriptors:
        platform = _get_optional_dict(m, "platform")
        if platform.get("architecture") == "amd64" and platform.get("os") == "linux":
            digests.append(str(m["digest"]))
    return digests


def _validate_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidManifestError(
            f"manifest field {field_name!r} must be a non-negative integer (got {value!r})"
        )
    return value


def _sum_layer_sizes(manifest: dict) -> float:
    layers = manifest.get("layers")
    if not isinstance(layers, list) or not layers:
        raise InvalidManifestError("image manifest must contain a non-empty layers list")

    total_bytes = 0
    for idx, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise InvalidManifestError(f"layer[{idx}] must be an object")
        total_bytes += _validate_non_negative_int(layer.get("size"), f"layers[{idx}].size")

    config = manifest.get("config")
    config_size = 0
    if config is not None:
        if not isinstance(config, dict):
            raise InvalidManifestError("manifest 'config' must be an object")
        if "size" in config:
            config_size = _validate_non_negative_int(config.get("size"), "config.size")

    return (total_bytes + config_size) / BYTES_PER_GB
