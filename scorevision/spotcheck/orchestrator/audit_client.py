import asyncio
import inspect
import json
import logging
import math
import random
import re
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

from scorevision.spotcheck.orchestrator.config import (
    DEFAULT_AUDIT_R2_PREFIX,
    SpotcheckConfig,
)

logger = logging.getLogger(__name__)

AUDIT_RECORD_TYPE = "audit_private_container_spotcheck"
AUDIT_SCHEMA_VERSION = "1"
DEFAULT_AUDIT_UPLOAD_TIMEOUT_S = 15.0
MAX_INDEX_UPDATE_ATTEMPTS = 5
_INDEX_CONFLICT_BACKOFF_S = 0.05

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9_-]+")
_VALID_ACCOUNT_ID_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_MAX_SEGMENT_LEN = 128


def is_audit_r2_configured(cfg: SpotcheckConfig) -> bool:
    return bool(
        (cfg.audit_r2_bucket or "").strip()
        and (cfg.audit_r2_account_id or "").strip()
        and (cfg.audit_r2_access_key_id or "").strip()
        and (cfg.audit_r2_secret_access_key or "").strip()
    )


def _normalize_prefix(prefix: str) -> str:
    parts = []
    for raw_seg in (prefix or "").strip().split("/"):
        seg = _SAFE_SEGMENT_RE.sub("_", raw_seg.strip()).strip("_-")
        if seg:
            parts.append(seg[:_MAX_SEGMENT_LEN])
    return "/".join(parts) if parts else DEFAULT_AUDIT_R2_PREFIX


def _safe_key_segment(value: Any, fallback: str = "unknown") -> str:
    raw = str(value or "").strip()
    cleaned = _SAFE_SEGMENT_RE.sub("_", raw).strip("_-")
    if not cleaned:
        return fallback
    return cleaned[:_MAX_SEGMENT_LEN]


def _safe_float(value: Any, *, ndigits: int | None = None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return round(parsed, ndigits) if ndigits is not None else parsed


def _safe_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _is_not_found_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error")
        if isinstance(error, dict):
            code = str(error.get("Code") or "").strip()
            if code:
                return code in {"404", "NoSuchKey", "NotFound"}
        metadata = response.get("ResponseMetadata")
        if isinstance(metadata, dict) and "HTTPStatusCode" in metadata:
            return metadata.get("HTTPStatusCode") == 404
    return "NoSuchKey" in str(exc) or "Not Found" in str(exc)


def _is_precondition_failed_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error")
        if isinstance(error, dict):
            code = str(error.get("Code") or "").strip()
            if code:
                return code in {
                    "412",
                    "409",
                    "PreconditionFailed",
                    "ConditionalRequestConflict",
                }
        metadata = response.get("ResponseMetadata")
        if isinstance(metadata, dict) and "HTTPStatusCode" in metadata:
            return metadata.get("HTTPStatusCode") in {409, 412}
    msg = str(exc)
    return "PreconditionFailed" in msg or "ConditionalRequestConflict" in msg


def build_spotcheck_audit_key(
    prefix: str,
    challenge_id: Any,
    miner_hotkey: Any,
    *,
    timestamp: float,
    unique_id: str | None = None,
) -> str:
    clean_prefix = _normalize_prefix(prefix)
    safe_challenge = _safe_key_segment(challenge_id, fallback="unknown-challenge")
    safe_hotkey = _safe_key_segment(miner_hotkey, fallback="unknown-hotkey")
    safe_ts = _safe_float(timestamp)
    ts_ms = max(0, int((time.time() if safe_ts is None else safe_ts) * 1000))
    suffix = _safe_key_segment(unique_id or uuid.uuid4().hex[:12], fallback="0")
    return f"{clean_prefix}/{safe_challenge}/{safe_hotkey}-{ts_ms}-{suffix}.json"


def build_spotcheck_audit_record(
    cfg: SpotcheckConfig,
    target: dict[str, Any],
    *,
    status: str,
    passed: bool,
    reason: str,
    blacklisted: bool,
    queued_for_retry: bool,
    attempts: int,
    image_size_gb: float | None = None,
    checker_result: dict[str, Any] | None = None,
    timestamp: float | None = None,
) -> dict[str, Any]:
    ts = _safe_float(timestamp, ndigits=3)
    if ts is None:
        ts = round(time.time(), 3)
    checker = checker_result if isinstance(checker_result, dict) else {}

    result_payload = {
        "status": status,
        "passed": bool(passed),
        "reason": str(reason),
        "blacklisted": bool(blacklisted),
        "queued_for_retry": bool(queued_for_retry),
        "attempts": max(0, int(attempts)),
        "original_score": _safe_float(target.get("original_score"), ndigits=6),
        "spotcheck_score": _safe_float(checker.get("spotcheck_score"), ndigits=6),
        "score_diff": _safe_float(checker.get("score_diff"), ndigits=6),
        "image_size_gb": _safe_float(image_size_gb, ndigits=4),
        "elapsed_s": _safe_float(checker.get("elapsed_s"), ndigits=3),
        "prediction_count": _safe_int(checker.get("prediction_count")),
        "processing_time": _safe_float(checker.get("processing_time"), ndigits=3),
    }

    payload = {
        "type": AUDIT_RECORD_TYPE,
        "timestamp": ts,
        "challenge_id": str(target.get("challenge_id") or ""),
        "miner_hotkey": str(target.get("miner_hotkey") or ""),
        "image_repo": str(target.get("image_repo") or ""),
        "image_tag": str(target.get("image_tag") or ""),
        "image_digest": str(target.get("image_digest") or ""),
        "scoring_version": _safe_int(target.get("scoring_version")),
        "match_threshold": _safe_float(cfg.match_threshold, ndigits=6),
        "result": result_payload,
    }
    return {
        "version": AUDIT_SCHEMA_VERSION,
        "payload": payload,
    }


def _create_r2_client(cfg: SpotcheckConfig):
    account_id = (cfg.audit_r2_account_id or "").strip()
    if not _VALID_ACCOUNT_ID_RE.fullmatch(account_id):
        raise ValueError("Invalid audit_r2_account_id format")

    from aiobotocore.session import get_session
    from botocore.config import Config as BotoConfig

    session = get_session()
    return session.create_client(
        "s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=cfg.audit_r2_access_key_id.strip(),
        aws_secret_access_key=cfg.audit_r2_secret_access_key.strip(),
        region_name="auto",
        config=BotoConfig(connect_timeout=10, read_timeout=15),
    )


async def _read_body_bytes(response: dict[str, Any], *, timeout_s: float) -> bytes:
    body = response.get("Body")
    if body is None:
        return b""
    try:
        raw = body.read()
        if inspect.isawaitable(raw):
            raw = await asyncio.wait_for(raw, timeout=timeout_s)
        return raw if isinstance(raw, bytes) else str(raw).encode("utf-8")
    finally:
        close = getattr(body, "close", None)
        if callable(close):
            close_result = close()
            if inspect.isawaitable(close_result):
                await close_result


@contextmanager
def _conditional_put_headers(
    client: Any,
    *,
    if_match: str | None = None,
    if_none_match: str | None = None,
):
    events = getattr(getattr(client, "meta", None), "events", None)
    if events is None or (not if_match and not if_none_match):
        yield False
        return

    def _inject(request, **_kwargs):
        if if_match:
            request.headers["If-Match"] = if_match
        if if_none_match:
            request.headers["If-None-Match"] = if_none_match

    unique_id = f"spotcheck-audit-cond-{uuid.uuid4().hex}"
    events.register("before-sign.s3.PutObject", _inject, unique_id=unique_id)
    try:
        yield True
    finally:
        events.unregister("before-sign.s3.PutObject", unique_id=unique_id)


async def _put_conditional_object(
    client: Any,
    *,
    bucket: str,
    key: str,
    body: str,
    content_type: str,
    timeout_s: float,
    if_match: str | None = None,
    if_none_match: str | None = None,
) -> None:
    kwargs: dict[str, Any] = {
        "Bucket": bucket,
        "Key": key,
        "Body": body,
        "ContentType": content_type,
    }
    with _conditional_put_headers(
        client,
        if_match=if_match,
        if_none_match=if_none_match,
    ) as injected_via_events:
        if not injected_via_events and (if_match or if_none_match):
            sig = inspect.signature(client.put_object)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
            if if_match:
                if not (accepts_var_kw or "IfMatch" in sig.parameters):
                    raise RuntimeError(
                        "R2 client does not support conditional If-Match PutObject"
                    )
                kwargs["IfMatch"] = if_match
            if if_none_match:
                if not (accepts_var_kw or "IfNoneMatch" in sig.parameters):
                    raise RuntimeError(
                        "R2 client does not support conditional If-None-Match PutObject"
                    )
                kwargs["IfNoneMatch"] = if_none_match
        await asyncio.wait_for(client.put_object(**kwargs), timeout=timeout_s)


async def _append_index_key(
    client: Any,
    *,
    bucket: str,
    index_key: str,
    new_key: str,
    timeout_s: float,
    max_attempts: int = MAX_INDEX_UPDATE_ATTEMPTS,
) -> bool:
    effective_attempts = max(1, max_attempts)
    for attempt in range(1, effective_attempts + 1):
        response: dict[str, Any] | None = None
        try:
            response = await asyncio.wait_for(
                client.get_object(Bucket=bucket, Key=index_key),
                timeout=timeout_s,
            )
        except Exception as exc:
            if not _is_not_found_error(exc):
                raise

        etag: str | None = None
        if response is None:
            items: set[str] = set()
        else:
            raw_etag = response.get("ETag")
            etag = str(raw_etag).strip() if raw_etag else None
            raw = await _read_body_bytes(response, timeout_s=timeout_s)
            if not etag:
                logger.warning(
                    "Existing audit index %s response missing ETag; skipping unconditional overwrite",
                    index_key,
                )
                return False
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                logger.warning(
                    "Existing audit index %s is invalid JSON; skipping index update to avoid data loss",
                    index_key,
                )
                return False
            if not isinstance(parsed, list):
                logger.warning(
                    "Existing audit index %s is not a JSON list; skipping index update to avoid data loss",
                    index_key,
                )
                return False
            items = {
                entry for entry in parsed if isinstance(entry, str) and entry.strip()
            }

        if new_key in items:
            return True

        items.add(new_key)
        payload = json.dumps(sorted(items), separators=(",", ":"), allow_nan=False)
        try:
            await _put_conditional_object(
                client,
                bucket=bucket,
                key=index_key,
                body=payload,
                content_type="application/json",
                timeout_s=timeout_s,
                if_match=etag if response is not None else None,
                if_none_match="*" if response is None else None,
            )
            return True
        except Exception as exc:
            if not _is_precondition_failed_error(exc):
                raise
            if attempt >= effective_attempts:
                logger.warning(
                    "Audit index %s had concurrent write conflicts after %d attempts; giving up",
                    index_key,
                    attempt,
                )
                return False
            await asyncio.sleep(
                _INDEX_CONFLICT_BACKOFF_S * attempt + random.uniform(0.0, 0.05)
            )
    return False


async def publish_spotcheck_audit(
    cfg: SpotcheckConfig,
    target: dict[str, Any],
    *,
    status: str,
    passed: bool,
    reason: str,
    blacklisted: bool,
    queued_for_retry: bool,
    attempts: int,
    image_size_gb: float | None = None,
    checker_result: dict[str, Any] | None = None,
    client_factory: Callable[[SpotcheckConfig], Any] | None = None,
    timeout_s: float = DEFAULT_AUDIT_UPLOAD_TIMEOUT_S,
) -> str | None:
    hotkey_short = str(target.get("miner_hotkey") or "")[:16]
    challenge_id = str(target.get("challenge_id") or "")

    if cfg.test_mode:
        logger.info(
            "Test mode — skipping public spotcheck audit upload for %s", hotkey_short
        )
        return None

    if not is_audit_r2_configured(cfg):
        logger.debug(
            "Audit R2 not configured — skipping public spotcheck audit upload for %s",
            hotkey_short,
        )
        return None

    now = time.time()
    clean_prefix = _normalize_prefix(cfg.audit_r2_prefix)
    record_key = build_spotcheck_audit_key(
        clean_prefix,
        challenge_id,
        target.get("miner_hotkey"),
        timestamp=now,
    )
    index_key = f"{clean_prefix}/index.json"
    record = build_spotcheck_audit_record(
        cfg,
        target,
        status=status,
        passed=passed,
        reason=reason,
        blacklisted=blacklisted,
        queued_for_retry=queued_for_retry,
        attempts=attempts,
        image_size_gb=image_size_gb,
        checker_result=checker_result,
        timestamp=now,
    )
    body = json.dumps([record], separators=(",", ":"), allow_nan=False)
    factory = client_factory or _create_r2_client

    bucket = cfg.audit_r2_bucket.strip()
    try:
        async with factory(cfg) as client:
            await asyncio.wait_for(
                client.put_object(
                    Bucket=bucket,
                    Key=record_key,
                    Body=body,
                    ContentType="application/json",
                ),
                timeout=timeout_s,
            )
            indexed = await _append_index_key(
                client,
                bucket=bucket,
                index_key=index_key,
                new_key=record_key,
                timeout_s=timeout_s,
            )
            if not indexed:
                logger.warning(
                    "Uploaded spotcheck audit shard %s, but %s was not updated",
                    record_key,
                    index_key,
                )
                return None
        logger.info(
            "Published spotcheck audit log %s (%s/%s)", record_key, status, reason
        )
        return record_key
    except Exception as exc:  # noqa: BLE001 - best-effort audit upload must not break spotcheck
        logger.warning(
            "Failed to publish spotcheck audit log for %s (%s): %s",
            hotkey_short,
            challenge_id,
            exc,
        )
        return None
