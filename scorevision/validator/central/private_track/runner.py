import asyncio
import logging
import os
import random
from dataclasses import asdict
from datetime import datetime, timezone
from json import dumps, loads
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional

import httpx

from scorevision.miner.open_source.chute_template.schemas import TVFrame, TVPredictInput
from scorevision.utils.bittensor_helpers import (
    get_subtensor,
    load_hotkey_keypair,
    reset_subtensor,
)
from scorevision.utils.blacklist import BlacklistAPI, fetch_blacklisted_hotkeys
from scorevision.utils.cloudflare_helpers import emit_shard, index_shard_keys
from scorevision.utils.data_models import SVChallenge, SVEvaluation, SVRunOutput
from scorevision.utils.docker_hub import is_valid_image_digest
from scorevision.utils.manifest import Manifest
from scorevision.utils.r2 import (
    R2Config,
    add_index_key_if_new,
    add_index_keys_if_new,
    central_r2_config,
    create_s3_client,
)
from scorevision.utils.r2_public import (
    fetch_index_keys,
    fetch_shard_lines,
    filter_keys_by_tail,
)
from scorevision.utils.settings import get_settings
from scorevision.utils.signing import build_validator_query_params
from scorevision.validator.central.private_track.benchmark import (
    BenchmarkResult,
    compute_map_at_1s,
)
from scorevision.validator.central.private_track.challenges import (
    Challenge,
    get_challenge_with_ground_truth,
)
from scorevision.validator.central.private_track.miners import (
    ChallengeAttempt,
    send_challenge,
)
from scorevision.validator.central.private_track.registry import (
    RegisteredMiner,
    get_registered_miners,
)
from scorevision.validator.central.private_track.scoring import (
    PRIVATE_SCORING_VERSION,
    score_cricket_prediction_with_breakdown,
    score_predictions_with_breakdown,
    score_tcg_grading_with_breakdown,
)
from scorevision.validator.central.private_track.spotcheck import PendingSpotcheck
from scorevision.validator.central.scheduling import (
    cancel_removed_element_tasks,
    extract_element_tempos,
    get_due_trigger_block,
    load_manifest,
    setup_shutdown_handler,
    update_element_state,
)
from scorevision.validator.models import PrivateEvaluationResult

logger = logging.getLogger(__name__)

shutdown_event = asyncio.Event()

LOG_PREFIX = "[PTRunner] "


def _emit_shard_concurrency() -> int:
    raw = (os.getenv("SCOREVISION_EMIT_SHARD_CONCURRENCY", "1") or "1").strip()
    try:
        val = int(raw)
    except Exception:
        val = 1
    return max(1, val)


_EMIT_SHARD_SEM = asyncio.Semaphore(_emit_shard_concurrency())


async def _run_guarded(coro, *, label: str = "private"):
    queued_at = perf_counter()
    async with _EMIT_SHARD_SEM:
        acquired_at = perf_counter()
        logger.info(
            "[emit-queue:%s] status=acquired wait_ms=%.1f concurrency=%d",
            label,
            (acquired_at - queued_at) * 1000.0,
            _emit_shard_concurrency(),
        )
        try:
            return await coro
        finally:
            logger.info(
                "[emit-queue:%s] status=released hold_ms=%.1f concurrency=%d",
                label,
                (perf_counter() - acquired_at) * 1000.0,
                _emit_shard_concurrency(),
            )


def _ground_truth_count(challenge: Challenge) -> int:
    ground_truth = challenge.ground_truth
    if isinstance(ground_truth, list):
        return len(ground_truth)
    return 1 if ground_truth is not None else 0


def _is_weight_eligible_result(result: dict) -> bool:
    return result.get("timed_out") is not True


def _spotcheck_image_identity(result: dict) -> tuple[str, str, str] | None:
    image_repo = str(result.get("image_repo") or "")
    image_tag = str(result.get("image_tag") or "")
    image_digest = str(result.get("image_digest") or "")
    if not image_repo or not is_valid_image_digest(image_digest):
        return None
    return image_repo, image_tag, image_digest


def _private_responses_r2_config() -> R2Config:
    settings = get_settings()
    bucket = (settings.PRIVATE_RESPONSES_R2_BUCKET or settings.SCOREVISION_BUCKET or "").strip()
    account_id = (
        settings.PRIVATE_RESPONSES_R2_ACCOUNT_ID.get_secret_value()
        or settings.CENTRAL_R2_ACCOUNT_ID.get_secret_value()
    )
    access_key_id = (
        settings.PRIVATE_RESPONSES_R2_WRITE_ACCESS_KEY_ID.get_secret_value()
        or settings.CENTRAL_R2_WRITE_ACCESS_KEY_ID.get_secret_value()
    )
    secret_access_key = (
        settings.PRIVATE_RESPONSES_R2_WRITE_SECRET_ACCESS_KEY.get_secret_value()
        or settings.CENTRAL_R2_WRITE_SECRET_ACCESS_KEY.get_secret_value()
    )
    return R2Config(
        bucket=bucket,
        account_id=account_id,
        access_key_id=access_key_id,
        secret_access_key=secret_access_key,
        concurrency=settings.CENTRAL_R2_CONCURRENCY,
    )


def _private_responses_read_r2_config() -> R2Config:
    settings = get_settings()
    bucket = (settings.PRIVATE_RESPONSES_R2_BUCKET or settings.SCOREVISION_BUCKET or "").strip()
    account_id = (
        settings.PRIVATE_RESPONSES_R2_ACCOUNT_ID.get_secret_value()
        or settings.CENTRAL_R2_ACCOUNT_ID.get_secret_value()
    )
    access_key_id = (
        settings.PRIVATE_RESPONSES_R2_READ_ACCESS_KEY_ID.get_secret_value()
        or settings.PRIVATE_RESPONSES_R2_WRITE_ACCESS_KEY_ID.get_secret_value()
        or settings.CENTRAL_R2_WRITE_ACCESS_KEY_ID.get_secret_value()
    )
    secret_access_key = (
        settings.PRIVATE_RESPONSES_R2_READ_SECRET_ACCESS_KEY.get_secret_value()
        or settings.PRIVATE_RESPONSES_R2_WRITE_SECRET_ACCESS_KEY.get_secret_value()
        or settings.CENTRAL_R2_WRITE_SECRET_ACCESS_KEY.get_secret_value()
    )
    return R2Config(
        bucket=bucket,
        account_id=account_id,
        access_key_id=access_key_id,
        secret_access_key=secret_access_key,
        concurrency=settings.CENTRAL_R2_CONCURRENCY,
    )


MAX_PRIVATE_RESPONSE_LOOKUPS = 16


def _parse_commit_block_from_prefix(prefix: str) -> int:
    parts = [p for p in prefix.strip("/").split("/") if p]
    if not parts:
        return -1
    try:
        return int(parts[-1])
    except ValueError:
        return -1


async def _fetch_private_response_blob(
    chosen: dict[str, Any],
    miner: RegisteredMiner,
) -> dict[str, Any] | None:
    """Fetch the miner's stored original response blob from private R2."""
    challenge_id = str(chosen.get("challenge_id") or "").strip()
    if not challenge_id:
        return None

    cfg = _private_responses_read_r2_config()
    if not (cfg.bucket and cfg.account_id and cfg.access_key_id and cfg.secret_access_key):
        return None

    prefix = (get_settings().PRIVATE_RESPONSES_R2_PREFIX or "private_responses").strip().strip("/")
    direct_key = str(chosen.get("private_responses_key") or "").strip()

    raw_block = chosen.get("block")
    block_i: int | None = None
    if raw_block is not None:
        try:
            block_i = int(raw_block)
        except (TypeError, ValueError):
            block_i = None

    lookups = 0

    async def _try_get(client, key: str) -> dict[str, Any] | None:
        nonlocal lookups
        if lookups >= MAX_PRIVATE_RESPONSE_LOOKUPS:
            return None
        lookups += 1
        try:
            resp = await client.get_object(Bucket=cfg.bucket, Key=key)
            body = await resp["Body"].read()
            data = loads(body.decode("utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        if str(data.get("challenge_id") or "") != challenge_id:
            return None
        if str(data.get("miner_hotkey") or "") != miner.hotkey:
            return None
        return data

    try:
        async with create_s3_client(
            cfg, error_message="Private R2 is not configured"
        ) as client:
            if direct_key:
                blob = await _try_get(client, direct_key)
                if blob is not None:
                    return blob

            if block_i is None:
                return None

            element_prefixes: list[str] = []
            raw_element = str(chosen.get("element_id") or "").strip()
            if raw_element:
                safe_element = raw_element.replace("/", "_")
                element_prefixes.append(f"{prefix}/{safe_element}/")
            else:
                listed = await client.list_objects_v2(
                    Bucket=cfg.bucket,
                    Prefix=f"{prefix}/",
                    Delimiter="/",
                    MaxKeys=32,
                )
                for cp in listed.get("CommonPrefixes") or []:
                    cp_prefix = str(cp.get("Prefix") or "")
                    if cp_prefix:
                        element_prefixes.append(cp_prefix)

            current_commit_str = f"{max(0, int(miner.commit_block)):09d}"
            filename = f"responses/{block_i:09d}-{challenge_id}.json"

            # Fast O(1) path: current commit_block under each candidate element prefix.
            for elem_prefix in element_prefixes:
                if lookups >= MAX_PRIVATE_RESPONSE_LOOKUPS:
                    return None
                key = f"{elem_prefix}{miner.hotkey}/{current_commit_str}/{filename}"
                blob = await _try_get(client, key)
                if blob is not None:
                    return blob

            # Fallback if the miner upgraded commit_block after the historical shard.
            for elem_prefix in element_prefixes:
                if lookups >= MAX_PRIVATE_RESPONSE_LOOKUPS:
                    return None
                miner_prefix = f"{elem_prefix}{miner.hotkey}/"
                listed_commits = await client.list_objects_v2(
                    Bucket=cfg.bucket,
                    Prefix=miner_prefix,
                    Delimiter="/",
                    MaxKeys=64,
                )
                commit_prefixes = [
                    str(cp.get("Prefix") or "")
                    for cp in (listed_commits.get("CommonPrefixes") or [])
                    if cp.get("Prefix")
                ]
                commit_prefixes.sort(
                    key=lambda p: (
                        0 if _parse_commit_block_from_prefix(p) <= block_i else 1,
                        -_parse_commit_block_from_prefix(p),
                    )
                )
                for commit_prefix in commit_prefixes:
                    if lookups >= MAX_PRIVATE_RESPONSE_LOOKUPS:
                        return None
                    if commit_prefix.rstrip("/").endswith(f"/{current_commit_str}"):
                        continue
                    blob = await _try_get(client, f"{commit_prefix}{filename}")
                    if blob is not None:
                        return blob
    except Exception as exc:
        logger.warning(
            "%sFailed to fetch private response blob for miner=%s challenge=%s: %s",
            LOG_PREFIX,
            miner.hotkey,
            challenge_id,
            exc,
        )
    return None


async def _upload_to_private_r2(
    key: str,
    payload: dict,
    label: str,
    *,
    trace_id: str,
) -> str | None:
    cfg = _private_responses_r2_config()
    if not (cfg.bucket and cfg.account_id and cfg.access_key_id and cfg.secret_access_key):
        logger.warning("%sPrivate R2 not configured, skipping upload of %s", LOG_PREFIX, label)
        return None

    client_factory = lambda: create_s3_client(cfg, error_message="Private R2 is not configured")
    try:
        async def _upload():
            serialize_started = perf_counter()
            logger.info("[emit:%s] stage=object_serialize status=start", trace_id)
            body = dumps(payload, separators=(",", ":"))
            body_bytes = len(body.encode())
            logger.info(
                "[emit:%s] stage=object_serialize status=done duration_ms=%.1f bytes=%d",
                trace_id,
                (perf_counter() - serialize_started) * 1000.0,
                body_bytes,
            )

            async with client_factory() as client:
                put_started = perf_counter()
                logger.info(
                    "[emit:%s] stage=object_put status=start bytes=%d key=%s",
                    trace_id,
                    body_bytes,
                    key,
                )
                await client.put_object(
                    Bucket=cfg.bucket,
                    Key=key,
                    Body=body,
                    ContentType="application/json",
                )
                logger.info(
                    "[emit:%s] stage=object_put status=done duration_ms=%.1f bytes=%d",
                    trace_id,
                    (perf_counter() - put_started) * 1000.0,
                    body_bytes,
                )
            return key

        return await _run_guarded(_upload(), label=trace_id)
    except Exception as e:
        logger.error("%sFailed to upload %s: %s", LOG_PREFIX, label, e)
        return None


async def _upload_private_response_blob(
    *,
    element_id: str,
    miner: RegisteredMiner,
    challenge: Challenge,
    block: int,
    response_predictions: list[dict] | None,
    pillar_weights: dict[str, float] | None = None,
) -> str | None:
    if response_predictions is None:
        return None

    prefix = (get_settings().PRIVATE_RESPONSES_R2_PREFIX or "private_responses").strip().strip("/")
    safe_element = (element_id or "unknown-element").replace("/", "_")
    key = (
        f"{prefix}/{safe_element}/{miner.hotkey}/{max(0, int(miner.commit_block)):09d}/"
        f"responses/{block:09d}-{challenge.challenge_id}.json"
    )
    payload: dict[str, Any] = {
        "track": "private",
        "element_id": element_id,
        "groundtruth_type": challenge.groundtruth_type,
        "challenge_id": challenge.challenge_id,
        "video_url": challenge.video_url,
        "frames": [frame.model_dump(mode="json") for frame in (challenge.payload_frames or [])] or None,
        "miner_hotkey": miner.hotkey,
        "miner_uid": miner.uid,
        "predictions": response_predictions,
    }
    if pillar_weights:
        payload["pillar_weights"] = pillar_weights
    if challenge.image_url:
        payload["image_url"] = challenge.image_url
    trace_id = (
        f"private-response:{safe_element}:{miner.hotkey[:6]}:"
        f"{challenge.challenge_id[:8]}"
    )
    return await _upload_to_private_r2(
        key,
        payload,
        f"response blob for miner {miner.hotkey}",
        trace_id=trace_id,
    )


async def _upload_benchmark_result(
    *,
    element_id: str,
    miner: RegisteredMiner,
    challenge: Challenge,
    block: int,
    benchmark_result: BenchmarkResult,
) -> str | None:
    settings = get_settings()
    prefix = (settings.PRIVATE_BENCHMARK_R2_PREFIX or "private_benchmark").strip().strip("/")
    safe_element = (element_id or "unknown-element").replace("/", "_")
    key = (
        f"{prefix}/{safe_element}/{miner.hotkey}/{max(0, int(miner.commit_block)):09d}/"
        f"benchmark/{block:09d}-{challenge.challenge_id}.json"
    )
    payload = {
        "track": "private",
        "element_id": element_id,
        "challenge_id": challenge.challenge_id,
        "miner_hotkey": miner.hotkey,
        "miner_uid": miner.uid,
        "block": block,
        "benchmark_version": settings.BENCHMARK_VERSION,
        "map_at_1s": benchmark_result.map_at_1s,
        "per_action_ap": benchmark_result.per_action_ap,
    }
    trace_id = (
        f"private-benchmark:{safe_element}:{miner.hotkey[:6]}:"
        f"{challenge.challenge_id[:8]}"
    )
    return await _upload_to_private_r2(
        key,
        payload,
        f"benchmark for miner {miner.hotkey}",
        trace_id=trace_id,
    )


_PUBLIC_SHARD_FIELDS = {
    "score", "challenge_id", "miner_hotkey", "miner_uid",
    "block", "timestamp", "image_repo", "image_tag",
    "image_digest", "scoring_version", "timed_out",
    "benchmark_map_at_1s",
}


def _strip_for_public_shard(result: dict) -> dict:
    public_result = {k: v for k, v in result.items() if k in _PUBLIC_SHARD_FIELDS}
    gt_type = result.get("groundtruth_type")
    if gt_type in ("tcg_grading", "cricket_delivery"):
        public_result["element_id"] = result.get("element_id")
        public_result["groundtruth_type"] = gt_type
    return public_result


async def _upload_shard(results: list[dict], block: int, hotkey_ss58: str) -> str | None:
    settings = get_settings()
    prefix = settings.PRIVATE_R2_RESULTS_PREFIX
    key = f"{prefix}/{block:09d}-{hotkey_ss58}.json"
    index_key = f"{prefix}/indexprivate.json"

    cfg = central_r2_config(settings)
    client_factory = lambda: create_s3_client(
        cfg, error_message="Central R2 not configured for private track"
    )
    trace_id = f"private-final-shard:{hotkey_ss58[:6]}:{block}"

    try:
        async def _upload():
            serialize_started = perf_counter()
            logger.info("[emit:%s] stage=object_serialize status=start", trace_id)
            body = dumps(
                [_strip_for_public_shard(r) for r in results],
                separators=(",", ":"),
            )
            body_bytes = len(body.encode())
            logger.info(
                "[emit:%s] stage=object_serialize status=done duration_ms=%.1f bytes=%d",
                trace_id,
                (perf_counter() - serialize_started) * 1000.0,
                body_bytes,
            )

            async with client_factory() as client:
                put_started = perf_counter()
                logger.info(
                    "[emit:%s] stage=object_put status=start bytes=%d key=%s",
                    trace_id,
                    body_bytes,
                    key,
                )
                await client.put_object(
                    Bucket=cfg.bucket,
                    Key=key,
                    Body=body,
                    ContentType="application/json",
                )
                logger.info(
                    "[emit:%s] stage=object_put status=done duration_ms=%.1f bytes=%d",
                    trace_id,
                    (perf_counter() - put_started) * 1000.0,
                    body_bytes,
                )
            await add_index_key_if_new(
                client_factory=client_factory,
                bucket=cfg.bucket,
                key=key,
                index_key=index_key,
                trace_id=trace_id,
            )
            logger.info("Uploaded shard: %s", key)
            return key

        return await _run_guarded(_upload(), label=trace_id)
    except Exception as e:
        logger.error("Failed to upload shard: %s", e)
        return None


async def _fetch_recent_results(tail_blocks: int = 14400) -> list[dict]:
    settings = get_settings()
    public_index_url = settings.PRIVATE_R2_PUBLIC_INDEX_URL
    if not public_index_url:
        return []

    index_keys = await fetch_index_keys(public_index_url)
    if not index_keys:
        return []

    filtered, _, _ = filter_keys_by_tail(index_keys, tail_blocks)
    all_results: list[dict] = []
    for key in filtered:
        lines = await fetch_shard_lines(public_index_url, key)
        all_results.extend(lines)
    return all_results


async def _push_pending_spotcheck(spotcheck: PendingSpotcheck, keypair=None) -> bool:
    settings = get_settings()
    api_url = settings.PRIVATE_SPOTCHECK_API_URL
    if not api_url:
        logger.error("PRIVATE_SPOTCHECK_API_URL not configured")
        return False

    try:
        body = spotcheck.model_dump_json().encode()
        headers = {"Content-Type": "application/json"}
        params = build_validator_query_params(keypair) if keypair else None

        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{api_url}/api/spotchecks/pending",
                params=params,
                content=body,
                headers=headers,
            )
            response.raise_for_status()
        logger.info("Pushed pending spotcheck for miner %s", spotcheck.miner_hotkey)
        return True
    except Exception as e:
        logger.error("Failed to push pending spotcheck: %s", e)
        return False


def _safe_compute_benchmark(
    predictions: list,
    ground_truth: list,
    miner_hotkey: str,
) -> BenchmarkResult | None:
    try:
        return compute_map_at_1s(predictions, ground_truth)
    except Exception as e:
        logger.error(
            "%sBenchmark computation failed for miner %s: %s",
            LOG_PREFIX,
            miner_hotkey,
            e,
        )
        return None


async def _challenge_miner(
    miner: RegisteredMiner,
    challenge: Challenge,
    keypair,
    timeout: float,
    block: int,
    element_id: str,
    pillar_weights: dict[str, float] | None,
    image_digest: str,
    *,
    attempt: ChallengeAttempt | None = None,
) -> tuple[dict, list[dict] | None, BenchmarkResult | None]:
    try:
        if attempt is None:
            attempt = await send_challenge(miner, challenge, keypair, timeout=timeout)
        response = attempt.response
        is_scored = response is not None and not attempt.timed_out
        response_predictions = None
        benchmark_result = None

        if is_scored:
            if challenge.groundtruth_type == "tcg_grading":
                tcg_prediction = response.prediction if response.is_tcg_grading else None
                score, field_breakdown = score_tcg_grading_with_breakdown(
                    tcg_prediction,
                    challenge.ground_truth,
                )
                score_breakdown = {"tcg_grading": score, **field_breakdown}
                pred_count = response.prediction_count if tcg_prediction else 0
                response_predictions = (
                    [tcg_prediction.model_dump(mode="json")] if tcg_prediction else []
                )
                benchmark_result = None
            elif challenge.groundtruth_type == "cricket_delivery":
                cricket_prediction = None
                if response.prediction is not None and hasattr(response.prediction, "item"):
                    cricket_prediction = response.prediction.item
                score, field_breakdown = score_cricket_prediction_with_breakdown(
                    cricket_prediction,
                    challenge.ground_truth,
                )
                if pillar_weights and "cricket_scoring" in pillar_weights:
                    score_breakdown = {"cricket_scoring": score}
                else:
                    score_breakdown = field_breakdown
                pred_count = response.prediction_count
                response_predictions = (
                    [cricket_prediction.model_dump(mode="json")] if cricket_prediction else []
                )
                benchmark_result = None
            else:
                score, score_breakdown = score_predictions_with_breakdown(
                    response.predictions or [],
                    challenge.ground_truth,
                    pillar_weights=pillar_weights,
                )
                pred_count = len(response.predictions or [])
                response_predictions = [pred.model_dump() for pred in (response.predictions or [])]
                benchmark_result = _safe_compute_benchmark(
                    response.predictions or [], challenge.ground_truth, miner.hotkey
                )
        else:
            score = 0.0
            pred_count = 0
            score_breakdown = {}

        if is_scored:
            benchmark_log = ""
            if benchmark_result is not None:
                benchmark_log = f" mAP@1s={benchmark_result.map_at_1s:.4f}"
            logger.info(
                "Miner %s: score=%.3f%s response_time=%.3fs",
                miner.hotkey,
                score,
                benchmark_log,
                attempt.elapsed_s,
            )
        else:
            logger.warning(
                "Miner %s excluded from private scoring response_time=%.3fs threshold=%.3fs",
                miner.hotkey,
                attempt.elapsed_s,
                timeout,
            )

        return asdict(PrivateEvaluationResult(
            challenge_id=challenge.challenge_id,
            element_id=element_id,
            miner_hotkey=miner.hotkey,
            miner_uid=miner.uid,
            score=score,
            prediction_count=pred_count,
            ground_truth_count=_ground_truth_count(challenge),
            processing_time=attempt.elapsed_s,
            timestamp=datetime.now(timezone.utc).isoformat(),
            block=block,
            video_url=challenge.video_url or challenge.image_url or "",
            response_time_s=attempt.elapsed_s,
            timed_out=attempt.timed_out,
            image_repo=miner.image_repo,
            image_tag=miner.image_tag,
            image_digest=image_digest,
            scoring_version=PRIVATE_SCORING_VERSION,
            score_breakdown=score_breakdown,
            groundtruth_type=challenge.groundtruth_type,
        )), response_predictions, benchmark_result
    except Exception as e:
        logger.error("Miner %s challenge processing failed: %s", miner.hotkey, e)
        return asdict(PrivateEvaluationResult(
            challenge_id=challenge.challenge_id,
            element_id=element_id,
            miner_hotkey=miner.hotkey,
            miner_uid=miner.uid,
            score=0.0,
            prediction_count=0,
            ground_truth_count=_ground_truth_count(challenge),
            processing_time=0.0,
            timestamp=datetime.now(timezone.utc).isoformat(),
            block=block,
            video_url=challenge.video_url or challenge.image_url or "",
            timed_out=True,
            image_repo=miner.image_repo,
            image_tag=miner.image_tag,
            image_digest=image_digest,
            scoring_version=PRIVATE_SCORING_VERSION,
            score_breakdown={},
            groundtruth_type=challenge.groundtruth_type,
        )), None, None


async def _emit_private_score_to_public_db(
    *,
    element_id: str,
    manifest_hash: str,
    challenge: Challenge,
    miner: RegisteredMiner,
    result: dict,
    private_responses_key: str | None,
    trigger_block: int,
) -> str:
    payload_frames = None
    if challenge.payload_frames:
        payload_frames = [TVFrame(**frame.model_dump(mode="json")) for frame in challenge.payload_frames]

    challenge_obj = SVChallenge(
        env="private-track",
        payload=TVPredictInput(
            url=challenge.video_url or challenge.image_url,
            frames=payload_frames,
            meta={"track": "private"},
        ),
        meta={
            "source": "private_track",
            "task_id": challenge.challenge_id,
        },
        prompt="private-track challenge",
        challenge_id=challenge.challenge_id,
        frame_numbers=[],
        frames=[],
        dense_optical_flow_frames=[],
        api_task_id=challenge.challenge_id,
    )

    latency_ms = float(result.get("response_time_s", 0.0)) * 1000.0
    timed_out = bool(result.get("timed_out", False))
    score = float(result.get("score", 0.0))
    score_breakdown = result.get("score_breakdown") or {"private_track_score": score}
    miner_run = SVRunOutput(
        success=not timed_out,
        latency_ms=latency_ms,
        predictions=None,
        error=None if not timed_out else "private-track timeout",
        model=f"{miner.image_repo}:{miner.image_tag}" if miner.image_repo and miner.image_tag else None,
        latency_p50_ms=latency_ms,
        latency_p95_ms=latency_ms,
        latency_p99_ms=latency_ms,
        latency_max_ms=latency_ms,
    )
    evaluation = SVEvaluation(
        acc_breakdown=score_breakdown,
        acc=score,
        latency_ms=latency_ms,
        score=score,
        details={
            "track": "private",
            "timed_out": timed_out,
            "prediction_count": result.get("prediction_count", 0),
            "ground_truth_count": result.get("ground_truth_count", 0),
        },
        latency_p95_ms=latency_ms,
        latency_pass=not timed_out,
        rtf=None,
    )
    commitment_meta = {
        "track": "private",
        "element_id": element_id,
        "commit_block": miner.commit_block,
        "image_repo": miner.image_repo,
        "image_tag": miner.image_tag,
        "image_digest": result.get("image_digest"),
    }

    return await _run_guarded(
        emit_shard(
            slug=f"private-{miner.uid}",
            challenge=challenge_obj,
            miner_run=miner_run,
            evaluation=evaluation,
            miner_hotkey_ss58=miner.hotkey,
            trigger_block=trigger_block,
            element_id=element_id,
            manifest_hash=manifest_hash,
            lane="private",
            model=miner.image_repo,
            revision=miner.image_tag,
            chute_id=None,
            commitment_meta=commitment_meta,
            commit_block=miner.commit_block,
            store_response_blob=False,
            responses_key_override=private_responses_key,
            update_index=False,
        ),
        label=f"{element_id}:{miner.hotkey[:6]}",
    )


async def _index_private_keys(
    keys: list[str],
    *,
    index_key: str,
    trace_id: str,
) -> None:
    if not keys:
        return
    cfg = _private_responses_r2_config()
    client_factory = lambda: create_s3_client(
        cfg,
        error_message="Private R2 is not configured",
    )
    timeout_s = float(os.getenv("SV_R2_TIMEOUT_S", "60"))
    for attempt in range(1, 4):
        try:
            await asyncio.wait_for(
                add_index_keys_if_new(
                    client_factory=client_factory,
                    bucket=cfg.bucket,
                    keys=keys,
                    index_key=index_key,
                    trace_id=trace_id,
                ),
                timeout=timeout_s,
            )
            return
        except Exception:
            if attempt == 3:
                raise
            logger.warning(
                "[emit:%s] stage=index_batch status=retry attempt=%d/3 keys=%d",
                trace_id,
                attempt,
                len(keys),
            )
            await asyncio.sleep(0.5 * (2 ** (attempt - 1)))


async def _index_private_evaluations(keys: list[str], *, trace_id: str) -> None:
    if not keys:
        return
    timeout_s = float(os.getenv("SV_R2_TIMEOUT_S", "60"))
    for attempt in range(1, 4):
        try:
            await asyncio.wait_for(
                index_shard_keys(keys, lane="private", trace_id=trace_id),
                timeout=timeout_s,
            )
            return
        except Exception:
            if attempt == 3:
                raise
            logger.warning(
                "[emit:%s] stage=index_batch status=retry attempt=%d/3 keys=%d",
                trace_id,
                attempt,
                len(keys),
            )
            await asyncio.sleep(0.5 * (2 ** (attempt - 1)))


def _log_runner_task_failure(task: asyncio.Task, element_id: str, block: int) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is None:
        return
    logger.exception(
        "%sElement task failed (element_id=%s block=%s): %s",
        LOG_PREFIX,
        element_id,
        block,
        exc,
    )


async def _run_challenge_for_element(
    element_id: str,
    manifest: Manifest,
    block: int,
    keypair,
    subtensor,
) -> None:
    try:
        settings = get_settings()
        element = manifest.get_element(element_id)
        raw_groundtruth_type = getattr(element, "groundtruth_type", "soccer_action")
        groundtruth_type = (
            str(raw_groundtruth_type.value)
            if hasattr(raw_groundtruth_type, "value")
            else str(raw_groundtruth_type or "soccer_action")
        )
        pillar_weights: dict[str, float] | None = None
        if element and element.metrics and element.metrics.pillars:
            pillar_weights = {
                str(k.value if hasattr(k, "value") else k): float(v)
                for k, v in element.metrics.pillars.items()
            }

        blacklist_api = None
        if settings.BLACKLIST_API_URL:
            blacklist_api = BlacklistAPI(settings.BLACKLIST_API_URL, keypair)

        metagraph = await subtensor.metagraph(settings.SCOREVISION_NETUID)
        blacklist = await fetch_blacklisted_hotkeys(blacklist_api)
        miners = await get_registered_miners(
            subtensor,
            metagraph,
            blacklist,
            element_id=element_id,
        )

        if not miners:
            logger.warning("%sNo registered private track miners for element=%s", LOG_PREFIX, element_id)
            return

        challenge = await get_challenge_with_ground_truth(
            manifest_hash=manifest.hash,
            element_id=element_id,
            keypair=keypair,
            groundtruth_type=groundtruth_type,
        )
        if not challenge:
            logger.warning("%sNo valid challenge for element=%s", LOG_PREFIX, element_id)
            return

        logger.info(
            "%sSending challenge %s to %d miners (element=%s)",
            LOG_PREFIX,
            challenge.challenge_id,
            len(miners),
            element_id,
        )

        attempts = list(await asyncio.gather(*[
            send_challenge(
                miner,
                challenge,
                keypair,
                timeout=settings.PRIVATE_MINER_TIMEOUT_S,
            )
            for miner in miners
        ]))

        outcomes = []
        for miner, attempt in zip(miners, attempts):
            outcomes.append(await _challenge_miner(
                miner,
                challenge,
                keypair,
                settings.PRIVATE_MINER_TIMEOUT_S,
                block,
                element_id,
                pillar_weights,
                miner.image_digest,
                attempt=attempt,
            ))

        results: list[dict] = []
        evaluation_index_keys: list[str] = []
        benchmark_index_keys: list[str] = []
        for miner, (result, response_predictions, benchmark_result) in zip(miners, outcomes):
            private_responses_key = await _upload_private_response_blob(
                element_id=element_id,
                miner=miner,
                challenge=challenge,
                block=block,
                response_predictions=response_predictions,
                pillar_weights=pillar_weights,
            )
            result["private_responses_key"] = private_responses_key
            if benchmark_result is not None:
                result["benchmark_map_at_1s"] = float(benchmark_result.map_at_1s)
            results.append(result)

            if benchmark_result is not None:
                benchmark_key = await _upload_benchmark_result(
                    element_id=element_id,
                    miner=miner,
                    challenge=challenge,
                    block=block,
                    benchmark_result=benchmark_result,
                )
                if isinstance(benchmark_key, str) and benchmark_key:
                    benchmark_index_keys.append(benchmark_key)
            try:
                evaluation_key = await _emit_private_score_to_public_db(
                    element_id=element_id,
                    manifest_hash=manifest.hash,
                    challenge=challenge,
                    miner=miner,
                    result=result,
                    private_responses_key=private_responses_key,
                    trigger_block=block,
                )
                if isinstance(evaluation_key, str) and evaluation_key:
                    evaluation_index_keys.append(evaluation_key)
            except Exception as e:
                logger.error(
                    "%sFailed to emit private score to public db for miner=%s: %s",
                    LOG_PREFIX,
                    miner.hotkey,
                    e,
                )

        safe_element = (element_id or "unknown-element").replace("/", "_")
        if evaluation_index_keys:
            await _run_guarded(
                _index_private_evaluations(
                    evaluation_index_keys,
                    trace_id=f"private-index-batch:{safe_element}:{block}",
                ),
                label=f"private-index-batch:{safe_element}:{block}",
            )

        if benchmark_index_keys:
            benchmark_prefix = (
                settings.PRIVATE_BENCHMARK_R2_PREFIX or "private_benchmark"
            ).strip().strip("/")
            await _run_guarded(
                _index_private_keys(
                    benchmark_index_keys,
                    index_key=f"{benchmark_prefix}/index.json",
                    trace_id=f"private-benchmark-index-batch:{safe_element}:{block}",
                ),
                label=f"private-benchmark-index-batch:{safe_element}:{block}",
            )

        await _upload_shard(results, block, keypair.ss58_address)
    except Exception:
        logger.exception(
            "%sUnhandled error while running element_id=%s at block=%s",
            LOG_PREFIX,
            element_id,
            block,
        )
        raise


def _trigger_scheduled_runners(
    element_state: Dict[str, Dict[str, Any]],
    block: int,
    manifest: Manifest,
    keypair,
    subtensor,
) -> None:
    for element_id, entry in element_state.items():
        task = entry.get("task")
        trigger_block = get_due_trigger_block(entry, block)

        if trigger_block is None:
            continue

        if task is not None and not task.done():
            logger.info("%selement_id=%s still running; skipping at block=%s", LOG_PREFIX, element_id, trigger_block)
        else:
            if trigger_block != block:
                logger.warning(
                    "%sCaught up missed trigger for element_id=%s scheduled_block=%s current_block=%s",
                    LOG_PREFIX,
                    element_id,
                    trigger_block,
                    block,
                )
            logger.info("%sTriggering challenge for element_id=%s at block=%s", LOG_PREFIX, element_id, trigger_block)
            task = asyncio.create_task(
                _run_challenge_for_element(element_id, manifest, trigger_block, keypair, subtensor)
            )
            task.add_done_callback(lambda t, e=element_id, b=trigger_block: _log_runner_task_failure(t, e, b))
            entry["task"] = task


async def challenge_loop(path_manifest: Path | None = None) -> None:
    settings = get_settings()
    keypair = load_hotkey_keypair(
        settings.BITTENSOR_WALLET_COLD,
        settings.BITTENSOR_WALLET_HOT,
    )
    default_element_tempo = settings.RUNNER_DEFAULT_ELEMENT_TEMPO
    get_block_timeout = settings.RUNNER_GET_BLOCK_TIMEOUT_S
    wait_block_timeout = settings.RUNNER_WAIT_BLOCK_TIMEOUT_S
    reconnect_delay = settings.RUNNER_RECONNECT_DELAY_S

    setup_shutdown_handler(shutdown_event)

    subtensor = None
    element_state: Dict[str, Dict[str, Any]] = {}
    manifest: Optional[Manifest] = None
    manifest_hash: Optional[str] = None

    logger.info("%sStarting (manifest-driven scheduling)", LOG_PREFIX)

    while not shutdown_event.is_set():
        try:
            if subtensor is None:
                logger.info("%s(re)connecting subtensor...", LOG_PREFIX)
                try:
                    subtensor = await get_subtensor()
                except Exception as e:
                    logger.warning(
                        "%ssubtensor connect failed: %s: %r → retrying in %.1fs",
                        LOG_PREFIX,
                        type(e).__name__,
                        e,
                        reconnect_delay,
                    )
                    reset_subtensor()
                    subtensor = None
                    await asyncio.sleep(reconnect_delay)
                    continue

            try:
                block = await asyncio.wait_for(subtensor.get_current_block(), timeout=get_block_timeout)
            except asyncio.TimeoutError:
                logger.warning("%sget_current_block() timed out → resetting", LOG_PREFIX)
                reset_subtensor()
                subtensor = None
                await asyncio.sleep(2.0)
                continue
            except Exception as err:
                logger.warning(
                    "%sget_current_block error (%s: %r) → resetting",
                    LOG_PREFIX,
                    type(err).__name__,
                    err,
                    exc_info=True,
                )
                reset_subtensor()
                subtensor = None
                await asyncio.sleep(2.0)
                continue

            try:
                new_manifest = await load_manifest(path_manifest, settings, block)
            except Exception as e:
                logger.error(
                    "%sFailed to load manifest at block %s: %s: %r",
                    LOG_PREFIX,
                    block,
                    type(e).__name__,
                    e,
                )
                try:
                    await asyncio.wait_for(subtensor.wait_for_block(), timeout=wait_block_timeout)
                except asyncio.TimeoutError:
                    continue
                except Exception as err:
                    logger.warning(
                        "%swait_for_block error (%s: %r); resetting",
                        LOG_PREFIX,
                        type(err).__name__,
                        err,
                        exc_info=True,
                    )
                    reset_subtensor()
                    subtensor = None
                    await asyncio.sleep(2.0)
                continue

            new_hash = new_manifest.hash
            if manifest is None or new_hash != manifest_hash:
                logger.info("%sManifest hash changed (old=%s new=%s) → rebuilding element_state", LOG_PREFIX, manifest_hash, new_hash)
                manifest = new_manifest
                manifest_hash = new_hash
                element_tempos = extract_element_tempos(manifest, default_element_tempo, track_filter="private")
                cancel_removed_element_tasks(element_state, element_tempos, log_prefix=LOG_PREFIX)
                update_element_state(element_state, element_tempos, block, log_prefix=LOG_PREFIX)
            else:
                manifest = new_manifest

            if not element_state:
                logger.warning("%sNo private-track elements in manifest at block=%s", LOG_PREFIX, block)
            else:
                _trigger_scheduled_runners(element_state, block, manifest, keypair, subtensor)

            try:
                await asyncio.wait_for(subtensor.wait_for_block(), timeout=wait_block_timeout)
            except asyncio.TimeoutError:
                continue
            except Exception as err:
                logger.warning(
                    "%swait_for_block error (%s: %r); resetting",
                    LOG_PREFIX,
                    type(err).__name__,
                    err,
                    exc_info=True,
                )
                reset_subtensor()
                subtensor = None
                await asyncio.sleep(2.0)
                continue

        except asyncio.CancelledError:
            break

        except Exception as e:
            logger.exception(
                "%sError: %s: %r; resetting subtensor and retrying...",
                LOG_PREFIX,
                type(e).__name__,
                e,
            )
            reset_subtensor()
            subtensor = None
            try:
                await asyncio.wait_for(shutdown_event.wait(), timeout=reconnect_delay)
            except asyncio.TimeoutError:
                pass

    logger.info("%sShutting down gracefully...", LOG_PREFIX)


def _build_pending_spotcheck(
    chosen: dict[str, Any],
    miner: RegisteredMiner,
    coldkey: str,
    response_blob: dict[str, Any] | None = None,
    image_identity: tuple[str, str, str] | None = None,
) -> PendingSpotcheck:
    blob = response_blob if isinstance(response_blob, dict) else {}
    if image_identity is not None:
        image_repo, image_tag, image_digest = image_identity
    else:
        image_repo = chosen.get("image_repo") or miner.image_repo
        image_tag = chosen.get("image_tag") or miner.image_tag
        image_digest = chosen.get("image_digest", "")
    scoring_version = chosen.get("scoring_version", 0)

    groundtruth_type = str(
        chosen.get("groundtruth_type") or blob.get("groundtruth_type") or ""
    ).strip()
    if not groundtruth_type and (chosen.get("image_url") or blob.get("image_url")):
        groundtruth_type = "tcg_grading"

    if groundtruth_type == "tcg_grading":
        challenge_url = str(
            chosen.get("image_url")
            or chosen.get("video_url")
            or blob.get("image_url")
            or blob.get("video_url")
            or ""
        )
    else:
        challenge_url = str(
            chosen.get("video_url")
            or chosen.get("image_url")
            or blob.get("video_url")
            or blob.get("image_url")
            or ""
        )

    pillar_weights = chosen.get("pillar_weights")
    if pillar_weights is None and isinstance(blob.get("pillar_weights"), dict):
        pillar_weights = blob["pillar_weights"]

    original_predictions = chosen.get("original_predictions")
    if original_predictions is None and "predictions" in blob:
        original_predictions = blob.get("predictions")

    return PendingSpotcheck(
        datetime_spotcheck=datetime.now(timezone.utc),
        miner_hotkey=miner.hotkey,
        miner_coldkey=coldkey,
        miner_username=image_repo.split("/")[0] if image_repo else "",
        miner_image_repo=image_repo,
        miner_image_tag=image_tag,
        miner_image_digest=image_digest,
        scoring_version=scoring_version,
        challenge_id=chosen["challenge_id"],
        challenge_url=challenge_url,
        original_score=float(chosen["score"]),
        groundtruth_type=groundtruth_type,
        pillar_weights=pillar_weights,
        original_predictions=original_predictions,
    )


async def spotcheck_loop() -> None:
    settings = get_settings()
    keypair = load_hotkey_keypair(
        settings.BITTENSOR_WALLET_COLD,
        settings.BITTENSOR_WALLET_HOT,
    )
    subtensor = await get_subtensor()

    blacklist_api = None
    if settings.BLACKLIST_API_URL:
        blacklist_api = BlacklistAPI(settings.BLACKLIST_API_URL, keypair)

    while True:
        try:
            metagraph = await subtensor.metagraph(settings.SCOREVISION_NETUID)
            blacklist = await fetch_blacklisted_hotkeys(blacklist_api)
            miners = await get_registered_miners(subtensor, metagraph, blacklist)
            registered_hotkeys = {m.hotkey: m for m in miners}

            if not registered_hotkeys:
                logger.info("No registered miners for spot check")
                await asyncio.sleep(settings.PRIVATE_SPOTCHECK_INTERVAL_S)
                continue

            results = await _fetch_recent_results(tail_blocks=14400)
            if not results:
                logger.info("No recent results for spot check")
                await asyncio.sleep(settings.PRIVATE_SPOTCHECK_INTERVAL_S)
                continue

            eligible = [
                (r, image_identity)
                for r in results
                if r.get("miner_hotkey") in registered_hotkeys
                and _is_weight_eligible_result(r)
                and (image_identity := _spotcheck_image_identity(r)) is not None
            ]
            if not eligible:
                logger.info("No eligible miners with recent results for spot check")
                await asyncio.sleep(settings.PRIVATE_SPOTCHECK_INTERVAL_S)
                continue

            chosen, image_identity = random.choice(eligible)
            miner = registered_hotkeys[chosen["miner_hotkey"]]
            coldkey = metagraph.coldkeys[miner.uid]

            response_blob = await _fetch_private_response_blob(chosen, miner)
            spotcheck = _build_pending_spotcheck(
                chosen,
                miner,
                coldkey,
                response_blob=response_blob,
                image_identity=image_identity,
            )

            await _push_pending_spotcheck(spotcheck, keypair)

        except Exception as e:
            logger.error("Spot check error: %s", e)

        await asyncio.sleep(settings.PRIVATE_SPOTCHECK_INTERVAL_S)


def run_challenge_process() -> None:
    asyncio.run(challenge_loop())


def run_spotcheck_process() -> None:
    asyncio.run(spotcheck_loop())
