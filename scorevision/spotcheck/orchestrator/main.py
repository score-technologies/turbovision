import asyncio
import base64
import binascii
import json
import logging
from urllib.parse import urlparse, urlunparse

from kubernetes import client as k8s
from kubernetes import config as k8s_config

from scorevision.spotcheck.orchestrator.blacklist_client import report_failed_spotcheck
from scorevision.spotcheck.orchestrator.config import SpotcheckConfig, load_config
from scorevision.spotcheck.orchestrator.ground_truth_client import fetch_ground_truth
from scorevision.spotcheck.orchestrator.job_executor import (
    cleanup_job,
    cleanup_miner,
    create_miner_job,
    create_miner_service,
    delete_gpu_nodes,
    gpu_node_exists,
    read_checker_result,
    submit_job,
    wait_for_completion,
    wait_for_miner_ready,
)
from scorevision.spotcheck.orchestrator.job_factory import (
    build_checker_job,
    build_checker_payload_configmap,
    build_miner_job,
    build_miner_network_policy,
    build_miner_service,
    generate_spotcheck_id,
)
from scorevision.spotcheck.orchestrator.miner_registry import fetch_registered_miners
from scorevision.spotcheck.orchestrator.pending_spotcheck_client import (
    fetch_pending_spotchecks,
    remove_completed_spotcheck,
)
from scorevision.spotcheck.runner.url_validator import is_video_url_allowed
from scorevision.utils.docker_hub import (
    check_image_accessible,
    exceeds_size_limit,
    fetch_image_size_gb,
    is_valid_image_digest,
)
from scorevision.validator.central.private_track.scoring import PRIVATE_SCORING_VERSION

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("orchestrator")

INFRASTRUCTURE_REASONS = frozenset(
    {
        "infrastructure_failure",
        "pod_unschedulable",
    }
)
RETRYABLE_CONTAINER_REASONS = frozenset(
    {
        "miner_not_ready",
        "spotcheck_job_timeout",
        "spotcheck_failed",
    }
)


async def run(cfg: SpotcheckConfig) -> None:
    targets = await _resolve_targets(cfg)
    if not targets:
        logger.warning("No valid spotcheck targets found")
        return

    logger.info("Selected %d spotcheck targets", len(targets))

    batch_api, core_api = _connect_k8s()

    for i, target in enumerate(targets):
        logger.info(
            "[%d/%d] %s (image=%s:%s score=%.4f)",
            i + 1,
            len(targets),
            target["miner_hotkey"][:16],
            target["image_repo"],
            target["image_tag"],
            target["original_score"],
        )

        scoring_version = target.get("scoring_version", 0)
        if scoring_version != PRIVATE_SCORING_VERSION:
            logger.info(
                "Skipping %s — scoring version mismatch (result=%d, current=%d)",
                target["miner_hotkey"][:16],
                scoring_version,
                PRIVATE_SCORING_VERSION,
            )
            continue

        try:
            await _run_single_spotcheck(cfg, batch_api, core_api, target)
        except Exception as exc:
            logger.error(
                "Unhandled spotcheck error for %s (keeping queued): %s",
                target["miner_hotkey"][:16],
                exc,
            )
        delete_gpu_nodes(core_api)

    logger.info("Spotcheck batch complete")


async def _resolve_targets(cfg: SpotcheckConfig) -> list[dict]:
    pending = await fetch_pending_spotchecks(cfg.spotcheck_api_url, cfg.auth_token)
    if not pending:
        return []

    if cfg.test_mode:
        logger.info(
            "Test mode — skipping miner registration check, using all %d pending targets",
            len(pending),
        )
        targets = pending
    else:
        miners = await fetch_registered_miners(cfg.netuid, cfg.subtensor_network)
        alive_hotkeys = set(miners.keys())

        targets = []
        for target in pending:
            hotkey = target["miner_hotkey"]
            if hotkey not in alive_hotkeys:
                logger.info("Skipping %s — miner no longer registered", hotkey[:16])
                continue
            targets.append(target)

        logger.info(
            "Pending: %d | Alive miners: %d | Eligible: %d",
            len(pending),
            len(alive_hotkeys),
            len(targets),
        )

    if len(targets) > cfg.max_spotchecks_per_run:
        logger.info(
            "Capping to %d oldest spotchecks (total eligible: %d)",
            cfg.max_spotchecks_per_run,
            len(targets),
        )
        targets = targets[: cfg.max_spotchecks_per_run]

    return targets


async def _run_single_spotcheck(
    cfg: SpotcheckConfig,
    batch_api: k8s.BatchV1Api,
    core_api: k8s.CoreV1Api,
    target: dict,
) -> None:
    hotkey_short = target["miner_hotkey"][:16]
    challenge_id = target["challenge_id"]

    image_ref = str(target.get("image_digest") or "")
    if not is_valid_image_digest(image_ref):
        logger.warning("FAILED %s — missing or invalid image digest", hotkey_short)
        if not cfg.test_mode:
            await report_failed_spotcheck(
                cfg.blacklist_api_url,
                target["miner_hotkey"],
                "invalid_image_digest",
                cfg.auth_token,
            )
            await remove_completed_spotcheck(
                cfg.spotcheck_api_url,
                challenge_id,
                cfg.auth_token,
            )
        else:
            logger.info(
                "Test mode — skipping blacklist report and removal for %s",
                hotkey_short,
            )
        return

    accessible = await check_image_accessible(
        target["image_repo"], image_ref, ghcr_pat=cfg.ghcr_token
    )
    if not accessible:
        logger.warning(
            "FAILED %s — image not accessible (miner has not shared GHCR package with Score)",
            hotkey_short,
        )
        if not cfg.test_mode:
            await report_failed_spotcheck(
                cfg.blacklist_api_url,
                target["miner_hotkey"],
                "image_unavailable",
                cfg.auth_token,
            )
            await remove_completed_spotcheck(cfg.spotcheck_api_url, challenge_id, cfg.auth_token)
        else:
            logger.info("Test mode — skipping blacklist report and removal for %s", hotkey_short)
        return

    image_size_gb = await fetch_image_size_gb(
        target["image_repo"], image_ref, ghcr_pat=cfg.ghcr_token
    )
    if image_size_gb is None:
        logger.warning(
            "Infrastructure failure (image size unavailable), keeping spotcheck queued for %s",
            hotkey_short,
        )
        return

    logger.info("Image %s size: %.2f GB", image_ref, image_size_gb)
    if exceeds_size_limit(image_size_gb, cfg.max_image_size_gb):
        logger.warning(
            "REJECTED %s — image %.2f GB exceeds limit %.0f GB",
            hotkey_short,
            image_size_gb,
            cfg.max_image_size_gb,
        )
        if not cfg.test_mode:
            await report_failed_spotcheck(
                cfg.blacklist_api_url,
                target["miner_hotkey"],
                "image_too_large",
                cfg.auth_token,
            )
            await remove_completed_spotcheck(cfg.spotcheck_api_url, challenge_id, cfg.auth_token)
        else:
            logger.info("Test mode — skipping blacklist report and removal for %s", hotkey_short)
        return

    ground_truth = await fetch_ground_truth(cfg.gt_api_url, target["challenge_id"], cfg.auth_token)
    if not ground_truth:
        logger.warning("Skipping %s — no ground truth", hotkey_short)
        return

    ground_truth_json = json.dumps(ground_truth, separators=(",", ":"))

    for attempt in range(1 + cfg.max_spotcheck_retries):
        if attempt > 0:
            logger.info("Retry %d/%d for %s", attempt, cfg.max_spotcheck_retries, hotkey_short)

        reason = await _attempt_spotcheck(
            cfg,
            batch_api,
            core_api,
            target,
            ground_truth_json,
        )

        if reason is None:
            logger.info("PASSED: %s", hotkey_short)
            if not cfg.test_mode:
                await remove_completed_spotcheck(
                    cfg.spotcheck_api_url, challenge_id, cfg.auth_token
                )
            else:
                logger.info("Test mode — skipping removal for %s", hotkey_short)
            return

        is_infra_failure = reason in INFRASTRUCTURE_REASONS or _is_gpu_preemption(core_api, reason)

        if reason == "image_pull_failed":
            logger.warning("FAILED: %s — image no longer available", hotkey_short)
            if not cfg.test_mode:
                await report_failed_spotcheck(
                    cfg.blacklist_api_url,
                    target["miner_hotkey"],
                    "image_unavailable",
                    cfg.auth_token,
                )
                await remove_completed_spotcheck(
                    cfg.spotcheck_api_url, challenge_id, cfg.auth_token
                )
            else:
                logger.info(
                    "Test mode — skipping blacklist report and removal for %s",
                    hotkey_short,
                )
            return

        if (
            is_infra_failure or reason in RETRYABLE_CONTAINER_REASONS
        ) and attempt < cfg.max_spotcheck_retries:
            logger.warning("Spotcheck failure (%s), will retry %s", reason, hotkey_short)
            continue

        if is_infra_failure:
            logger.warning(
                "Infrastructure failure (%s) after retries, keeping spotcheck queued for %s",
                reason,
                hotkey_short,
            )
            return
        else:
            logger.warning("FAILED: %s — %s", hotkey_short, reason)
            if not cfg.test_mode:
                await report_failed_spotcheck(
                    cfg.blacklist_api_url,
                    target["miner_hotkey"],
                    reason,
                    cfg.auth_token,
                )
            else:
                logger.info("Test mode — skipping blacklist report for %s", hotkey_short)

        if not cfg.test_mode:
            await remove_completed_spotcheck(cfg.spotcheck_api_url, challenge_id, cfg.auth_token)
        else:
            logger.info("Test mode — skipping removal for %s", hotkey_short)
        return


INLINE_ENV_PAYLOAD_LIMIT_BYTES = 32_768
HARD_ENV_PAYLOAD_LIMIT_BYTES = 64_000
# Leave >148 KiB headroom below Kubernetes' 1 MiB (1,048,576-byte) ConfigMap limit.
MAX_CONFIGMAP_PAYLOAD_BYTES = 900_000
MAX_ORIGINAL_PREDICTIONS_PAYLOAD_BYTES = 700_000
MIN_CONFIGMAP_PREDICTIONS_HEADROOM_BYTES = 64_000
CHECKER_INFRA_WAITING_REASONS = frozenset(
    {
        "CreateContainerConfigError",
        "CreateContainerError",
        "ErrImagePull",
        "ImagePullBackOff",
        "InvalidImageName",
    }
)


async def _attempt_spotcheck(
    cfg: SpotcheckConfig,
    batch_api: k8s.BatchV1Api,
    core_api: k8s.CoreV1Api,
    target: dict,
    ground_truth_json: str,
) -> str | None:
    spotcheck_id = generate_spotcheck_id(target["miner_hotkey"], target["challenge_id"])

    allowed_domains = frozenset(
        domain.strip().lower() for domain in cfg.allowed_video_domains.split(",") if domain.strip()
    )
    try:
        miner_video_url = _rewrite_video_url(target["video_url"], allowed_domains)
    except ValueError:
        return "video_url_rejected"

    networking_api = getattr(core_api, "networking_api", None)
    if cfg.enable_network_policy and networking_api is None:
        logger.error("NetworkPolicy enabled but networking_api unavailable — failing closed")
        return "infrastructure_failure"

    miner_job = build_miner_job(
        cfg,
        spotcheck_id=spotcheck_id,
        image_repo=target["image_repo"],
        image_tag=target["image_tag"],
        image_digest=target.get("image_digest", ""),
        miner_hotkey=target["miner_hotkey"],
    )
    network_policy = (
        build_miner_network_policy(cfg, spotcheck_id) if cfg.enable_network_policy else None
    )
    service = build_miner_service(cfg, spotcheck_id)
    raw_orig_preds = target.get("original_predictions")
    orig_preds_json = (
        json.dumps(raw_orig_preds, separators=(",", ":")) if raw_orig_preds is not None else ""
    )
    raw_pillar_weights = target.get("pillar_weights")
    pillar_weights_json = (
        json.dumps(raw_pillar_weights, separators=(",", ":"))
        if raw_pillar_weights is not None
        else ""
    )

    gt_bytes = len(ground_truth_json.encode("utf-8"))
    orig_bytes = len(orig_preds_json.encode("utf-8"))
    payload_bytes = gt_bytes + orig_bytes
    if gt_bytes > MAX_CONFIGMAP_PAYLOAD_BYTES - MIN_CONFIGMAP_PREDICTIONS_HEADROOM_BYTES:
        logger.error(
            "Ground truth payload (%d bytes) exceeds safe ConfigMap limit (%d bytes)",
            gt_bytes,
            MAX_CONFIGMAP_PAYLOAD_BYTES,
        )
        return "infrastructure_failure"
    max_orig_bytes = min(
        MAX_ORIGINAL_PREDICTIONS_PAYLOAD_BYTES,
        MAX_CONFIGMAP_PAYLOAD_BYTES - gt_bytes,
    )
    if orig_bytes > max_orig_bytes:
        logger.warning(
            "Miner original_predictions payload (%d bytes) exceeds safe spotcheck limit (%d bytes)",
            orig_bytes,
            max_orig_bytes,
        )
        return "spotcheck_payload_too_large"

    if not _validate_signing_secret(core_api, cfg):
        return "infrastructure_failure"

    payload_configmap = None
    payload_configmap_name = ""
    if payload_bytes > INLINE_ENV_PAYLOAD_LIMIT_BYTES:
        if hasattr(core_api, "create_namespaced_config_map"):
            payload_configmap = build_checker_payload_configmap(
                cfg,
                spotcheck_id=spotcheck_id,
                ground_truth_json=ground_truth_json,
                original_predictions_json=orig_preds_json,
            )
            payload_configmap_name = payload_configmap.metadata.name
        elif payload_bytes > HARD_ENV_PAYLOAD_LIMIT_BYTES:
            logger.error(
                "Checker payload (%d bytes) exceeds safe env limit and ConfigMap API unavailable",
                payload_bytes,
            )
            return "infrastructure_failure"

    checker_job = build_checker_job(
        cfg,
        spotcheck_id=spotcheck_id,
        challenge_id=target["challenge_id"],
        video_url=miner_video_url,
        ground_truth_json=ground_truth_json,
        original_score=target["original_score"],
        miner_hotkey=target["miner_hotkey"],
        groundtruth_type=str(target.get("groundtruth_type") or ""),
        original_predictions_json=orig_preds_json,
        pillar_weights_json=pillar_weights_json,
        payload_configmap_name=payload_configmap_name,
    )

    miner_job_name = miner_job.metadata.name
    service_name = service.metadata.name
    policy_name = network_policy.metadata.name if network_policy is not None else None
    checker_job_name = None
    policy_created = False
    configmap_created = False
    miner_job_created = False

    try:
        if network_policy is not None:
            try:
                networking_api.create_namespaced_network_policy(cfg.namespace, network_policy)
                policy_created = True
            except Exception as exc:
                logger.error("Failed to create NetworkPolicy %s: %s", policy_name, exc)
                return "infrastructure_failure"

        if payload_configmap is not None:
            try:
                core_api.create_namespaced_config_map(cfg.namespace, payload_configmap)
                configmap_created = True
            except Exception as exc:
                logger.error(
                    "Failed to create payload ConfigMap %s: %s",
                    payload_configmap_name,
                    exc,
                )
                return "infrastructure_failure"

        miner_job_created = True
        create_miner_job(batch_api, miner_job)
        create_miner_service(core_api, service)

        if not wait_for_miner_ready(
            core_api, spotcheck_id, cfg.namespace, cfg.miner_ready_timeout_s
        ):
            if _is_image_pull_failure(core_api, spotcheck_id, cfg.namespace):
                return "image_pull_failed"
            if _is_pod_unschedulable(core_api, spotcheck_id, cfg.namespace):
                return "pod_unschedulable"
            return "miner_not_ready"

        checker_job_name = submit_job(batch_api, checker_job)
        status = wait_for_completion(batch_api, checker_job_name, cfg.namespace)
        result = read_checker_result(core_api, spotcheck_id, cfg.namespace)

        if result:
            logger.info("Result: %s", json.dumps(result))

        if status == "Complete" and result and result.get("status") == "PASS":
            return None

        if result is None and _is_checker_config_failure(core_api, spotcheck_id, cfg.namespace):
            logger.error(
                "Checker pod %s failed due to startup/configuration error; "
                "classifying as infrastructure_failure",
                spotcheck_id,
            )
            return "infrastructure_failure"

        return _failure_reason(status, result)
    finally:
        if checker_job_name:
            cleanup_job(batch_api, checker_job_name, cfg.namespace)
        miner_terminated = True
        if miner_job_created:
            miner_terminated = (
                cleanup_miner(
                    batch_api,
                    core_api,
                    miner_job_name,
                    service_name,
                    cfg.namespace,
                    spotcheck_id=spotcheck_id,
                )
                is True
            )
        if configmap_created and payload_configmap_name:
            try:
                core_api.delete_namespaced_config_map(payload_configmap_name, cfg.namespace)
            except Exception:
                logger.warning(
                    "Failed to delete payload ConfigMap %s in namespace %s",
                    payload_configmap_name,
                    cfg.namespace,
                )
        if policy_created and policy_name and networking_api is not None:
            if not miner_terminated:
                logger.warning(
                    "Retaining network policy %s in namespace %s because miner job/pod "
                    "termination was not confirmed",
                    policy_name,
                    cfg.namespace,
                )
            else:
                try:
                    networking_api.delete_namespaced_network_policy(policy_name, cfg.namespace)
                except Exception:
                    logger.warning(
                        "Failed to delete network policy %s in namespace %s",
                        policy_name,
                        cfg.namespace,
                    )


def _extract_signing_seed(secret: object) -> str | None:
    data = getattr(secret, "data", None)
    string_data = getattr(secret, "string_data", None)
    if data is None and string_data is None:
        return None
    if isinstance(data, dict) and data.get("seed") is not None:
        raw_b64 = data["seed"]
        if not isinstance(raw_b64, (str, bytes)):
            return None
        try:
            decoded = base64.b64decode(raw_b64, validate=True).decode("utf-8").strip()
        except (binascii.Error, ValueError, UnicodeDecodeError):
            return None
        return decoded or None
    if isinstance(string_data, dict) and string_data.get("seed") is not None:
        decoded = str(string_data["seed"]).strip()
        return decoded or None
    return None


def _validate_signing_secret(core_api: k8s.CoreV1Api, cfg: SpotcheckConfig) -> bool:
    if not cfg.signing_secret_name:
        return True
    reader = getattr(core_api, "read_namespaced_secret", None)
    if not callable(reader):
        return True
    try:
        secret = reader(cfg.signing_secret_name, cfg.namespace)
    except Exception as exc:
        if getattr(exc, "status", None) == 403:
            logger.warning(
                "Orchestrator lacks RBAC to read signing Secret %s/%s; "
                "relying on checker pod status inspection",
                cfg.namespace,
                cfg.signing_secret_name,
            )
            return True
        logger.error(
            "Signing Secret %s/%s could not be read (%s)",
            cfg.namespace,
            cfg.signing_secret_name,
            type(exc).__name__,
        )
        return False

    seed = _extract_signing_seed(secret)
    if not seed:
        logger.error(
            "Signing Secret %s/%s is missing a valid non-empty base64 'seed' key",
            cfg.namespace,
            cfg.signing_secret_name,
        )
        return False

    try:
        from bittensor_wallet import Keypair

        Keypair.create_from_seed(seed)
    except Exception as exc:
        logger.error(
            "Signing Secret %s/%s contains an unusable 'seed' (%s)",
            cfg.namespace,
            cfg.signing_secret_name,
            type(exc).__name__,
        )
        return False
    return True


def _is_checker_config_failure(
    core_api: k8s.CoreV1Api,
    spotcheck_id: str,
    namespace: str,
) -> bool:
    selector = f"spotcheck-id={spotcheck_id},role=checker"
    try:
        pods = core_api.list_namespaced_pod(namespace, label_selector=selector)
        for pod in pods.items:
            statuses = list(pod.status.container_statuses or []) + list(
                pod.status.init_container_statuses or []
            )
            for status in statuses:
                if status.state and status.state.waiting:
                    reason = status.state.waiting.reason or ""
                    if reason in CHECKER_INFRA_WAITING_REASONS:
                        return True
            for cond in pod.status.conditions or []:
                if (
                    cond.type == "PodScheduled"
                    and cond.status == "False"
                    and cond.reason == "Unschedulable"
                ):
                    return True
    except Exception:
        pass
    return False


def _is_image_pull_failure(
    core_api: k8s.CoreV1Api,
    spotcheck_id: str,
    namespace: str,
) -> bool:
    selector = f"spotcheck-id={spotcheck_id},role=miner"
    try:
        pods = core_api.list_namespaced_pod(namespace, label_selector=selector)
        for pod in pods.items:
            statuses = pod.status.container_statuses or []
            for status in statuses:
                if status.state and status.state.waiting:
                    reason = status.state.waiting.reason or ""
                    if reason in ("ErrImagePull", "ImagePullBackOff"):
                        return True
    except Exception:
        pass
    return False


def _is_pod_unschedulable(
    core_api: k8s.CoreV1Api,
    spotcheck_id: str,
    namespace: str,
) -> bool:
    selector = f"spotcheck-id={spotcheck_id},role=miner"
    try:
        pods = core_api.list_namespaced_pod(namespace, label_selector=selector)
        for pod in pods.items:
            for cond in getattr(pod.status, "conditions", None) or []:
                if (
                    getattr(cond, "type", "") == "PodScheduled"
                    and getattr(cond, "reason", "") == "Unschedulable"
                ):
                    return True
    except Exception:
        pass
    return False


def _is_gpu_preemption(core_api: k8s.CoreV1Api, reason: str) -> bool:
    if reason not in ("miner_not_ready", "spotcheck_failed", "spotcheck_job_timeout"):
        return False
    return not gpu_node_exists(core_api)


def _failure_reason(status: str, result: dict | None) -> str:
    if result and result.get("reason"):
        reason = str(result["reason"])
        if reason in INFRASTRUCTURE_REASONS:
            return reason
        return f"spotcheck_{reason}"
    if status == "Timeout":
        return "spotcheck_job_timeout"
    return "spotcheck_failed"


def _rewrite_video_url(original_url: str, allowed_domains: frozenset[str]) -> str:
    if not is_video_url_allowed(original_url, allowed_domains):
        raise ValueError("video URL domain is not allowed")
    parsed = urlparse(original_url)
    return urlunparse(parsed._replace(scheme="http", netloc="video-proxy"))


def _connect_k8s() -> tuple[k8s.BatchV1Api, k8s.CoreV1Api]:
    try:
        k8s_config.load_incluster_config()
    except k8s_config.ConfigException:
        k8s_config.load_kube_config()
    batch_api = k8s.BatchV1Api()
    core_api = k8s.CoreV1Api()
    core_api.networking_api = k8s.NetworkingV1Api()
    return batch_api, core_api


if __name__ == "__main__":
    asyncio.run(run(load_config()))
