import math
from collections import Counter, defaultdict, deque
from logging import getLogger

from scorevision.utils.bittensor_helpers import (
    _first_commit_block_by_miner,
    get_subtensor,
    get_validator_indexes_from_chain,
)
from scorevision.utils.cloudflare_helpers import dataset_sv, dataset_sv_multi
from scorevision.utils.compliance_failures import (
    ComplianceFailureTuple,
    is_compliance_tuple_failed,
)
from scorevision.utils.prometheus import (
    CURRENT_WINNER,
    VALIDATOR_MINERS_CONSIDERED,
    VALIDATOR_MINERS_SKIPPED_TOTAL,
    VALIDATOR_WINNER_SCORE,
)
from scorevision.utils.r2_public import extract_element_miner_commit_from_key
from scorevision.utils.settings import get_settings
from scorevision.validator.central.private_track.registry import (
    _has_challenge_axon,
    get_valid_private_commitments,
)
from scorevision.validator.models import OpenSourceMinerMeta
from scorevision.validator.payload import (
    build_winner_meta,
    extract_challenge_id,
    extract_miner_and_score,
    extract_miner_meta,
)
from scorevision.validator.scoring import (
    aggregate_challenge_score_batches_by_miner,
    days_to_blocks,
    pick_winner_with_tiebreak,
    tiebreak_threshold_for_profile,
)

logger = getLogger(__name__)


def _drop_initial_zero_scores(
    scores: list[float], *, max_dropped: int = 5
) -> tuple[list[float], int]:
    dropped = 0
    for score in scores:
        if dropped >= max(0, int(max_dropped)):
            break
        if abs(float(score or 0.0)) <= 1e-12:
            dropped += 1
            continue
        break
    if dropped <= 0:
        return list(scores), 0
    return list(scores[dropped:]), dropped


def _drop_zero_scores(
    scores: list[float], *, max_dropped: int = 2
) -> tuple[list[float], int]:
    """Drop up to ``max_dropped`` zero scores, preserving the remaining order."""
    dropped = 0
    filtered: list[float] = []
    for score in scores:
        if dropped < max(0, int(max_dropped)) and abs(float(score or 0.0)) <= 1e-12:
            dropped += 1
            continue
        filtered.append(score)
    return filtered, dropped


def _drop_initial_zero_challenge_rows(
    rows: list[tuple],
    *,
    max_dropped: int = 5,
) -> tuple[list[tuple], int]:
    """Drop only the leading zero-score challenge rows, preserving their IDs."""
    _filtered_scores, dropped = _drop_initial_zero_scores(
        [float(row[1]) for row in rows],
        max_dropped=max_dropped,
    )
    return list(rows[dropped:]), dropped


def _apply_recent_commit_initial_zero_challenge_filter(
    *,
    challenge_scores_by_validator_miner: dict[tuple[str, int], deque],
    uid_to_hk: dict[int, str],
    first_commit_block_by_hk: dict[str, int],
    max_block: int | None,
    recent_commit_blocks: int,
) -> tuple[dict[tuple[str, int], deque], int]:
    """Apply the score warm-up filter to ordered tie-break challenge rows."""
    filtered: dict[tuple[str, int], deque] = {}
    dropped_total = 0

    for challenge_key, challenge_rows in challenge_scores_by_validator_miner.items():
        _validator_hk, miner_uid = challenge_key
        miner_hk = uid_to_hk.get(miner_uid, "")
        commit_block = first_commit_block_by_hk.get(miner_hk) if miner_hk else None
        should_filter = (
            max_block is not None
            and commit_block is not None
            and int(max_block) - int(commit_block) <= int(recent_commit_blocks)
        )

        rows = list(challenge_rows)
        if should_filter:
            rows, dropped = _drop_initial_zero_challenge_rows(rows)
            dropped_total += dropped
        filtered[challenge_key] = deque(rows, maxlen=challenge_rows.maxlen)

    return filtered, dropped_total


def _extract_sample_block(line: dict, payload: dict, telemetry: dict) -> int | None:
    for block_value in (
        payload.get("block"),
        telemetry.get("block"),
        line.get("block"),
    ):
        if block_value is None:
            continue
        try:
            return int(block_value)
        except Exception:
            continue
    return None


def _extract_sample_commit_block(line: dict) -> int | None:
    for key_name in ("_key", "key", "path", "url"):
        key = line.get(key_name)
        if not key:
            continue
        try:
            _element, _miner, commit_block = extract_element_miner_commit_from_key(
                str(key)
            )
        except Exception:
            continue
        if commit_block >= 0:
            return int(commit_block)
    return None


def _select_representative_commit_block(commit_counts: Counter[int]) -> int | None:
    if not commit_counts:
        return None
    return max(commit_counts.items(), key=lambda item: (int(item[1]), int(item[0])))[0]


def _apply_recent_commit_initial_zero_filter(
    *,
    samples_by_uid: dict[int, list[tuple[int, float]]],
    uid_to_hk: dict[int, str],
    first_commit_block_by_hk: dict[str, int],
    max_block: int | None,
    recent_commit_blocks: int,
    enabled: bool = True,
) -> tuple[dict[int, list[float]], dict[int, int]]:
    filtered_scores_by_uid: dict[int, list[float]] = {}
    dropped_zero_scores_by_uid: dict[int, int] = {}

    for uid, samples in samples_by_uid.items():
        ordered_samples = sorted(samples, key=lambda sample: int(sample[0]))
        ordered_scores = [float(score) for (_block, score) in ordered_samples]
        hk = uid_to_hk.get(uid, "")
        commit_block = first_commit_block_by_hk.get(hk) if hk else None

        should_filter = (
            enabled
            and max_block is not None
            and commit_block is not None
            and int(max_block) - int(commit_block) <= int(recent_commit_blocks)
        )

        if not enabled or not ordered_scores:
            filtered_scores_by_uid[uid] = ordered_scores
            dropped_zero_scores_by_uid[uid] = 0
            continue

        filtered_scores = ordered_scores
        initial_dropped = 0
        if should_filter:
            filtered_scores, initial_dropped = _drop_initial_zero_scores(
                filtered_scores
            )
        filtered_scores, additional_dropped = _drop_zero_scores(filtered_scores)
        filtered_scores_by_uid[uid] = filtered_scores
        dropped_zero_scores_by_uid[uid] = initial_dropped + additional_dropped

    return filtered_scores_by_uid, dropped_zero_scores_by_uid


def compute_adaptive_delta_rel(
    *,
    default_delta_rel: float,
    baseline_theta: float | None,
    min_delta_rel: float = 0.04,
    max_delta_rel: float = 0.175,
) -> float:
    if baseline_theta is None:
        return float(default_delta_rel)
    try:
        base_model_score = float(baseline_theta)
    except Exception:
        return float(default_delta_rel)
    if not math.isfinite(base_model_score):
        return float(default_delta_rel)
    adaptive_delta_rel = (
        min_delta_rel + (max_delta_rel - min_delta_rel) * base_model_score
    )
    return max(min_delta_rel, min(max_delta_rel, adaptive_delta_rel))


async def get_local_fallback_winner_for_element(
    *,
    element_id: str,
    current_window_id: str,
    tail: int,
    m_min: int,
    hk_to_uid: dict[str, int],
    lane: str = "public",
    compliance_failure_tuples: set[ComplianceFailureTuple] | None = None,
) -> tuple[int | None, dict[int, float], dict[str, str | None] | None]:
    settings = get_settings()
    fallback_uid = settings.VALIDATOR_FALLBACK_UID
    sums: dict[int, float] = {}
    cnt: dict[int, int] = {}
    miner_meta_by_hk: dict[str, OpenSourceMinerMeta] = {}

    async for line in dataset_sv(tail, lane=lane):
        try:
            payload = line.get("payload") or {}
            if payload.get("element_id") != element_id:
                continue
            payload_lane = str(payload.get("lane") or "public").strip() or "public"
            if lane and payload_lane != lane:
                continue
            miner_uid, score = extract_miner_and_score(payload, hk_to_uid)
            if miner_uid is None:
                continue
            telemetry = payload.get("telemetry") or {}
            miner_info = telemetry.get("miner") or {}
            miner_hk = (miner_info.get("hotkey") or "").strip()
            commit_block = _extract_sample_commit_block(line)
            if is_compliance_tuple_failed(
                compliance_failure_tuples,
                hotkey=miner_hk,
                element_id=element_id,
                commit_block=commit_block,
            ):
                continue
            miner_meta = extract_miner_meta(payload)
            if miner_meta:
                miner_meta_by_hk[miner_meta.hotkey] = miner_meta
        except Exception:
            continue
        sums[miner_uid] = sums.get(miner_uid, 0.0) + score
        cnt[miner_uid] = cnt.get(miner_uid, 0) + 1

    if not cnt:
        logger.warning(
            "[winner] No local data for element_id=%s window_id=%s -> fallback",
            element_id,
            current_window_id,
        )
        VALIDATOR_MINERS_CONSIDERED.set(0)
        uid_to_hk = {u: hk for hk, u in hk_to_uid.items()}
        return (
            fallback_uid,
            {fallback_uid: 0.0},
            build_winner_meta(fallback_uid, uid_to_hk, miner_meta_by_hk),
        )

    elig = [uid for uid, n in cnt.items() if n >= m_min and uid in sums]
    if not elig:
        logger.warning(
            "[winner] No miner reached %d samples for element_id=%s -> fallback",
            m_min,
            element_id,
        )
        VALIDATOR_MINERS_CONSIDERED.set(0)
        uid_to_hk = {u: hk for hk, u in hk_to_uid.items()}
        return (
            fallback_uid,
            {fallback_uid: 0.0},
            build_winner_meta(fallback_uid, uid_to_hk, miner_meta_by_hk),
        )

    avg = {uid: (sums[uid] / cnt[uid]) for uid in elig}
    VALIDATOR_MINERS_CONSIDERED.set(len(elig))
    winner_uid = max(avg, key=avg.get)
    CURRENT_WINNER.set(winner_uid)
    VALIDATOR_WINNER_SCORE.set(avg.get(winner_uid, 0.0))
    uid_to_hk = {u: hk for hk, u in hk_to_uid.items()}
    return winner_uid, avg, build_winner_meta(winner_uid, uid_to_hk, miner_meta_by_hk)


async def collect_recent_challenge_scores_by_validator_miner(
    tail: int,
    validator_indexes: dict[str, str],
    hk_to_uid: dict[str, int],
    *,
    element_id: str,
    current_window_id: str,
    lane: str = "public",
    K: int | None = 25,
    eligible_uids: set[int] | None = None,
    excluded_uids: set[int] | None = None,
    compliance_failure_tuples: set[ComplianceFailureTuple] | None = None,
    block_at_registration_by_uid: dict[int, int] | None = None,
    enforce_lane: bool = False,
) -> dict[tuple[str, int], deque]:
    normalized_lane = str(lane or "public").strip().lower() or "public"
    challenge_scores: dict[tuple[str, int], deque] = defaultdict(
        lambda: deque(maxlen=K)
    )
    async for line in dataset_sv_multi(
        tail, validator_indexes, element_id=element_id, lane=lane
    ):
        try:
            payload = line.get("payload") or {}
            if payload.get("element_id") != element_id:
                continue
            if enforce_lane:
                payload_lane = (
                    str(payload.get("lane") or line.get("lane") or "public")
                    .strip()
                    .lower()
                    or "public"
                )
                if payload_lane != normalized_lane:
                    continue
            telemetry = payload.get("telemetry") or {}
            miner_info = telemetry.get("miner") or {}
            miner_hk = (miner_info.get("hotkey") or "").strip()
            commit_block = _extract_sample_commit_block(line)
            if is_compliance_tuple_failed(
                compliance_failure_tuples,
                hotkey=miner_hk,
                element_id=element_id,
                commit_block=commit_block,
            ):
                continue
            miner_uid, score = extract_miner_and_score(payload, hk_to_uid)
            if miner_uid is None:
                continue
            if eligible_uids is not None and miner_uid not in eligible_uids:
                continue
            if excluded_uids is not None and miner_uid in excluded_uids:
                continue
            validator_hk = (line.get("hotkey") or "").strip()
            if not validator_hk:
                continue
            challenge_id = extract_challenge_id(payload)
            if not challenge_id:
                continue
            challenge_key = f"{validator_hk}:{challenge_id}"
            challenge_block = _extract_sample_block(line, payload, telemetry) or 0
            if block_at_registration_by_uid is not None:
                reg_block = block_at_registration_by_uid.get(miner_uid)
                if reg_block is not None and challenge_block < reg_block:
                    continue
            challenge_scores[(validator_hk, miner_uid)].append(
                (challenge_key, float(score), int(challenge_block))
            )
        except Exception:
            continue
    return challenge_scores


async def get_winner_for_element(
    *,
    element_id: str,
    current_window_id: str,
    tail: int,
    m_min: int,
    baseline_theta: float | None = None,
    tiebreak_profile: int = 3,
    first_block: int | None = None,
    blacklisted_hotkeys: set[str] | None = None,
    validator_hotkey_ss58: str | None = None,
    lane: str = "public",
    compliance_failure_tuples: set[ComplianceFailureTuple] | None = None,
) -> tuple[
    int | None,
    dict[int, float],
    dict[str, str | None] | None,
    list[dict[str, float | int | str]],
]:
    settings = get_settings()
    subtensor = await get_subtensor()
    netuid = settings.SCOREVISION_NETUID
    mechid = settings.SCOREVISION_MECHID
    fallback_uid = settings.VALIDATOR_FALLBACK_UID
    normalized_lane = str(lane or "public").strip() or "public"

    meta = await subtensor.metagraph(netuid, mechid=mechid)
    if blacklisted_hotkeys is None:
        blacklisted_hotkeys = set()
    hk_to_uid = {
        hk: i for i, hk in enumerate(meta.hotkeys) if hk not in blacklisted_hotkeys
    }
    valid_private_commitments: dict[str, tuple[int, dict]] = {}
    earliest_private_commit_blocks: dict[str, int] = {}
    if normalized_lane == "private":
        valid_private_commitments = await get_valid_private_commitments(
            subtensor,
            meta,
            blacklisted_hotkeys,
            element_id=element_id,
            out_first_commit_blocks=earliest_private_commit_blocks,
        )
        hk_to_uid = {
            hk: uid
            for hk, uid in hk_to_uid.items()
            if hk in valid_private_commitments and _has_challenge_axon(meta.axons[uid])
        }
    uid_to_hk = {u: hk for hk, u in hk_to_uid.items()}

    validator_indexes = await get_validator_indexes_from_chain(netuid)
    if not validator_indexes:
        logger.warning(
            "[winner] No central validator registry found on-chain for element_id=%s",
            element_id,
        )
        unavailable_recoveries: set[str] = set()
        if normalized_lane == "public":
            await _first_commit_block_by_miner(
                netuid,
                element_id=element_id,
                candidate_hotkeys=set(hk_to_uid),
                first_block=first_block,
                expired_recovery_hotkeys=unavailable_recoveries,
            )
        fallback_hk_to_uid = {
            hk: uid for hk, uid in hk_to_uid.items() if hk not in unavailable_recoveries
        }
        (
            winner_uid,
            scores_by_uid,
            winner_meta,
        ) = await get_local_fallback_winner_for_element(
            element_id=element_id,
            current_window_id=current_window_id,
            tail=tail,
            m_min=m_min,
            hk_to_uid=fallback_hk_to_uid,
            lane=lane,
            compliance_failure_tuples=compliance_failure_tuples,
        )
        return winner_uid, scores_by_uid, winner_meta, []

    sums_by_miner: dict[int, float] = {}
    cnt_by_miner: dict[int, int] = {}
    samples_by_miner: dict[int, list[tuple[int, float]]] = defaultdict(list)
    miner_meta_by_hk: dict[str, OpenSourceMinerMeta] = {}
    diagnostics = Counter()
    unknown_miner_hotkeys: set[str] = set()
    compliance_failed_hotkeys: set[str] = set()
    source_indexes: set[str] = set()
    max_observed_block: int | None = None
    commit_blocks_by_uid: dict[int, Counter[int]] = defaultdict(Counter)
    index_keys_by_url: dict[str, list[str]] = {}

    async for line in dataset_sv_multi(
        tail,
        validator_indexes,
        element_id=element_id,
        lane=lane,
        index_keys_out=index_keys_by_url,
    ):
        diagnostics["lines_total"] += 1
        src_index = str(line.get("_src_index") or "").strip()
        if src_index:
            source_indexes.add(src_index)
        try:
            payload = line.get("payload") or {}
            if payload.get("element_id") != element_id:
                diagnostics["skip_element_mismatch"] += 1
                continue
            payload_lane = str(payload.get("lane") or "public").strip() or "public"
            if lane and payload_lane != lane:
                diagnostics["skip_lane_mismatch"] += 1
                continue
            telemetry = payload.get("telemetry") or {}
            miner_info = telemetry.get("miner") or {}
            miner_hk = (miner_info.get("hotkey") or "").strip()
            if not miner_hk:
                diagnostics["skip_missing_miner_hotkey"] += 1
                continue
            commit_block = _extract_sample_commit_block(line)
            if is_compliance_tuple_failed(
                compliance_failure_tuples,
                hotkey=miner_hk,
                element_id=element_id,
                commit_block=commit_block,
            ):
                diagnostics["skip_compliance_failed_tuple"] += 1
                compliance_failed_hotkeys.add(miner_hk)
                continue
            if miner_hk not in hk_to_uid:
                diagnostics["skip_unknown_miner_hotkey"] += 1
                if len(unknown_miner_hotkeys) < 5:
                    unknown_miner_hotkeys.add(miner_hk)
                continue
            miner_uid, score = extract_miner_and_score(payload, hk_to_uid)
            if miner_uid is None or score is None:
                diagnostics["skip_extract_failed"] += 1
                continue
            miner_meta = extract_miner_meta(payload)
            if miner_meta:
                miner_meta_by_hk[miner_meta.hotkey] = miner_meta
            block_int = _extract_sample_block(line, payload, telemetry)
            if normalized_lane == "private" and (
                block_int is None
                or block_int < int(meta.block_at_registration[miner_uid])
            ):
                diagnostics["skip_before_registration"] += 1
                continue
        except Exception:
            diagnostics["skip_parse_error"] += 1
            continue
        diagnostics["accepted_lines"] += 1
        samples_by_miner[miner_uid].append((block_int or 0, float(score)))
        if commit_block is not None:
            commit_blocks_by_uid[miner_uid][int(commit_block)] += 1
        if block_int is not None and (
            max_observed_block is None or block_int > max_observed_block
        ):
            max_observed_block = block_int

    if compliance_failure_tuples or diagnostics["skip_compliance_failed_tuple"]:
        logger.info(
            "[winner:compliance] element_id=%s window_id=%s loaded_failing_tuples=%d "
            "skipped_samples=%d skipped_hotkeys=%d",
            element_id,
            current_window_id,
            len(compliance_failure_tuples or ()),
            diagnostics["skip_compliance_failed_tuple"],
            len(compliance_failed_hotkeys),
        )

    unavailable_recoveries: set[str] = set()
    first_commit_block_by_hk = {}
    if normalized_lane == "public":
        first_commit_block_by_hk = await _first_commit_block_by_miner(
            netuid,
            element_id=element_id,
            candidate_hotkeys={
                uid_to_hk[uid] for uid in samples_by_miner.keys() if uid in uid_to_hk
            },
            first_block=first_block,
            expired_recovery_hotkeys=unavailable_recoveries,
            index_keys_by_url=index_keys_by_url,
        )
    if unavailable_recoveries:
        excluded_uids = {
            hk_to_uid[hk] for hk in unavailable_recoveries if hk in hk_to_uid
        }
        for uid in excluded_uids:
            samples_by_miner.pop(uid, None)
            commit_blocks_by_uid.pop(uid, None)
        logger.info(
            "[winner] excluded %d unavailable public recoveries for element=%s",
            len(excluded_uids),
            element_id,
        )
    recent_commit_blocks = days_to_blocks(3) or 0
    initial_zero_filter_enabled = normalized_lane != "private"
    filtered_scores_by_uid, dropped_zero_scores_by_uid = (
        _apply_recent_commit_initial_zero_filter(
            samples_by_uid=samples_by_miner,
            uid_to_hk=uid_to_hk,
            first_commit_block_by_hk=first_commit_block_by_hk,
            max_block=max_observed_block,
            recent_commit_blocks=recent_commit_blocks,
            enabled=initial_zero_filter_enabled,
        )
    )

    dropped_total = 0
    for uid, scores in filtered_scores_by_uid.items():
        dropped = int(dropped_zero_scores_by_uid.get(uid, 0))
        dropped_total += dropped
        if not scores:
            continue
        sums_by_miner[uid] = sum(scores)
        cnt_by_miner[uid] = len(scores)
    if dropped_total > 0:
        logger.info(
            "[weights:warmup-filter] element_id=%s dropped_zero_scores=%d miners_affected=%d recent_window_blocks=%d max_observed_block=%s",
            element_id,
            dropped_total,
            sum(1 for v in dropped_zero_scores_by_uid.values() if int(v) > 0),
            recent_commit_blocks,
            max_observed_block,
        )
    elif not initial_zero_filter_enabled:
        logger.info(
            "[weights:warmup-filter] element_id=%s disabled for private lane",
            element_id,
        )

    if not cnt_by_miner:
        logger.warning(
            "[winner] No central validator data for element_id=%s window_id=%s -> fallback "
            "(lines=%d accepted=%d skip_unknown_hotkey=%d "
            "skip_missing_hotkey=%d skip_element=%d skip_extract=%d parse_errors=%d "
            "source_indexes=%d unknown_hotkeys=%s)",
            element_id,
            current_window_id,
            diagnostics["lines_total"],
            diagnostics["accepted_lines"],
            diagnostics["skip_unknown_miner_hotkey"],
            diagnostics["skip_missing_miner_hotkey"],
            diagnostics["skip_element_mismatch"],
            diagnostics["skip_extract_failed"],
            diagnostics["skip_parse_error"],
            len(source_indexes),
            ",".join(sorted(unknown_miner_hotkeys)) if unknown_miner_hotkeys else "-",
        )
        VALIDATOR_MINERS_CONSIDERED.set(0)
        return (
            fallback_uid,
            {fallback_uid: 0.0},
            build_winner_meta(fallback_uid, uid_to_hk, miner_meta_by_hk),
            [],
        )

    validator_uid = None
    if validator_hotkey_ss58:
        validator_uid = hk_to_uid.get(validator_hotkey_ss58)

    meta_coldkeys = getattr(meta, "coldkeys", None)
    sample_rows_all: list[dict[str, float | int | str]] = []
    for uid, n in cnt_by_miner.items():
        if uid not in sums_by_miner:
            continue
        if validator_uid is not None and uid == validator_uid:
            continue
        hk = uid_to_hk.get(uid)
        if not hk:
            continue
        row = {
            "hotkey": hk,
            "uid": int(uid),
            "avg_score": float(sums_by_miner[uid] / n),
            "n_challenges": int(n),
        }
        if meta_coldkeys is not None and 0 <= int(uid) < len(meta_coldkeys):
            coldkey = str(meta_coldkeys[int(uid)] or "").strip()
            if coldkey:
                row["coldkey"] = coldkey
        if normalized_lane == "private" and hk in valid_private_commitments:
            _cblk, cobj = valid_private_commitments[hk]
            digest = str(cobj.get("image_digest") or "").strip()
            if digest:
                row["image_digest"] = digest
        commit_block = _select_representative_commit_block(
            commit_blocks_by_uid.get(uid, Counter())
        )
        if commit_block is not None:
            row["commit_block"] = int(commit_block)
        sample_rows_all.append(row)

    elig = [
        uid for uid, n in cnt_by_miner.items() if n >= m_min and uid in sums_by_miner
    ]
    if not elig:
        logger.warning(
            "[winner] No miner reached %d samples for element_id=%s window_id=%s -> fallback",
            m_min,
            element_id,
            current_window_id,
        )
        VALIDATOR_MINERS_SKIPPED_TOTAL.labels(reason="insufficient_samples").inc()
        VALIDATOR_MINERS_CONSIDERED.set(0)
        return (
            fallback_uid,
            {fallback_uid: 0.0},
            build_winner_meta(fallback_uid, uid_to_hk, miner_meta_by_hk),
            sample_rows_all,
        )

    scores_by_miner: dict[int, float] = {
        uid: (sums_by_miner[uid] / cnt_by_miner[uid]) for uid in elig
    }

    if validator_uid is not None and validator_uid in scores_by_miner:
        logger.info(
            "Excluding validator uid=%d from weight candidates for element_id=%s.",
            validator_uid,
            element_id,
        )
        scores_by_miner.pop(validator_uid, None)

    if not scores_by_miner:
        logger.warning(
            "[winner] No miners eligible for element_id=%s window_id=%s.",
            element_id,
            current_window_id,
        )
        VALIDATOR_MINERS_CONSIDERED.set(0)
        return (
            fallback_uid,
            {fallback_uid: 0.0},
            build_winner_meta(fallback_uid, uid_to_hk, miner_meta_by_hk),
            sample_rows_all,
        )

    VALIDATOR_MINERS_CONSIDERED.set(len(scores_by_miner))

    logger.info(
        "Element=%s Window=%s | Final miner means: %s",
        element_id,
        current_window_id,
        ", ".join(f"uid={m}: {s:.4f}" for m, s in sorted(scores_by_miner.items())),
    )

    winner_uid = max(scores_by_miner, key=scores_by_miner.get)
    logger.info(
        "Element=%s Window=%s | Provisional winner uid=%d S=%.4f over last %d blocks",
        element_id,
        current_window_id,
        winner_uid,
        scores_by_miner[winner_uid],
        tail,
    )

    winner_from_tiebreak_only_pool = False
    tiebreak_similar_uids: set[int] = set()
    tiebreak_podium_uids: list[int] = []
    tiebreak_clone_uids: set[int] = set()
    tiebreak_enabled_for_lane = bool(settings.SCOREVISION_WINDOW_TIEBREAK_ENABLE)
    if tiebreak_enabled_for_lane:
        try:
            similarity_threshold = tiebreak_threshold_for_profile(tiebreak_profile)
            logger.info(
                "[window-tiebreak] Element=%s | profile=%d -> threshold=%.3f",
                element_id,
                tiebreak_profile,
                similarity_threshold,
            )
            zero_score_eps = 1e-12
            eligible_non_zero_uids = {
                uid
                for uid, score in scores_by_miner.items()
                if abs(float(score or 0.0)) > zero_score_eps
            }
            excluded_zero_uids = [
                uid
                for uid, score in scores_by_miner.items()
                if uid != winner_uid and abs(float(score or 0.0)) <= zero_score_eps
            ]
            candidate_uids = set(eligible_non_zero_uids)
            candidate_uids.add(winner_uid)
            if excluded_zero_uids:
                logger.info(
                    "[window-tiebreak] Element=%s | Excluding %d zero-score miners from candidate set",
                    element_id,
                    len(excluded_zero_uids),
                )

            excluded_uids_for_tiebreak: set[int] = set()
            if validator_uid is not None:
                excluded_uids_for_tiebreak.add(validator_uid)
            excluded_uids_for_tiebreak.update(
                hk_to_uid[hk] for hk in unavailable_recoveries if hk in hk_to_uid
            )

            challenge_batch_size = settings.SCOREVISION_WINDOW_K_PER_VALIDATOR
            reg_blocks_by_uid: dict[int, int] | None = None
            if normalized_lane == "private" and hasattr(meta, "block_at_registration"):
                reg_blocks_by_uid = {
                    uid: int(meta.block_at_registration[uid])
                    for uid in uid_to_hk
                    if 0 <= uid < len(meta.block_at_registration)
                }
            challenge_scores_by_validator_miner = (
                await collect_recent_challenge_scores_by_validator_miner(
                    tail=tail,
                    validator_indexes=validator_indexes,
                    hk_to_uid=hk_to_uid,
                    element_id=element_id,
                    current_window_id=current_window_id,
                    lane=lane,
                    K=None,
                    eligible_uids=None,
                    excluded_uids=excluded_uids_for_tiebreak,
                    compliance_failure_tuples=compliance_failure_tuples,
                    block_at_registration_by_uid=reg_blocks_by_uid,
                    enforce_lane=(normalized_lane == "private"),
                )
            )
            if normalized_lane != "private":
                (
                    challenge_scores_by_validator_miner,
                    tiebreak_warmup_zeros_dropped,
                ) = _apply_recent_commit_initial_zero_challenge_filter(
                    challenge_scores_by_validator_miner=challenge_scores_by_validator_miner,
                    uid_to_hk=uid_to_hk,
                    first_commit_block_by_hk=first_commit_block_by_hk,
                    max_block=max_observed_block,
                    recent_commit_blocks=recent_commit_blocks,
                )
            else:
                tiebreak_warmup_zeros_dropped = 0
            if tiebreak_warmup_zeros_dropped:
                logger.info(
                    "[window-tiebreak] Element=%s | Dropped %d initial zero-score challenge rows",
                    element_id,
                    tiebreak_warmup_zeros_dropped,
                )
            (
                recent_challenge_scores_by_miner,
                historical_challenge_scores_by_miner,
                challenge_blocks_by_miner,
            ) = aggregate_challenge_score_batches_by_miner(
                challenge_scores_by_validator_miner,
                batch_size=challenge_batch_size,
            )

            additional_tiebreak_uids = {
                uid
                for uid in (
                    recent_challenge_scores_by_miner.keys()
                    | historical_challenge_scores_by_miner.keys()
                )
                if uid not in excluded_uids_for_tiebreak
            }
            if additional_tiebreak_uids:
                candidate_uids.update(additional_tiebreak_uids)

            tiebreak_only_uids = candidate_uids.difference(set(scores_by_miner.keys()))
            if tiebreak_only_uids:
                logger.info(
                    "[window-tiebreak] Element=%s | Added %d non-eligible miners to tiebreak pool",
                    element_id,
                    len(tiebreak_only_uids),
                )

            if normalized_lane == "private":
                first_commit_block_by_hk_tiebreak = {
                    hk: int(earliest_private_commit_blocks.get(hk, block))
                    for hk, (block, _obj) in valid_private_commitments.items()
                }
            else:
                first_commit_block_by_hk_tiebreak = await _first_commit_block_by_miner(
                    netuid,
                    element_id=element_id,
                    candidate_hotkeys={
                        uid_to_hk[uid] for uid in candidate_uids if uid in uid_to_hk
                    },
                    backfill_allowed_hotkeys={
                        uid_to_hk[uid]
                        for uid in recent_challenge_scores_by_miner.keys()
                        if uid in uid_to_hk
                    },
                    first_block=first_block,
                    expired_recovery_hotkeys=(
                        unavailable_recoveries if normalized_lane == "public" else None
                    ),
                    index_keys_by_url=index_keys_by_url,
                )
            candidate_uids.difference_update(
                hk_to_uid[hk] for hk in unavailable_recoveries if hk in hk_to_uid
            )
            final_uid = pick_winner_with_tiebreak(
                winner_uid,
                uid_to_hk=uid_to_hk,
                recent_challenge_scores_by_miner=recent_challenge_scores_by_miner,
                historical_challenge_scores_by_miner=historical_challenge_scores_by_miner,
                challenge_blocks_by_miner=challenge_blocks_by_miner,
                current_window_id=current_window_id,
                historical_sample_size=challenge_batch_size,
                candidate_uids=candidate_uids,
                delta_abs=settings.SCOREVISION_WINDOW_DELTA_ABS,
                delta_rel=settings.SCOREVISION_WINDOW_DELTA_REL,
                first_commit_block_by_hk=first_commit_block_by_hk_tiebreak,
                min_common_challenges=8,
                similarity_threshold=similarity_threshold,
                out_similar_uids=tiebreak_similar_uids,
            )
            if final_uid != winner_uid:
                logger.info(
                    "[window-tiebreak] Element=%s | Provisional=%d -> Final=%d",
                    element_id,
                    winner_uid,
                    final_uid,
                )
                winner_uid = final_uid
            winner_from_tiebreak_only_pool = winner_uid in tiebreak_only_uids
            tiebreak_clone_uids.update(tiebreak_similar_uids - {winner_uid})

            if normalized_lane == "private" and not winner_from_tiebreak_only_pool:
                row_by_uid = {int(r["uid"]): r for r in sample_rows_all}
                tiebreak_podium_uids.append(winner_uid)
                excluded_podium = set(tiebreak_similar_uids) | {winner_uid}
                used_cks: set[str] = set()
                used_digests: set[str] = set()
                r1 = row_by_uid.get(winner_uid)
                if r1:
                    if r1.get("coldkey"):
                        used_cks.add(str(r1["coldkey"]))
                    if r1.get("image_digest"):
                        used_digests.add(str(r1["image_digest"]))

                while len(tiebreak_podium_uids) < 3:
                    rem_elig = [
                        u
                        for u in elig
                        if u not in excluded_podium
                        and abs(float(scores_by_miner.get(u, 0.0) or 0.0)) > zero_score_eps
                        and (not row_by_uid.get(u, {}).get("coldkey") or str(row_by_uid[u]["coldkey"]) not in used_cks)
                        and (not row_by_uid.get(u, {}).get("image_digest") or str(row_by_uid[u]["image_digest"]) not in used_digests)
                    ]
                    if not rem_elig:
                        break
                    prov_slot_uid = max(
                        rem_elig,
                        key=lambda u: (
                            float(scores_by_miner[u]),
                            int(cnt_by_miner.get(u, 0)),
                            -int(u),
                        ),
                    )
                    slot_candidates = (candidate_uids - excluded_podium) | {prov_slot_uid}
                    slot_similar: set[int] = set()
                    slot_winner = pick_winner_with_tiebreak(
                        prov_slot_uid,
                        uid_to_hk=uid_to_hk,
                        recent_challenge_scores_by_miner=recent_challenge_scores_by_miner,
                        historical_challenge_scores_by_miner=historical_challenge_scores_by_miner,
                        challenge_blocks_by_miner=challenge_blocks_by_miner,
                        current_window_id=current_window_id,
                        historical_sample_size=challenge_batch_size,
                        candidate_uids=slot_candidates,
                        delta_abs=settings.SCOREVISION_WINDOW_DELTA_ABS,
                        delta_rel=settings.SCOREVISION_WINDOW_DELTA_REL,
                        first_commit_block_by_hk=first_commit_block_by_hk_tiebreak,
                        min_common_challenges=8,
                        similarity_threshold=similarity_threshold,
                        out_similar_uids=slot_similar,
                    )
                    excluded_podium.update(slot_similar | {slot_winner, prov_slot_uid})
                    tiebreak_clone_uids.update(slot_similar - {slot_winner})
                    sr = row_by_uid.get(slot_winner)
                    sr_ck = str(sr.get("coldkey") or "") if sr else ""
                    sr_dg = str(sr.get("image_digest") or "") if sr else ""
                    if (
                        slot_winner in scores_by_miner
                        and slot_winner not in tiebreak_only_uids
                        and (not sr_ck or sr_ck not in used_cks)
                        and (not sr_dg or sr_dg not in used_digests)
                    ):
                        tiebreak_podium_uids.append(slot_winner)
                        if sr_ck:
                            used_cks.add(sr_ck)
                        if sr_dg:
                            used_digests.add(sr_dg)
        except Exception as e:
            logger.warning(
                "[window-tiebreak] Element=%s disabled due to error: %s", element_id, e
            )

    logger.info(
        "Element=%s Window=%s | Winner uid=%d (after tiebreak) over last %d blocks",
        element_id,
        current_window_id,
        winner_uid,
        tail,
    )

    TARGET_UID = 6
    winner_has_eligible_score = winner_uid in scores_by_miner
    final_score = float(scores_by_miner.get(winner_uid, 0.0) or 0.0)

    if winner_from_tiebreak_only_pool or not winner_has_eligible_score:
        logger.info(
            "[window-tiebreak] Element=%s | Winner uid=%d came from non-eligible pool -> routing to TARGET_UID=%d",
            element_id,
            winner_uid,
            TARGET_UID,
        )
        winner_uid = TARGET_UID
        final_score = float(scores_by_miner.get(TARGET_UID, 0.0) or 0.0)

    if abs(final_score) <= 1e-12:
        logger.info(
            "Final winner uid=%d has score=%.6f -> forcing to TARGET_UID=%d",
            winner_uid,
            final_score,
            TARGET_UID,
        )
        winner_uid = TARGET_UID
        final_score = float(scores_by_miner.get(TARGET_UID, 0.0) or 0.0)

    if tiebreak_clone_uids or tiebreak_podium_uids:
        rank_by_uid = {uid: idx + 1 for idx, uid in enumerate(tiebreak_podium_uids)}
        for row in sample_rows_all:
            ruid = int(row.get("uid", -1))
            if ruid in tiebreak_clone_uids and ruid not in rank_by_uid:
                row["tiebreak_clone"] = True
            if ruid in rank_by_uid:
                row["tiebreak_rank"] = rank_by_uid[ruid]

    CURRENT_WINNER.set(winner_uid)
    VALIDATOR_WINNER_SCORE.set(final_score)

    return (
        winner_uid,
        scores_by_miner,
        build_winner_meta(winner_uid, uid_to_hk, miner_meta_by_hk),
        sample_rows_all,
    )
