import asyncio
import json
import sys

from scorevision.spotcheck.runner.config import (
    GroundTruthPayload,
    RunnerConfig,
    load_config,
)
from scorevision.spotcheck.runner.miner_client import send_challenge, wait_for_ready
from scorevision.spotcheck.runner.url_validator import is_video_url_allowed
from scorevision.utils.schemas import (
    ChallengeResponse,
    CricketDeliveryPrediction,
    PredictionPayload,
    TCGGradingPrediction,
)
from scorevision.validator.central.private_track.scoring import (
    _CRICKET_FIELD_TOLERANCES,
    _CRICKET_FIELD_WEIGHTS,
    _EXACT_MATCH_FIELDS,
    _score_exact_match,
    _score_numeric_match,
    score_cricket_prediction_with_breakdown,
    score_predictions,
    score_tcg_grading_with_breakdown,
)


def emit(result: dict) -> None:
    print(json.dumps(result), flush=True)


def scores_match(original: float, spotcheck: float, threshold: float) -> bool:
    tolerance = 1.0 - threshold
    return abs(original - spotcheck) <= tolerance


def _extract_cricket_prediction(
    response: ChallengeResponse,
) -> CricketDeliveryPrediction | None:
    if (
        isinstance(response.prediction, PredictionPayload)
        and response.prediction.type == "cricket_delivery"
    ):
        return response.prediction.item
    if isinstance(response.prediction, CricketDeliveryPrediction):
        return response.prediction
    return None


def _score_response(response: ChallengeResponse, cfg: RunnerConfig) -> float:
    if cfg.groundtruth_type == "cricket_delivery" and isinstance(
        cfg.ground_truth, CricketDeliveryPrediction
    ):
        score, _ = score_cricket_prediction_with_breakdown(
            _extract_cricket_prediction(response),
            cfg.ground_truth,
        )
        return score

    if cfg.groundtruth_type == "tcg_grading" and isinstance(cfg.ground_truth, TCGGradingPrediction):
        pred_tcg = (
            response.prediction if isinstance(response.prediction, TCGGradingPrediction) else None
        )
        score, _ = score_tcg_grading_with_breakdown(pred_tcg, cfg.ground_truth)
        return score

    return score_predictions(
        response.predictions or [],
        cfg.ground_truth if isinstance(cfg.ground_truth, list) else [],
        pillar_weights=cfg.pillar_weights,
    )


def _cricket_predictions_agreement(
    spot_pred: CricketDeliveryPrediction,
    orig_pred: CricketDeliveryPrediction,
) -> float:
    """Symmetric None-safe similarity across weighted cricket fields."""
    total_weight = 0.0
    weighted_sum = 0.0
    for field_name, weight in _CRICKET_FIELD_WEIGHTS.items():
        if weight <= 0.0:
            continue
        total_weight += weight
        spot_val = getattr(spot_pred, field_name)
        orig_val = getattr(orig_pred, field_name)
        if spot_val is None and orig_val is None:
            field_score = 1.0
        elif spot_val is None or orig_val is None:
            field_score = 0.0
        elif field_name in _EXACT_MATCH_FIELDS:
            field_score = _score_exact_match(spot_val, orig_val)
        else:
            field_score = _score_numeric_match(
                spot_val,
                orig_val,
                _CRICKET_FIELD_TOLERANCES[field_name],
            )
        weighted_sum += weight * field_score
    return (weighted_sum / total_weight) if total_weight > 0.0 else 1.0


def predictions_match(
    original: GroundTruthPayload | None,
    response: ChallengeResponse,
    cfg: RunnerConfig,
) -> bool:
    if original is None:
        return not cfg.require_original_predictions

    threshold = cfg.prediction_match_threshold

    if cfg.groundtruth_type == "cricket_delivery" and isinstance(
        original, CricketDeliveryPrediction
    ):
        pred_item = _extract_cricket_prediction(response)
        if pred_item is None:
            return False
        return _cricket_predictions_agreement(pred_item, original) >= threshold

    if cfg.groundtruth_type == "tcg_grading" and isinstance(original, TCGGradingPrediction):
        pred_tcg = (
            response.prediction if isinstance(response.prediction, TCGGradingPrediction) else None
        )
        if pred_tcg is None:
            return False
        score, _ = score_tcg_grading_with_breakdown(pred_tcg, original)
        return score >= threshold

    orig_list = original if isinstance(original, list) else []
    spot_list = response.predictions or []
    if not orig_list and not spot_list:
        return True
    if not orig_list or not spot_list:
        return False

    # Exact order-independent maximum-cardinality matching within ±2 frames
    # per action class (two-pointer scan on sorted frame indices is optimal
    # for convex unit-interval bipartite graphs).
    orig_by_action: dict[object, list[int]] = {}
    for op in orig_list:
        orig_by_action.setdefault(op.action, []).append(op.frame)
    spot_by_action: dict[object, list[int]] = {}
    for sp in spot_list:
        spot_by_action.setdefault(sp.action, []).append(sp.frame)

    matched = 0
    for action, orig_frames in orig_by_action.items():
        spot_frames = spot_by_action.get(action)
        if not spot_frames:
            continue
        sorted_orig = sorted(orig_frames)
        sorted_spot = sorted(spot_frames)
        o_idx = 0
        s_idx = 0
        while o_idx < len(sorted_orig) and s_idx < len(sorted_spot):
            diff = sorted_orig[o_idx] - sorted_spot[s_idx]
            if abs(diff) <= 2:
                matched += 1
                o_idx += 1
                s_idx += 1
            elif diff < -2:
                o_idx += 1
            else:
                s_idx += 1

    union = len(orig_list) + len(spot_list) - matched
    jaccard = matched / union if union else 1.0
    return jaccard >= threshold


async def run(cfg: RunnerConfig) -> None:
    print(
        f"Spotcheck: challenge={cfg.challenge_id} "
        f"miner={cfg.miner_hotkey} original_score={cfg.original_score:.4f}",
        flush=True,
    )

    base = {
        "miner_hotkey": cfg.miner_hotkey,
        "challenge_id": cfg.challenge_id,
        "original_score": cfg.original_score,
    }

    media_url = (
        (cfg.image_url or cfg.video_url) if cfg.groundtruth_type == "tcg_grading" else cfg.video_url
    )
    if not media_url or not is_video_url_allowed(media_url, cfg.allowed_video_domains):
        print(f"Rejected media URL (domain not allowed): {media_url}", flush=True)
        emit({**base, "status": "FAIL", "reason": "video_url_rejected"})
        sys.exit(1)

    print(f"Waiting for miner at {cfg.miner_url}...", flush=True)
    if not await wait_for_ready(cfg.miner_url):
        emit({**base, "status": "FAIL", "reason": "miner_not_ready"})
        sys.exit(1)

    print("Miner ready. Sending challenge...", flush=True)
    req_video_url = None if cfg.groundtruth_type == "tcg_grading" else media_url
    req_image_url = media_url if cfg.groundtruth_type == "tcg_grading" else None

    response, elapsed, timed_out = await send_challenge(
        challenge_id=cfg.challenge_id,
        video_url=req_video_url,
        image_url=req_image_url,
        timeout_s=cfg.miner_timeout_s,
        miner_url=cfg.miner_url,
        miner_hotkey=cfg.miner_hotkey,
        keypair=cfg.keypair,
    )

    if timed_out:
        emit(
            {
                **base,
                "status": "FAIL",
                "reason": "timeout",
                "elapsed_s": round(elapsed, 3),
            }
        )
        sys.exit(1)

    if response is None:
        emit({**base, "status": "FAIL", "reason": "no_response"})
        sys.exit(1)

    if response.challenge_id != cfg.challenge_id:
        emit(
            {
                **base,
                "status": "FAIL",
                "reason": "challenge_id_mismatch",
                "received_challenge_id": response.challenge_id,
            }
        )
        sys.exit(1)

    spotcheck_score = _score_response(response, cfg)
    score_ok = scores_match(cfg.original_score, spotcheck_score, cfg.match_threshold)
    payload_ok = predictions_match(cfg.original_predictions, response, cfg)
    passed = score_ok and payload_ok

    if passed:
        reason = "score_match"
    elif not payload_ok:
        reason = "prediction_mismatch"
    else:
        reason = "score_mismatch"

    emit(
        {
            **base,
            "status": "PASS" if passed else "FAIL",
            "reason": reason,
            "spotcheck_score": round(spotcheck_score, 6),
            "score_diff": round(abs(cfg.original_score - spotcheck_score), 6),
            "payload_match": payload_ok,
            "elapsed_s": round(elapsed, 3),
            "prediction_count": response.prediction_count,
            "processing_time": round(response.processing_time, 3),
        }
    )

    sys.exit(0 if passed else 1)


def main() -> None:
    import os

    try:
        cfg = load_config()
    except Exception as exc:
        print(
            f"Checker configuration error ({type(exc).__name__}); reporting infrastructure_failure",
            flush=True,
        )
        emit(
            {
                "miner_hotkey": os.environ.get("MINER_HOTKEY", ""),
                "challenge_id": os.environ.get("CHALLENGE_ID", ""),
                "status": "FAIL",
                "reason": "infrastructure_failure",
            }
        )
        sys.exit(1)
    asyncio.run(run(cfg))


if __name__ == "__main__":
    main()
