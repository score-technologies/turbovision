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


def predictions_match(
    original: GroundTruthPayload | None,
    response: ChallengeResponse,
    cfg: RunnerConfig,
) -> bool:
    if original is None:
        return True

    if cfg.groundtruth_type == "cricket_delivery" and isinstance(
        original, CricketDeliveryPrediction
    ):
        pred_item = _extract_cricket_prediction(response)
        if pred_item is None:
            return False
        score, _ = score_cricket_prediction_with_breakdown(pred_item, original)
        return score >= cfg.match_threshold

    if cfg.groundtruth_type == "tcg_grading" and isinstance(original, TCGGradingPrediction):
        pred_tcg = (
            response.prediction if isinstance(response.prediction, TCGGradingPrediction) else None
        )
        if pred_tcg is None:
            return False
        score, _ = score_tcg_grading_with_breakdown(pred_tcg, original)
        return score >= cfg.match_threshold

    orig_list = original if isinstance(original, list) else []
    spot_list = response.predictions or []
    if not orig_list and not spot_list:
        return True
    if not orig_list or not spot_list:
        return False

    used_spot: set[int] = set()
    matched = 0
    for op in orig_list:
        for idx, sp in enumerate(spot_list):
            if idx in used_spot:
                continue
            if sp.action == op.action and abs(sp.frame - op.frame) <= 2:
                used_spot.add(idx)
                matched += 1
                break
    union = len(orig_list) + len(spot_list) - matched
    jaccard = matched / union if union else 1.0
    return jaccard >= cfg.match_threshold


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

    if not is_video_url_allowed(cfg.video_url, cfg.allowed_video_domains):
        print(f"Rejected video URL (domain not allowed): {cfg.video_url}", flush=True)
        emit({**base, "status": "FAIL", "reason": "video_url_rejected"})
        sys.exit(1)

    print(f"Waiting for miner at {cfg.miner_url}...", flush=True)
    if not await wait_for_ready(cfg.miner_url):
        emit({**base, "status": "FAIL", "reason": "miner_not_ready"})
        sys.exit(1)

    print("Miner ready. Sending challenge...", flush=True)
    response, elapsed, timed_out = await send_challenge(
        challenge_id=cfg.challenge_id,
        video_url=cfg.video_url,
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


if __name__ == "__main__":
    asyncio.run(run(load_config()))
