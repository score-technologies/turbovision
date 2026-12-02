import json
import os
from dataclasses import dataclass
from typing import Any

from scorevision.utils.schemas import (
    CricketDeliveryPrediction,
    FramePrediction,
    TCGGradingPrediction,
)

GroundTruthPayload = list[FramePrediction] | CricketDeliveryPrediction | TCGGradingPrediction


def _infer_groundtruth_type(raw_gt: Any, explicit_type: str = "") -> str:
    normalized = (explicit_type or "").strip().lower()
    if normalized in ("soccer_action", "cricket_delivery", "tcg_grading"):
        return normalized
    if isinstance(raw_gt, dict):
        if "Header" in raw_gt and "Grading_Features" in raw_gt:
            return "tcg_grading"
        return "cricket_delivery"
    return "soccer_action"


def _parse_ground_truth(raw_gt: Any, gt_type: str) -> GroundTruthPayload:
    if gt_type == "cricket_delivery":
        payload = raw_gt[0] if isinstance(raw_gt, list) and raw_gt else raw_gt
        return CricketDeliveryPrediction(**payload)
    if gt_type == "tcg_grading":
        payload = raw_gt[0] if isinstance(raw_gt, list) and raw_gt else raw_gt
        return TCGGradingPrediction(**payload)
    return [FramePrediction(**gt) for gt in raw_gt]


def _load_signing_keypair() -> Any:
    seed = os.environ.get("SPOTCHECK_SIGNING_SEED", "").strip()
    if seed:
        from bittensor_wallet import Keypair

        return Keypair.create_from_seed(seed)
    cold = os.environ.get("BITTENSOR_WALLET_COLD", "").strip()
    hot = os.environ.get("BITTENSOR_WALLET_HOT", "").strip()
    if cold and hot:
        from scorevision.utils.bittensor_helpers import load_hotkey_keypair

        return load_hotkey_keypair(cold, hot)
    return None


@dataclass(frozen=True)
class RunnerConfig:
    challenge_id: str
    video_url: str
    ground_truth: GroundTruthPayload
    original_score: float
    miner_hotkey: str
    match_threshold: float
    miner_timeout_s: float
    allowed_video_domains: frozenset[str]
    miner_url: str
    groundtruth_type: str = "soccer_action"
    pillar_weights: dict[str, float] | None = None
    original_predictions: GroundTruthPayload | None = None
    keypair: Any = None


def load_config() -> RunnerConfig:
    raw_domains = os.environ.get("ALLOWED_VIDEO_DOMAINS", "scoredata.me")
    allowed = frozenset(d.strip().lower() for d in raw_domains.split(",") if d.strip())

    raw_gt = json.loads(os.environ["GROUND_TRUTH_JSON"])
    gt_type = _infer_groundtruth_type(raw_gt, os.environ.get("GROUNDTRUTH_TYPE", ""))
    parsed_gt = _parse_ground_truth(raw_gt, gt_type)

    raw_weights = os.environ.get("PILLAR_WEIGHTS_JSON", "").strip()
    pillar_weights = json.loads(raw_weights) if raw_weights else None

    raw_orig_preds = os.environ.get("ORIGINAL_PREDICTIONS_JSON", "").strip()
    original_predictions = (
        _parse_ground_truth(json.loads(raw_orig_preds), gt_type) if raw_orig_preds else None
    )

    return RunnerConfig(
        challenge_id=os.environ["CHALLENGE_ID"],
        video_url=os.environ["VIDEO_URL"],
        ground_truth=parsed_gt,
        original_score=float(os.environ["ORIGINAL_SCORE"]),
        miner_hotkey=os.environ["MINER_HOTKEY"],
        match_threshold=float(os.environ.get("MATCH_THRESHOLD", "0.98")),
        miner_timeout_s=float(os.environ.get("MINER_TIMEOUT_S", "30")),
        allowed_video_domains=allowed,
        miner_url=os.environ.get("MINER_URL", "http://localhost:8000"),
        groundtruth_type=gt_type,
        pillar_weights=pillar_weights,
        original_predictions=original_predictions,
        keypair=_load_signing_keypair(),
    )
