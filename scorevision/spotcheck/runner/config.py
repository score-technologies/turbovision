import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scorevision.utils.schemas import (
    CricketDeliveryPrediction,
    FramePrediction,
    TCGGradingPrediction,
)

GroundTruthPayload = list[FramePrediction] | CricketDeliveryPrediction | TCGGradingPrediction


def _unwrap_object_payload(raw_gt: Any) -> dict[str, Any] | None:
    payload = raw_gt
    if isinstance(payload, list):
        if not payload:
            return None
        payload = payload[0]
    if isinstance(payload, dict) and isinstance(payload.get("meta"), dict):
        payload = payload["meta"]
    if isinstance(payload, dict) and isinstance(payload.get("item"), dict):
        payload = payload["item"]
    return payload if isinstance(payload, dict) else None


def _infer_groundtruth_type(raw_gt: Any, explicit_type: str = "") -> str:
    normalized = (explicit_type or "").strip().lower()
    if normalized in ("soccer_action", "cricket_delivery", "tcg_grading"):
        return normalized

    candidate = _unwrap_object_payload(raw_gt)
    if candidate is not None:
        if "Header" in candidate and "Grading_Features" in candidate:
            return "tcg_grading"
        if "frame" in candidate and ("action" in candidate or "type" in candidate):
            return "soccer_action"
        return "cricket_delivery"
    return "soccer_action"


def _parse_ground_truth(raw_gt: Any, gt_type: str) -> GroundTruthPayload:
    if gt_type == "cricket_delivery":
        payload = _unwrap_object_payload(raw_gt)
        if payload is None:
            raise ValueError("Empty or invalid cricket_delivery ground truth payload")
        return CricketDeliveryPrediction(**payload)

    if gt_type == "tcg_grading":
        payload = _unwrap_object_payload(raw_gt)
        if payload is None:
            raise ValueError("Empty or invalid tcg_grading ground truth payload")
        return TCGGradingPrediction(**payload)

    if not isinstance(raw_gt, list):
        raise ValueError("soccer_action ground truth must be a list")

    frames: list[FramePrediction] = []
    for gt in raw_gt:
        if not isinstance(gt, dict):
            continue
        action = gt.get("action") or gt.get("type")
        if "frame" not in gt or action is None:
            continue
        frames.append(
            FramePrediction(
                frame=gt["frame"],
                action=action,
                confidence=gt.get("confidence", 1.0),
            )
        )
    return frames


def _read_json_env_or_file(
    *,
    file_env: str,
    json_env: str,
    required: bool,
) -> Any:
    file_path = os.environ.get(file_env, "").strip()
    if file_path:
        return json.loads(Path(file_path).read_text(encoding="utf-8"))
    raw = os.environ.get(json_env, "").strip()
    if raw:
        return json.loads(raw)
    if required:
        raise KeyError(f"Either {file_env} or {json_env} must be set")
    return None


def _parse_original_predictions(raw_preds: Any, gt_type: str) -> GroundTruthPayload | None:
    if raw_preds is None:
        return None
    if gt_type in ("cricket_delivery", "tcg_grading") and raw_preds == []:
        return None
    return _parse_ground_truth(raw_preds, gt_type)


def _load_signing_keypair() -> Any:
    seed = os.environ.get("SPOTCHECK_SIGNING_SEED", "").strip()
    require_signing = os.environ.get("REQUIRE_SIGNING_KEYPAIR", "").lower() in (
        "1",
        "true",
        "yes",
    )
    if not seed:
        if require_signing:
            raise ValueError("SPOTCHECK_SIGNING_SEED is required and cannot be empty")
        return None

    from bittensor_wallet import Keypair

    return Keypair.create_from_seed(seed)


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
    image_url: str = ""
    prediction_match_threshold: float = 0.85
    require_original_predictions: bool = False


def load_config() -> RunnerConfig:
    raw_domains = os.environ.get("ALLOWED_VIDEO_DOMAINS", "scoredata.me")
    allowed = frozenset(d.strip().lower() for d in raw_domains.split(",") if d.strip())

    raw_gt = _read_json_env_or_file(
        file_env="GROUND_TRUTH_FILE",
        json_env="GROUND_TRUTH_JSON",
        required=True,
    )
    gt_type = _infer_groundtruth_type(raw_gt, os.environ.get("GROUNDTRUTH_TYPE", ""))
    parsed_gt = _parse_ground_truth(raw_gt, gt_type)

    raw_weights = os.environ.get("PILLAR_WEIGHTS_JSON", "").strip()
    pillar_weights = json.loads(raw_weights) if raw_weights else None

    raw_orig_preds = _read_json_env_or_file(
        file_env="ORIGINAL_PREDICTIONS_FILE",
        json_env="ORIGINAL_PREDICTIONS_JSON",
        required=False,
    )
    original_predictions = _parse_original_predictions(raw_orig_preds, gt_type)

    return RunnerConfig(
        challenge_id=os.environ["CHALLENGE_ID"],
        video_url=os.environ.get("VIDEO_URL", ""),
        image_url=os.environ.get("IMAGE_URL", ""),
        ground_truth=parsed_gt,
        original_score=float(os.environ["ORIGINAL_SCORE"]),
        miner_hotkey=os.environ["MINER_HOTKEY"],
        match_threshold=float(os.environ.get("MATCH_THRESHOLD", "0.98")),
        prediction_match_threshold=float(os.environ.get("PREDICTION_MATCH_THRESHOLD", "0.85")),
        require_original_predictions=os.environ.get("REQUIRE_ORIGINAL_PREDICTIONS", "false").lower()
        in ("1", "true", "yes"),
        miner_timeout_s=float(os.environ.get("MINER_TIMEOUT_S", "30")),
        allowed_video_domains=allowed,
        miner_url=os.environ.get("MINER_URL", "http://localhost:8000"),
        groundtruth_type=gt_type,
        pillar_weights=pillar_weights,
        original_predictions=original_predictions,
        keypair=_load_signing_keypair(),
    )
