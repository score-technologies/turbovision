import hashlib
import json
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from bittensor_wallet import Keypair
from scorevision.spotcheck.orchestrator import job_factory
from scorevision.spotcheck.orchestrator import main as orchestrator
from scorevision.spotcheck.orchestrator.config import SpotcheckConfig
from scorevision.spotcheck.runner import config as runner_config
from scorevision.spotcheck.runner import main as runner
from scorevision.spotcheck.runner import miner_client
from scorevision.utils.schemas import (
    ChallengeResponse,
    CricketDeliveryPrediction,
    FramePrediction,
    PredictionPayload,
    TCGGradingFeatures,
    TCGGradingHeader,
    TCGGradingPrediction,
)
from scorevision.utils.settings import get_settings
from scorevision.validator import winner as winner_mod
from scorevision.validator.central.private_track import registry as private_registry_mod
from scorevision.validator.central.private_track.scoring import score_predictions
from scorevision.validator.core.weights import (
    _private_ranked_weight_allocations,
    _ranked_private_rows,
)

VALID_DIGEST = "sha256:" + "a" * 64


def _spotcheck_config(**overrides) -> SpotcheckConfig:
    values = {
        "namespace": "spotcheck",
        "runner_image": "runner:latest",
        "ghcr_secret": "ghcr",
        "ghcr_token": "token",
        "runner_image_secret": "runner-secret",
        "match_threshold": "0.98",
        "miner_timeout_s": "30",
        "job_active_deadline_s": 600,
        "job_ttl_after_finished_s": 300,
        "spotcheck_api_url": "https://spotcheck.example",
        "gt_api_url": "https://ground-truth.example",
        "blacklist_api_url": "https://blacklist.example",
        "netuid": 44,
        "subtensor_network": "finney",
        "allowed_video_domains": "scoredata.me",
        "max_image_size_gb": 30.0,
        "miner_ready_timeout_s": 720,
        "max_spotcheck_retries": 1,
        "max_spotchecks_per_run": 20,
        "auth_token": "auth",
        "test_mode": False,
    }
    values.update(overrides)
    return SpotcheckConfig(**values)


@pytest.mark.asyncio
async def test_private_lane_runs_tiebreak_with_private_commit_blocks(monkeypatch):
    tiebreak_kwargs_seen = []

    settings = SimpleNamespace(
        SCOREVISION_NETUID=44,
        SCOREVISION_MECHID=1,
        VALIDATOR_FALLBACK_UID=6,
        SCOREVISION_WINDOW_TIEBREAK_ENABLE=True,
        SCOREVISION_WINDOW_K_PER_VALIDATOR=10,
        SCOREVISION_WINDOW_DELTA_ABS=0.003,
        SCOREVISION_WINDOW_DELTA_REL=0.03,
    )
    metagraph = SimpleNamespace(
        hotkeys=["hk-original", "hk-clone"],
        coldkeys=["ck-a", "ck-b"],
        axons=[
            SimpleNamespace(ip="93.184.216.34", port=8000),
            SimpleNamespace(ip="93.184.216.35", port=8000),
        ],
        block_at_registration=[100, 100],
    )

    def _commit(block: int):
        return (
            block,
            json.dumps(
                {
                    "role": "miner",
                    "track": "private",
                    "element_id": "football",
                    "image_repo": "ghcr.io/org/miner",
                    "image_tag": "v1",
                    "image_digest": VALID_DIGEST,
                }
            ),
        )

    class _FakeSubtensor:
        async def metagraph(self, _netuid, mechid=None):
            return metagraph

        async def get_all_revealed_commitments(self, _netuid):
            return {
                "hk-original": [_commit(120)],
                "hk-clone": [_commit(200)],
            }

    async def _fake_dataset(*_args, **_kwargs):
        for idx in range(10):
            yield {
                "payload": {
                    "element_id": "football",
                    "lane": "private",
                    "block": 300 + idx,
                    "telemetry": {"miner": {"hotkey": "hk-original"}},
                    "metrics": {"composite_score": 0.500},
                }
            }
            yield {
                "payload": {
                    "element_id": "football",
                    "lane": "private",
                    "block": 300 + idx,
                    "telemetry": {"miner": {"hotkey": "hk-clone"}},
                    "metrics": {"composite_score": 0.501},
                }
            }

    async def _fake_challenge_scores(**_kwargs):
        return {
            ("val", 0): deque([(f"c{i}", 0.500, 300 + i) for i in range(10)]),
            ("val", 1): deque([(f"c{i}", 0.501, 300 + i) for i in range(10)]),
        }

    def _fake_pick_winner(provisional_uid, **kwargs):
        tiebreak_kwargs_seen.append((provisional_uid, kwargs))
        return 0

    async def _forbid_public_commit_lookup(*_args, **_kwargs):
        raise AssertionError("private tiebreak must not call public commit lookup")

    monkeypatch.setattr(winner_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(private_registry_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(winner_mod, "get_subtensor", AsyncMock(return_value=_FakeSubtensor()))
    monkeypatch.setattr(
        winner_mod,
        "get_validator_indexes_from_chain",
        AsyncMock(return_value={"val": "idx"}),
    )
    monkeypatch.setattr(winner_mod, "dataset_sv_multi", _fake_dataset)
    monkeypatch.setattr(
        winner_mod,
        "collect_recent_challenge_scores_by_validator_miner",
        _fake_challenge_scores,
    )
    monkeypatch.setattr(winner_mod, "_first_commit_block_by_miner", _forbid_public_commit_lookup)
    monkeypatch.setattr(winner_mod, "pick_winner_with_tiebreak", _fake_pick_winner)
    monkeypatch.setattr(
        private_registry_mod,
        "fetch_inactive_miner_tuples",
        AsyncMock(return_value=set()),
    )

    winner_uid, _scores, _meta, rows = await winner_mod.get_winner_for_element(
        element_id="football",
        current_window_id="block-310",
        tail=500,
        m_min=1,
        lane="private",
    )

    assert winner_uid == 0
    assert len(tiebreak_kwargs_seen) == 1
    provisional_uid, kwargs = tiebreak_kwargs_seen[0]
    assert provisional_uid == 1
    assert kwargs["first_commit_block_by_hk"] == {
        "hk-original": 120,
        "hk-clone": 200,
    }
    assert {row["hotkey"]: row["coldkey"] for row in rows} == {
        "hk-original": "ck-a",
        "hk-clone": "ck-b",
    }


def test_private_ranked_weights_honors_tiebreak_winner_and_dedupes_coldkeys():
    rows = [
        {
            "hotkey": "hk-clone-1",
            "uid": 10,
            "coldkey": "ck-sybil",
            "avg_score": 0.501,
            "n_challenges": 30,
        },
        {
            "hotkey": "hk-clone-2",
            "uid": 11,
            "coldkey": "ck-sybil",
            "avg_score": 0.5009,
            "n_challenges": 30,
        },
        {
            "hotkey": "hk-clone-3",
            "uid": 12,
            "coldkey": "ck-sybil",
            "avg_score": 0.5008,
            "n_challenges": 30,
        },
        {
            "hotkey": "hk-original",
            "uid": 20,
            "coldkey": "ck-honest-1",
            "avg_score": 0.500,
            "n_challenges": 30,
        },
        {
            "hotkey": "hk-third",
            "uid": 30,
            "coldkey": "ck-honest-2",
            "avg_score": 0.480,
            "n_challenges": 30,
        },
    ]

    ranked = _ranked_private_rows(rows, min_samples=20, winner_uid=20)
    assert [(r["rank"], r["uid"], r["coldkey"]) for r in ranked] == [
        (1, 20, "ck-honest-1"),
        (2, 10, "ck-sybil"),
        (3, 30, "ck-honest-2"),
    ]

    allocs = _private_ranked_weight_allocations(
        rows,
        elem_weight=0.5,
        min_samples=20,
        winner_uid=20,
    )
    assert [(uid, share) for uid, share, _row in allocs] == [
        (20, 0.4),
        (10, 0.075),
        (30, 0.025),
    ]


@pytest.mark.asyncio
async def test_spotcheck_runner_rejects_disjoint_predictions_with_same_scalar_score(
    monkeypatch,
):
    gt = [
        FramePrediction(frame=100, action="foul"),
        FramePrediction(frame=300, action="save"),
        FramePrediction(frame=500, action="shot"),
        FramePrediction(frame=700, action="aerial_duel"),
    ]
    live_preds = [
        FramePrediction(frame=100, action="foul"),
        FramePrediction(frame=700, action="aerial_duel"),
    ]
    spotcheck_preds = [
        FramePrediction(frame=300, action="save"),
        FramePrediction(frame=500, action="shot"),
    ]
    live_score = score_predictions(live_preds, gt)
    spot_score = score_predictions(spotcheck_preds, gt)
    assert abs(live_score - spot_score) < 1e-6

    cfg = runner_config.RunnerConfig(
        challenge_id="chal-disjoint",
        video_url="http://video-proxy/v.mp4",
        ground_truth=gt,
        original_score=live_score,
        miner_hotkey="5MinerHotkey",
        match_threshold=0.98,
        miner_timeout_s=30.0,
        allowed_video_domains=frozenset({"video-proxy"}),
        miner_url="http://miner:8000",
        groundtruth_type="soccer_action",
        original_predictions=live_preds,
    )
    emitted = Mock()
    monkeypatch.setattr(runner, "wait_for_ready", AsyncMock(return_value=True))
    monkeypatch.setattr(
        runner,
        "send_challenge",
        AsyncMock(
            return_value=(
                ChallengeResponse(
                    challenge_id="chal-disjoint",
                    predictions=spotcheck_preds,
                    processing_time=0.5,
                ),
                0.5,
                False,
            )
        ),
    )
    monkeypatch.setattr(runner, "emit", emitted)

    with pytest.raises(SystemExit) as exc_info:
        await runner.run(cfg)

    assert exc_info.value.code == 1
    payload = emitted.call_args.args[0]
    assert payload["status"] == "FAIL"
    assert payload["reason"] == "prediction_mismatch"
    assert payload["payload_match"] is False


def test_spotcheck_runner_supports_cricket_and_tcg_elements():
    cricket_gt = CricketDeliveryPrediction(
        kph=138.0,
        bounce_x=6.5,
        bounce_y=-0.1,
        stump_y=0.05,
        stump_z=0.65,
        deviation=0.8,
        swing_angle=0.6,
        release_y=-0.35,
        release_z=2.05,
        impact_x=1.2,
        impact_y=0.02,
        impact_z=0.55,
    )
    cricket_cfg = runner_config.RunnerConfig(
        challenge_id="chal-cricket",
        video_url="http://video-proxy/c.mp4",
        ground_truth=cricket_gt,
        original_score=1.0,
        miner_hotkey="5Miner",
        match_threshold=0.98,
        miner_timeout_s=30.0,
        allowed_video_domains=frozenset({"video-proxy"}),
        miner_url="http://miner:8000",
        groundtruth_type="cricket_delivery",
        original_predictions=cricket_gt,
    )
    matching_resp = ChallengeResponse(
        challenge_id="chal-cricket",
        prediction=PredictionPayload(type="cricket_delivery", item=cricket_gt),
        processing_time=0.2,
    )
    assert runner._score_response(matching_resp, cricket_cfg) == pytest.approx(1.0)
    assert runner.predictions_match(cricket_gt, matching_resp, cricket_cfg) is True

    wrong_cricket = cricket_gt.model_copy(update={"kph": 95.0, "bounce_x": 12.0, "stump_z": 1.8})
    wrong_resp = ChallengeResponse(
        challenge_id="chal-cricket",
        prediction=PredictionPayload(type="cricket_delivery", item=wrong_cricket),
        processing_time=0.2,
    )
    assert runner._score_response(wrong_resp, cricket_cfg) < 0.98
    assert runner.predictions_match(cricket_gt, wrong_resp, cricket_cfg) is False

    tcg_gt = TCGGradingPrediction(
        Header=TCGGradingHeader(card_grade=9),
        Grading_Features=TCGGradingFeatures(
            subgrade_surface=9,
            subgrade_centering=10,
            subgrade_edges=9,
            subgrade_corners=9,
        ),
    )
    assert runner_config._infer_groundtruth_type(tcg_gt.model_dump()) == "tcg_grading"
    assert runner_config._infer_groundtruth_type(cricket_gt.model_dump()) == "cricket_delivery"
    tcg_cfg = runner_config.RunnerConfig(
        challenge_id="chal-tcg",
        video_url="http://video-proxy/t.jpg",
        ground_truth=tcg_gt,
        original_score=1.0,
        miner_hotkey="5Miner",
        match_threshold=0.98,
        miner_timeout_s=30.0,
        allowed_video_domains=frozenset({"video-proxy"}),
        miner_url="http://miner:8000",
        groundtruth_type="tcg_grading",
        original_predictions=tcg_gt,
    )
    tcg_resp = ChallengeResponse(
        challenge_id="chal-tcg",
        prediction=tcg_gt,
        processing_time=0.1,
    )
    assert runner._score_response(tcg_resp, tcg_cfg) == pytest.approx(1.0)
    assert runner.predictions_match(tcg_gt, tcg_resp, tcg_cfg) is True


@pytest.mark.asyncio
async def test_spotcheck_miner_client_signs_exact_wire_bytes(monkeypatch):
    keypair = Keypair.create_from_seed("0x" + "11" * 32)
    captured = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured["headers"] = dict(request.headers)
        captured["body"] = request.content
        return httpx.Response(
            200,
            json={
                "challenge_id": "chal-signed",
                "predictions": [{"frame": 1, "action": "pass"}],
                "processing_time": 0.1,
            },
            request=request,
        )

    transport = httpx.MockTransport(_handler)
    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        miner_client.httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(*args, transport=transport, **kwargs),
    )

    resp, _elapsed, timed_out = await miner_client.send_challenge(
        challenge_id="chal-signed",
        video_url="http://video-proxy/v.mp4",
        timeout_s=10.0,
        miner_url="http://miner:8000",
        miner_hotkey="5MinerHotkey",
        keypair=keypair,
    )

    assert timed_out is False
    assert resp is not None
    headers = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers["x-validator-hotkey"] == keypair.ss58_address
    assert headers["x-miner-hotkey"] == "5MinerHotkey"
    nonce = headers["x-nonce"]
    sig_hex = headers["x-signature"].removeprefix("0x")
    payload_hash = hashlib.blake2b(captured["body"], digest_size=32).hexdigest()
    assert keypair.verify(f"{nonce}{payload_hash}".encode(), bytes.fromhex(sig_hex))


def test_build_miner_network_policy_and_auth_toggle():
    cfg = _spotcheck_config(disable_miner_auth=False)
    policy = job_factory.build_miner_network_policy(cfg, "abcd1234")
    assert policy.kind == "NetworkPolicy"
    assert policy.spec.policy_types == ["Ingress", "Egress"]
    assert policy.spec.ingress[0].ports[0].port == 8000
    egress_ports = {p.port for rule in policy.spec.egress for p in rule.ports}
    assert egress_ports == {80, 53}

    miner_job = job_factory.build_miner_job(
        cfg,
        spotcheck_id="abcd1234",
        image_repo="ghcr.io/example/miner",
        image_tag="v1",
        image_digest=VALID_DIGEST,
        miner_hotkey="5MinerHotkey1234567890",
    )
    env_names = {e.name for e in miner_job.spec.template.spec.containers[0].env}
    assert env_names == {"NETUID"}


@pytest.mark.asyncio
async def test_attempt_spotcheck_manages_network_policy_and_unschedulable_pod(
    monkeypatch,
):
    cfg = _spotcheck_config(enable_network_policy=True)
    net_api = Mock()
    core_api = Mock()
    core_api.networking_api = net_api
    core_api.list_namespaced_pod.return_value = SimpleNamespace(
        items=[
            SimpleNamespace(
                status=SimpleNamespace(
                    container_statuses=[],
                    conditions=[SimpleNamespace(type="PodScheduled", reason="Unschedulable")],
                )
            )
        ]
    )
    batch_api = Mock()

    monkeypatch.setattr(orchestrator, "create_miner_job", Mock())
    monkeypatch.setattr(orchestrator, "create_miner_service", Mock())
    monkeypatch.setattr(orchestrator, "wait_for_miner_ready", Mock(return_value=False))
    monkeypatch.setattr(orchestrator, "cleanup_miner", Mock())

    reason = await orchestrator._attempt_spotcheck(
        cfg,
        batch_api,
        core_api,
        target={
            "miner_hotkey": "5MinerHotkey1234567890",
            "challenge_id": "chal-1",
            "video_url": "https://scoredata.me/clip.mp4",
            "image_repo": "ghcr.io/example/miner",
            "image_tag": "v1",
            "image_digest": VALID_DIGEST,
            "original_score": 0.9,
        },
        ground_truth_json="[]",
    )

    assert reason == "pod_unschedulable"
    assert reason in orchestrator.INFRASTRUCTURE_REASONS
    net_api.create_namespaced_network_policy.assert_called_once()
    net_api.delete_namespaced_network_policy.assert_called_once()


def test_default_private_spotcheck_interval_is_thirty_minutes(monkeypatch):
    monkeypatch.delenv("PRIVATE_SPOTCHECK_INTERVAL_S", raising=False)
    get_settings.cache_clear()
    try:
        assert get_settings().PRIVATE_SPOTCHECK_INTERVAL_S == 1800
    finally:
        get_settings.cache_clear()
