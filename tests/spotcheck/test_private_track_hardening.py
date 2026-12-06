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
from scorevision.utils.inactive_miners import InactiveMinerTuple
from scorevision.utils.schemas import (
    ChallengeRequest,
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
ALT_DIGEST = "sha256:" + "b" * 64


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
async def test_private_lane_tiebreak_preserves_earliest_commit_across_model_upgrades(
    monkeypatch,
):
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

    def _commit(block: int, digest: str = VALID_DIGEST):
        return (
            block,
            json.dumps(
                {
                    "role": "miner",
                    "track": "private",
                    "element_id": "football",
                    "image_repo": "ghcr.io/org/miner",
                    "image_tag": "v1",
                    "image_digest": digest,
                }
            ),
        )

    class _FakeSubtensor:
        async def metagraph(self, _netuid, mechid=None):
            return metagraph

        async def get_all_revealed_commitments(self, _netuid):
            return {
                # Pre-reg (50), invalid repo squat (110), and inactive (115) must all be ignored;
                # earliest valid is 120; upgrade at 250 must keep priority at 120!
                "hk-original": [
                    _commit(50, VALID_DIGEST),
                    (
                        110,
                        json.dumps(
                            {
                                "role": "miner",
                                "track": "private",
                                "element_id": "football",
                                "image_repo": "",
                                "image_digest": VALID_DIGEST,
                            }
                        ),
                    ),
                    _commit(115, VALID_DIGEST),
                    _commit(120, VALID_DIGEST),
                    _commit(250, ALT_DIGEST),
                ],
                "hk-clone": [_commit(200, VALID_DIGEST)],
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

    collected_kwargs = {}

    async def _fake_challenge_scores(**kwargs):
        collected_kwargs.update(kwargs)
        return {
            ("val", 0): deque([(f"c{i}", 0.500, 300 + i) for i in range(10)]),
            ("val", 1): deque([(f"c{i}", 0.501, 300 + i) for i in range(10)]),
        }

    def _fake_pick_winner(provisional_uid, **kwargs):
        tiebreak_kwargs_seen.append((provisional_uid, kwargs))
        out_sim = kwargs.get("out_similar_uids")
        if out_sim is not None:
            out_sim.update({0, 1})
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
        AsyncMock(
            return_value={
                InactiveMinerTuple(hotkey="hk-original", element_id="football", commit_block=115)
            }
        ),
    )

    winner_uid, _scores, _meta, rows = await winner_mod.get_winner_for_element(
        element_id="football",
        current_window_id="block-310",
        tail=500,
        m_min=1,
        lane="private",
    )

    assert winner_uid == 0
    assert collected_kwargs["enforce_lane"] is True
    assert collected_kwargs["block_at_registration_by_uid"] == {0: 100, 1: 100}
    provisional_uid, kwargs = tiebreak_kwargs_seen[0]
    assert provisional_uid == 1
    assert kwargs["first_commit_block_by_hk"] == {
        "hk-original": 120,
        "hk-clone": 200,
    }
    by_hk = {row["hotkey"]: row for row in rows}
    assert (by_hk["hk-original"]["coldkey"], by_hk["hk-original"]["image_digest"]) == (
        "ck-a",
        ALT_DIGEST,
    )
    assert by_hk["hk-original"].get("tiebreak_clone") is None
    assert by_hk["hk-clone"].get("tiebreak_clone") is True


@pytest.mark.asyncio
async def test_collect_recent_challenge_scores_filters_prereg_and_wrong_lane(monkeypatch):
    async def _fake_dataset(*_args, **_kwargs):
        samples = [
            # Wrong lane -> dropped
            ("public", 300, "c-pub", 0.99),
            # Pre-registration block -> dropped
            ("private", 150, "c-old", 0.99),
            # Valid private post-registration sample -> kept
            ("private", 250, "c-ok", 0.55),
        ]
        for lane_name, blk, cid, score in samples:
            yield {
                "hotkey": "val-hk",
                "payload": {
                    "element_id": "football",
                    "lane": lane_name,
                    "block": blk,
                    "challenge_id": cid,
                    "telemetry": {"miner": {"hotkey": "hk-0"}},
                    "metrics": {"composite_score": score},
                },
            }

    monkeypatch.setattr(winner_mod, "dataset_sv_multi", _fake_dataset)
    result = await winner_mod.collect_recent_challenge_scores_by_validator_miner(
        tail=500,
        validator_indexes={"val-hk": "idx"},
        hk_to_uid={"hk-0": 0},
        element_id="football",
        current_window_id="block-300",
        lane="private",
        block_at_registration_by_uid={0: 200},
        enforce_lane=True,
    )
    assert list(result[("val-hk", 0)]) == [("val-hk:c-ok", 0.55, 250)]


def test_private_ranked_weights_honors_tiebreak_target_uid_coldkey_and_digest_dedupe():
    rows = [
        {
            "hotkey": "hk-clone-1",
            "uid": 10,
            "coldkey": "ck-sybil",
            "image_digest": VALID_DIGEST,
            "avg_score": 0.501,
            "n_challenges": 30,
        },
        {
            "hotkey": "hk-clone-2",
            "uid": 11,
            "coldkey": "ck-sybil",
            "image_digest": VALID_DIGEST,
            "avg_score": 0.5009,
            "n_challenges": 30,
        },
        {
            "hotkey": "hk-digest-copy",
            "uid": 12,
            "coldkey": "ck-other-sybil",
            "image_digest": VALID_DIGEST,
            "avg_score": 0.5008,
            "n_challenges": 30,
        },
        {
            "hotkey": "hk-empty-ck",
            "uid": 13,
            "coldkey": "",
            "image_digest": "sha256:" + "c" * 64,
            "avg_score": 0.5007,
            "n_challenges": 30,
        },
        {
            "hotkey": "hk-behavioral-clone",
            "uid": 14,
            "coldkey": "ck-fresh-clone",
            "image_digest": "sha256:" + "e" * 64,
            "avg_score": 0.5006,
            "n_challenges": 30,
            "tiebreak_clone": True,
        },
        {
            "hotkey": "hk-original",
            "uid": 20,
            "coldkey": "ck-honest-1",
            "image_digest": ALT_DIGEST,
            "avg_score": 0.500,
            "n_challenges": 30,
        },
        {
            "hotkey": "hk-third",
            "uid": 30,
            "coldkey": "ck-honest-2",
            "image_digest": "sha256:" + "d" * 64,
            "avg_score": 0.480,
            "n_challenges": 30,
        },
    ]

    # 1. Honors winner_uid=20 at Rank 1, excludes behavioral clones (even on fresh coldkey+digest),
    #    dedupes ck-sybil + same image_digest + empty coldkey
    ranked = _ranked_private_rows(rows, min_samples=20, winner_uid=20)
    assert [(r["rank"], r["uid"], r["coldkey"]) for r in ranked] == [
        (1, 20, "ck-honest-1"),
        (2, 10, "ck-sybil"),
        (3, 30, "ck-honest-2"),
    ]

    # 2. Winner with empty coldkey is never dropped when other rows have coldkeys
    rows_empty_winner = [
        {"hotkey": "w", "uid": 20, "coldkey": "", "avg_score": 0.50, "n_challenges": 30},
        {"hotkey": "s", "uid": 30, "coldkey": "ck-2", "avg_score": 0.48, "n_challenges": 30},
    ]
    ranked_empty_w = _ranked_private_rows(rows_empty_winner, min_samples=20, winner_uid=20)
    assert [r["uid"] for r in ranked_empty_w] == [20, 30]

    # 3. When winner.py routes disqualified copycat to TARGET_UID=6 (not in eligible rows),
    # _private_ranked_weight_allocations returns [] so weights_loop routes to TARGET_UID=6!
    assert (
        _private_ranked_weight_allocations(rows, elem_weight=0.5, min_samples=20, winner_uid=6)
        == []
    )


@pytest.mark.asyncio
async def test_private_sequential_tiebreak_protects_rank2_and_rank3_from_clones(monkeypatch):
    """Sequential tiebreak excludes Rank 2 clones (fresh coldkey + rebuilt digest) from podium."""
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
        hotkeys=["hk-r1", "hk-r2-orig", "hk-r2-clone", "hk-r3"],
        coldkeys=["ck-1", "ck-2", "ck-2-sybil", "ck-3"],
        axons=[SimpleNamespace(ip=f"93.184.216.{34 + i}", port=8000) for i in range(4)],
        block_at_registration=[100, 100, 100, 100],
    )

    def _c(block: int, char: str):
        return (
            block,
            json.dumps(
                {
                    "role": "miner",
                    "track": "private",
                    "element_id": "football",
                    "image_repo": f"ghcr.io/org/m-{char}",
                    "image_digest": "sha256:" + char * 64,
                }
            ),
        )

    class _FakeSubtensor:
        async def metagraph(self, _netuid, mechid=None):
            return metagraph

        async def get_all_revealed_commitments(self, _netuid):
            return {
                "hk-r1": [_c(110, "a")],
                "hk-r2-orig": [_c(120, "b")],
                "hk-r2-clone": [_c(200, "c")],
                "hk-r3": [_c(130, "d")],
            }

    async def _fake_dataset(*_args, **_kwargs):
        score_map = {"hk-r1": 0.80, "hk-r2-orig": 0.600, "hk-r2-clone": 0.601, "hk-r3": 0.45}
        for i in range(25):
            for hk, sc in score_map.items():
                yield {
                    "payload": {
                        "element_id": "football",
                        "lane": "private",
                        "block": 300 + i,
                        "telemetry": {"miner": {"hotkey": hk}},
                        "metrics": {"composite_score": sc},
                    }
                }

    async def _fake_challenge_scores(**_kwargs):
        return {
            ("val", 0): deque([(f"c{i}", 0.80 + (i % 3) * 0.01, 300 + i) for i in range(25)]),
            ("val", 1): deque([(f"c{i}", 0.600 + (i % 4) * 0.005, 300 + i) for i in range(25)]),
            ("val", 2): deque([(f"c{i}", 0.601 + (i % 4) * 0.005, 300 + i) for i in range(25)]),
            ("val", 3): deque([(f"c{i}", 0.45 + (i % 2) * 0.02, 300 + i) for i in range(25)]),
        }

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
    monkeypatch.setattr(
        private_registry_mod,
        "fetch_inactive_miner_tuples",
        AsyncMock(return_value=set()),
    )

    winner_uid, _scores, _meta, rows = await winner_mod.get_winner_for_element(
        element_id="football",
        current_window_id="block-330",
        tail=500,
        m_min=20,
        lane="private",
    )

    assert winner_uid == 0
    ranked = _ranked_private_rows(rows, min_samples=20, winner_uid=winner_uid)
    # hk-r2-clone (uid 2) is defeated by hk-r2-orig (uid 1) AND excluded from Rank 3!
    assert [(r["rank"], r["uid"]) for r in ranked] == [(1, 0), (2, 1), (3, 3)]


@pytest.mark.asyncio
async def test_spotcheck_runner_rejects_disjoint_and_accepts_reordered_soccer_preds(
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
    assert abs(live_score - score_predictions(spotcheck_preds, gt)) < 1e-6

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

    # Shuffled matching predictions within ±1 frame must pass regardless of ordering
    reordered_resp = ChallengeResponse(
        challenge_id="chal-disjoint",
        predictions=[
            FramePrediction(frame=701, action="aerial_duel"),
            FramePrediction(frame=99, action="foul"),
        ],
        processing_time=0.4,
    )
    assert runner.predictions_match(live_preds, reordered_resp, cfg) is True

    # Fail-closed when require_original_predictions=True and original_predictions is None
    strict_cfg = runner_config.RunnerConfig(
        **{**cfg.__dict__, "original_predictions": None, "require_original_predictions": True}
    )
    assert runner.predictions_match(None, reordered_resp, strict_cfg) is False

    # Disjoint predictions with identical scalar score fail with prediction_mismatch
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
    assert payload["reason"] == "prediction_mismatch"
    assert payload["payload_match"] is False


def test_cricket_predictions_match_handles_none_fields_and_gt_meta_unwrapping():
    # Deterministic cricket delivery with impact_x/y/z = None (weight 0.23) must match itself!
    cricket_partial = CricketDeliveryPrediction(
        kph=138.0,
        bounce_x=6.5,
        bounce_y=-0.1,
        stump_y=0.05,
        stump_z=0.65,
        deviation=0.8,
        swing_angle=0.6,
        release_y=-0.35,
        release_z=2.05,
        impact_x=None,
        impact_y=None,
        impact_z=None,
    )
    cfg = runner_config.RunnerConfig(
        challenge_id="chal-cricket",
        video_url="http://video-proxy/c.mp4",
        ground_truth=cricket_partial,
        original_score=0.77,
        miner_hotkey="5Miner",
        match_threshold=0.98,
        miner_timeout_s=30.0,
        allowed_video_domains=frozenset({"video-proxy"}),
        miner_url="http://miner:8000",
        groundtruth_type="cricket_delivery",
        original_predictions=cricket_partial,
    )
    identical_resp = ChallengeResponse(
        challenge_id="chal-cricket",
        prediction=PredictionPayload(type="cricket_delivery", item=cricket_partial),
        processing_time=0.2,
    )
    assert runner.predictions_match(cricket_partial, identical_resp, cfg) is True

    divergent = cricket_partial.model_copy(update={"kph": 95.0, "bounce_x": 12.0, "impact_x": 1.0})
    divergent_resp = ChallengeResponse(
        challenge_id="chal-cricket",
        prediction=PredictionPayload(type="cricket_delivery", item=divergent),
        processing_time=0.2,
    )
    assert runner.predictions_match(cricket_partial, divergent_resp, cfg) is False

    # Verify [{"meta": {...}}] & PredictionPayload({"type": ..., "item": {...}}) unwrapping
    wrapped_cricket = [{"meta": cricket_partial.model_dump()}]
    assert runner_config._infer_groundtruth_type(wrapped_cricket) == "cricket_delivery"
    parsed_c = runner_config._parse_ground_truth(wrapped_cricket, "cricket_delivery")
    assert isinstance(parsed_c, CricketDeliveryPrediction)
    assert parsed_c.kph == 138.0

    envelope = {"type": "cricket_delivery", "item": cricket_partial.model_dump()}
    parsed_env = runner_config._parse_original_predictions(envelope, "cricket_delivery")
    assert isinstance(parsed_env, CricketDeliveryPrediction)
    assert parsed_env.kph == 138.0

    # Empty original_predictions=[] for cricket/TCG must NOT crash load_config()
    assert runner_config._parse_original_predictions([], "cricket_delivery") is None
    assert runner_config._parse_original_predictions([], "tcg_grading") is None

    with pytest.raises(ValueError):
        runner_config._parse_ground_truth([], "cricket_delivery")
    with pytest.raises(ValueError):
        runner_config._parse_ground_truth([], "tcg_grading")


@pytest.mark.asyncio
async def test_tcg_spotcheck_sends_image_url_not_video_url_over_wire(monkeypatch):
    tcg_gt = TCGGradingPrediction(
        Header=TCGGradingHeader(card_grade=9),
        Grading_Features=TCGGradingFeatures(
            subgrade_surface=9,
            subgrade_centering=10,
            subgrade_edges=9,
            subgrade_corners=9,
        ),
    )
    captured_body = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_body["json"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "challenge_id": "chal-tcg",
                "prediction": tcg_gt.model_dump(),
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
    monkeypatch.setattr(runner, "wait_for_ready", AsyncMock(return_value=True))
    emitted = Mock()
    monkeypatch.setattr(runner, "emit", emitted)

    tcg_cfg = runner_config.RunnerConfig(
        challenge_id="chal-tcg",
        video_url="http://video-proxy/card.jpg",
        ground_truth=tcg_gt,
        original_score=1.0,
        miner_hotkey="5Miner",
        match_threshold=0.98,
        miner_timeout_s=10.0,
        allowed_video_domains=frozenset({"video-proxy"}),
        miner_url="http://miner:8000",
        groundtruth_type="tcg_grading",
        original_predictions=tcg_gt,
    )

    with pytest.raises(SystemExit) as exc_info:
        await runner.run(tcg_cfg)

    assert exc_info.value.code == 0
    assert emitted.call_args.args[0]["status"] == "PASS"
    parsed_req = ChallengeRequest(**captured_body["json"])
    assert parsed_req.image_url == "http://video-proxy/card.jpg"
    assert parsed_req.video_url is None
    assert "video_url" not in captured_body["json"]


@pytest.mark.asyncio
async def test_fiber_signing_binds_miner_hotkey_and_auth_401_is_infra_failure(monkeypatch):
    keypair = Keypair.create_from_seed("0x" + "11" * 32)
    miner_hk = "5DFwFpurRFaT5VtjdsATUnRakGhvUdgCghF61457QbWdsnJp"
    captured = {}

    def _ok_handler(request: httpx.Request) -> httpx.Response:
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

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        miner_client.httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(
            *args, transport=httpx.MockTransport(_ok_handler), **kwargs
        ),
    )

    resp, _elapsed, timed_out = await miner_client.send_challenge(
        challenge_id="chal-signed",
        video_url="http://video-proxy/v.mp4",
        timeout_s=10.0,
        miner_url="http://miner:8000",
        miner_hotkey=miner_hk,
        keypair=keypair,
    )

    assert timed_out is False and resp is not None
    headers = {k.lower(): v for k, v in captured["headers"].items()}
    nonce = headers["nonce"]
    assert "_" in nonce and int(nonce.split("_")[0]) > 0
    sig_hex = headers["signature"].removeprefix("0x")
    payload_hash = hashlib.sha256(captured["body"]).hexdigest()
    # Exact Fiber construct_header_signing_message format: f"{nonce}:{miner_hotkey}:{payload_hash}"
    assert keypair.verify(f"{nonce}:{miner_hk}:{payload_hash}", bytes.fromhex(sig_hex))
    assert not keypair.verify(f"{nonce}:5DifferentMiner:{payload_hash}", bytes.fromhex(sig_hex))

    # HTTP 401 from an untrusted miner must NOT grant infrastructure_failure immunity
    monkeypatch.setattr(
        miner_client.httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(
            *args,
            transport=httpx.MockTransport(
                lambda req: httpx.Response(401, text="Invalid signature", request=req)
            ),
            **kwargs,
        ),
    )
    monkeypatch.setattr(runner, "wait_for_ready", AsyncMock(return_value=True))
    emitted = Mock()
    monkeypatch.setattr(runner, "emit", emitted)
    cfg = runner_config.RunnerConfig(
        challenge_id="chal-signed",
        video_url="http://video-proxy/v.mp4",
        ground_truth=[FramePrediction(frame=1, action="pass")],
        original_score=1.0,
        miner_hotkey=miner_hk,
        match_threshold=0.98,
        miner_timeout_s=10.0,
        allowed_video_domains=frozenset({"video-proxy"}),
        miner_url="http://miner:8000",
        keypair=keypair,
    )
    with pytest.raises(SystemExit) as exc_info:
        await runner.run(cfg)
    assert exc_info.value.code == 1
    assert emitted.call_args.args[0]["reason"] == "no_response"
    assert (
        orchestrator._failure_reason("Failed", emitted.call_args.args[0]) == "spotcheck_no_response"
    )


@pytest.mark.asyncio
async def test_orchestrator_network_policy_fail_closed_and_large_payload_configmap(
    monkeypatch,
):
    target = {
        "miner_hotkey": "5MinerHotkey1234567890",
        "challenge_id": "chal-big",
        "video_url": "https://scoredata.me/clip.mp4",
        "image_repo": "ghcr.io/example/miner",
        "image_tag": "v1",
        "image_digest": VALID_DIGEST,
        "original_score": 0.9,
        "pillar_weights": {"foul": 2.0},
        "original_predictions": [{"frame": i, "action": "pass"} for i in range(1500)],
    }

    # 1. enable_network_policy=True without networking_api MUST fail closed (never spawn miner!)
    core_no_net = SimpleNamespace()
    create_miner_spy = Mock()
    monkeypatch.setattr(orchestrator, "create_miner_job", create_miner_spy)
    reason_no_net = await orchestrator._attempt_spotcheck(
        _spotcheck_config(enable_network_policy=True),
        Mock(),
        core_no_net,
        target,
        "[]",
    )
    assert reason_no_net == "infrastructure_failure"
    create_miner_spy.assert_not_called()

    # 2. Large payload (> 32 KiB) mounts ConfigMap instead of V1EnvVar (avoids 128 KB E2BIG)
    #    and deletes NetworkPolicy strictly AFTER cleanup_miner runs.
    call_order: list[str] = []
    net_api = Mock()
    net_api.create_namespaced_network_policy.side_effect = lambda *_a: call_order.append(
        "create_netpol"
    )
    net_api.delete_namespaced_network_policy.side_effect = lambda *_a: call_order.append(
        "delete_netpol"
    )
    core_api = Mock()
    core_api.networking_api = net_api
    core_api.create_namespaced_config_map.side_effect = lambda *_a: call_order.append("create_cm")
    core_api.delete_namespaced_config_map.side_effect = lambda *_a: call_order.append("delete_cm")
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

    monkeypatch.setattr(orchestrator, "create_miner_job", Mock())
    monkeypatch.setattr(orchestrator, "create_miner_service", Mock())
    monkeypatch.setattr(orchestrator, "wait_for_miner_ready", Mock(return_value=False))
    def _fake_cleanup(*_a, **_kw) -> bool:
        call_order.append("cleanup_miner")
        return True

    monkeypatch.setattr(orchestrator, "cleanup_miner", Mock(side_effect=_fake_cleanup))

    reason = await orchestrator._attempt_spotcheck(
        _spotcheck_config(enable_network_policy=True),
        Mock(),
        core_api,
        target,
        "[]",
    )
    assert reason == "pod_unschedulable"
    assert "create_cm" in call_order
    assert "delete_cm" in call_order
    assert call_order.index("cleanup_miner") < call_order.index("delete_netpol")

    # 3. disable_miner_auth=False requires signing_secret_name and keeps BLACKLIST_ENABLED=false
    with pytest.raises(ValueError):
        job_factory.build_miner_job(
            _spotcheck_config(disable_miner_auth=False, signing_secret_name=""),
            "abcd1234",
            "ghcr.io/example/miner",
            "v1",
            VALID_DIGEST,
            "5Miner",
        )

    signed_job = job_factory.build_miner_job(
        _spotcheck_config(disable_miner_auth=False, signing_secret_name="spotcheck-signer"),
        "abcd1234",
        "ghcr.io/example/miner",
        "v1",
        VALID_DIGEST,
        "5Miner",
    )
    signed_env = {e.name: e.value for e in signed_job.spec.template.spec.containers[0].env}
    assert "VERIFY_ENABLED" not in signed_env
    assert "VERIFY" not in signed_env
    assert signed_env["BLACKLIST_ENABLED"] == "false"
    assert signed_env["BLACKLIST"] == "false"
    assert signed_env["NETUID"] == "44"


def test_runner_load_config_reads_ground_truth_and_original_predictions_from_files(
    monkeypatch, tmp_path
):
    gt_file = tmp_path / "gt.json"
    orig_file = tmp_path / "orig.json"
    gt_file.write_text(json.dumps([{"frame": 10, "type": "goal"}]), encoding="utf-8")
    orig_file.write_text(json.dumps([{"frame": 10, "action": "goal"}]), encoding="utf-8")

    monkeypatch.setenv("CHALLENGE_ID", "c-file")
    monkeypatch.setenv("VIDEO_URL", "http://video-proxy/v.mp4")
    monkeypatch.setenv("GROUND_TRUTH_FILE", str(gt_file))
    monkeypatch.setenv("ORIGINAL_PREDICTIONS_FILE", str(orig_file))
    monkeypatch.delenv("GROUND_TRUTH_JSON", raising=False)
    monkeypatch.delenv("ORIGINAL_PREDICTIONS_JSON", raising=False)
    monkeypatch.setenv("ORIGINAL_SCORE", "1.0")
    monkeypatch.setenv("MINER_HOTKEY", "5Miner")

    cfg = runner_config.load_config()
    assert cfg.groundtruth_type == "soccer_action"
    assert len(cfg.ground_truth) == 1 and cfg.ground_truth[0].action == "goal"
    assert cfg.original_predictions is not None and len(cfg.original_predictions) == 1


def test_default_private_spotcheck_interval_is_thirty_minutes(monkeypatch):
    monkeypatch.delenv("PRIVATE_SPOTCHECK_INTERVAL_S", raising=False)
    get_settings.cache_clear()
    try:
        assert get_settings().PRIVATE_SPOTCHECK_INTERVAL_S == 1800
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_private_runner_persists_and_recovers_original_predictions_and_metadata(
    monkeypatch,
):
    from scorevision.utils.r2 import R2Config
    from scorevision.validator.central.private_track import runner as pt_runner
    from scorevision.validator.central.private_track.challenges import Challenge
    from scorevision.validator.central.private_track.registry import RegisteredMiner

    # 1. _strip_for_public_shard preserves cricket_delivery & tcg_grading, keeps soccer unchanged
    assert pt_runner._strip_for_public_shard(
        {
            "score": 0.82,
            "challenge_id": "c-cricket",
            "miner_hotkey": "hk-1",
            "element_id": "manako/DetectCricketDelivery",
            "groundtruth_type": "cricket_delivery",
        }
    ) == {
        "score": 0.82,
        "challenge_id": "c-cricket",
        "miner_hotkey": "hk-1",
        "element_id": "manako/DetectCricketDelivery",
        "groundtruth_type": "cricket_delivery",
    }
    assert pt_runner._strip_for_public_shard(
        {
            "score": 0.82,
            "challenge_id": "c-soccer",
            "miner_hotkey": "hk-1",
            "element_id": "manako/DetectFootballEvent",
            "groundtruth_type": "soccer_action",
        }
    ) == {
        "score": 0.82,
        "challenge_id": "c-soccer",
        "miner_hotkey": "hk-1",
    }

    # 2. _upload_private_response_blob stores groundtruth_type, pillar_weights, image_url & empty []
    stored_objects: dict[str, bytes] = {}

    class _FakeBody:
        def __init__(self, data: bytes):
            self._data = data

        async def read(self) -> bytes:
            return self._data

    class _FakeS3Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def put_object(self, Bucket, Key, Body, ContentType=None):
            stored_objects[Key] = Body.encode("utf-8") if isinstance(Body, str) else Body

        async def get_object(self, Bucket, Key):
            if Key not in stored_objects:
                raise KeyError(Key)
            return {"Body": _FakeBody(stored_objects[Key])}

        async def list_objects_v2(self, Bucket, Prefix="", Delimiter="/", MaxKeys=1000):
            prefixes: set[str] = set()
            for key in stored_objects:
                if not key.startswith(Prefix):
                    continue
                rest = key[len(Prefix) :]
                if Delimiter in rest:
                    prefixes.add(Prefix + rest.split(Delimiter, 1)[0] + Delimiter)
            return {"CommonPrefixes": [{"Prefix": p} for p in sorted(prefixes)]}

    r2_cfg = R2Config(
        bucket="priv-bucket",
        account_id="acct",
        access_key_id="ak",
        secret_access_key="sk",
        concurrency=1,
    )
    fake_settings = SimpleNamespace(PRIVATE_RESPONSES_R2_PREFIX="private_responses")
    monkeypatch.setattr(pt_runner, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(pt_runner, "_private_responses_r2_config", lambda: r2_cfg)
    monkeypatch.setattr(pt_runner, "_private_responses_read_r2_config", lambda: r2_cfg)
    monkeypatch.setattr(pt_runner, "create_s3_client", lambda *_a, **_kw: _FakeS3Client())

    miner_old = RegisteredMiner(
        uid=7,
        hotkey="5MinerHK",
        ip="93.184.216.34",
        port=8000,
        image_repo="ghcr.io/org/miner",
        image_tag="v1",
        image_digest=VALID_DIGEST,
        commit_block=1000,
    )
    tcg_challenge = Challenge(
        challenge_id="chal-tcg-1",
        video_url=None,
        image_url="https://scoredata.me/card.jpg",
        ground_truth=TCGGradingPrediction(
            Header=TCGGradingHeader(card_grade=9),
            Grading_Features=TCGGradingFeatures(
                subgrade_surface=9,
                subgrade_centering=10,
                subgrade_edges=9,
                subgrade_corners=9,
            ),
        ),
        groundtruth_type="tcg_grading",
    )
    tcg_preds = [tcg_challenge.ground_truth.model_dump(mode="json")]
    uploaded_key = await pt_runner._upload_private_response_blob(
        element_id="manako/TCGGrading",
        miner=miner_old,
        challenge=tcg_challenge,
        block=2000,
        response_predictions=tcg_preds,
        pillar_weights={"tcg_grading": 1.0},
    )
    assert uploaded_key is not None
    assert (
        await pt_runner._upload_private_response_blob(
            element_id="manako/DetectFootballEvent",
            miner=miner_old,
            challenge=Challenge(
                challenge_id="chal-soccer-empty",
                video_url="https://scoredata.me/s.mp4",
                ground_truth=[],
                groundtruth_type="soccer_action",
            ),
            block=2001,
            response_predictions=[],
            pillar_weights={"soccer_action": 1.0},
        )
        is not None
    )
    assert (
        await pt_runner._upload_private_response_blob(
            element_id="manako/DetectFootballEvent",
            miner=miner_old,
            challenge=tcg_challenge,
            block=2002,
            response_predictions=None,
        )
        is None
    )

    # 3. Even after miner upgrades commit_block (1000 -> 3000) and public shard stripped element_id/URL,
    #    _fetch_private_response_blob + _build_pending_spotcheck recover full metadata & predictions!
    miner_upgraded = RegisteredMiner(
        uid=7,
        hotkey="5MinerHK",
        ip="93.184.216.34",
        port=8000,
        image_repo="ghcr.io/org/miner",
        image_tag="v2",
        image_digest=ALT_DIGEST,
        commit_block=3000,
    )
    stripped_tcg_row = {
        "challenge_id": "chal-tcg-1",
        "miner_hotkey": "5MinerHK",
        "block": 2000,
        "score": 0.95,
        "image_repo": "ghcr.io/org/miner",
        "image_tag": "v1",
        "image_digest": VALID_DIGEST,
        "scoring_version": 3,
        "element_id": "manako/TCGGrading",
        "groundtruth_type": "tcg_grading",
    }
    tcg_blob = await pt_runner._fetch_private_response_blob(stripped_tcg_row, miner_upgraded)
    assert tcg_blob is not None
    pending_tcg = pt_runner._build_pending_spotcheck(
        stripped_tcg_row, miner_upgraded, "5Coldkey", response_blob=tcg_blob
    )
    assert pending_tcg.groundtruth_type == "tcg_grading"
    assert pending_tcg.challenge_url == "https://scoredata.me/card.jpg"
    assert pending_tcg.pillar_weights == {"tcg_grading": 1.0}
    assert pending_tcg.original_predictions == tcg_preds

    # Stripped soccer row (no element_id, no groundtruth_type, no video_url) also recovers cleanly
    stripped_soccer_row = {
        "challenge_id": "chal-soccer-empty",
        "miner_hotkey": "5MinerHK",
        "block": 2001,
        "score": 0.0,
        "image_repo": "ghcr.io/org/miner",
        "image_tag": "v1",
        "image_digest": VALID_DIGEST,
        "scoring_version": 3,
    }
    soccer_blob = await pt_runner._fetch_private_response_blob(
        stripped_soccer_row, miner_upgraded
    )
    assert soccer_blob is not None
    pending_soccer = pt_runner._build_pending_spotcheck(
        stripped_soccer_row, miner_upgraded, "5Coldkey", response_blob=soccer_blob
    )
    assert pending_soccer.groundtruth_type == "soccer_action"
    assert pending_soccer.challenge_url == "https://scoredata.me/s.mp4"
    assert pending_soccer.pillar_weights == {"soccer_action": 1.0}
    assert pending_soccer.original_predictions == []


@pytest.mark.asyncio
async def test_pending_client_handles_null_gt_type_and_checker_job_enforces_signing_and_tcg_env(
    monkeypatch,
):
    from scorevision.spotcheck.orchestrator import pending_spotcheck_client

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "miner_hotkey": "5Miner",
                    "miner_image_repo": "ghcr.io/org/miner",
                    "miner_image_tag": "v1",
                    "miner_image_digest": VALID_DIGEST,
                    "scoring_version": 3,
                    "challenge_id": "chal-null-gt",
                    "challenge_url": "https://scoredata.me/card.jpg",
                    "original_score": 0.9,
                    "groundtruth_type": None,
                    "pillar_weights": {"tcg_grading": 1.0},
                    "original_predictions": [{"Header": {"card_grade": 9}}],
                }
            ],
            request=request,
        )

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        pending_spotcheck_client.httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_async_client(
            *args, transport=httpx.MockTransport(_handler), **kwargs
        ),
    )
    targets = await pending_spotcheck_client.fetch_pending_spotchecks("https://api.example", "tok")
    assert len(targets) == 1
    assert targets[0]["groundtruth_type"] == ""
    assert targets[0]["pillar_weights"] == {"tcg_grading": 1.0}
    assert targets[0]["original_predictions"] == [{"Header": {"card_grade": 9}}]

    with pytest.raises(ValueError, match="signing_secret_name"):
        job_factory.build_checker_job(
            _spotcheck_config(disable_miner_auth=False, signing_secret_name=""),
            spotcheck_id="abcd1234",
            challenge_id="c1",
            video_url="http://video-proxy/card.jpg",
            ground_truth_json="{}",
            original_score=0.9,
            miner_hotkey="5Miner",
        )

    checker_job = job_factory.build_checker_job(
        _spotcheck_config(disable_miner_auth=False, signing_secret_name="spotcheck-signer"),
        spotcheck_id="abcd1234",
        challenge_id="c1",
        video_url="http://video-proxy/card.jpg",
        ground_truth_json="{}",
        original_score=0.9,
        miner_hotkey="5Miner",
        groundtruth_type="tcg_grading",
    )
    env_map = {e.name: e for e in checker_job.spec.template.spec.containers[0].env}
    assert env_map["GROUNDTRUTH_TYPE"].value == "tcg_grading"
    assert env_map["IMAGE_URL"].value == "http://video-proxy/card.jpg"
    assert env_map["SPOTCHECK_SIGNING_SEED"].value_from.secret_key_ref.name == "spotcheck-signer"
    assert env_map["SPOTCHECK_SIGNING_SEED"].value_from.secret_key_ref.key == "seed"


def test_ranked_private_rows_records_coldkey_only_after_digest_dedupe():
    from scorevision.validator.core import weights as weights_mod

    rows = [
        {
            "uid": 1,
            "hotkey": "hk-1",
            "coldkey": "ck-A",
            "image_digest": "sha256:" + "1" * 64,
            "avg_score": 0.90,
            "n_challenges": 20,
        },
        {
            # New coldkey ck-B, but duplicates uid 1's image digest -> must be skipped
            # WITHOUT burning ck-B!
            "uid": 2,
            "hotkey": "hk-2",
            "coldkey": "ck-B",
            "image_digest": "sha256:" + "1" * 64,
            "avg_score": 0.88,
            "n_challenges": 20,
        },
        {
            # Same coldkey ck-B, unique digest -> MUST be selected for Rank 2!
            "uid": 3,
            "hotkey": "hk-3",
            "coldkey": "ck-B",
            "image_digest": "sha256:" + "2" * 64,
            "avg_score": 0.80,
            "n_challenges": 20,
        },
    ]

    ranked = weights_mod._ranked_private_rows(
        rows,
        min_samples=10,
        dedupe_coldkeys=True,
        dedupe_image_digests=True,
    )
    assert [r["uid"] for r in ranked] == [1, 3]


def test_soccer_predictions_match_uses_maximum_cardinality_matching():
    from types import SimpleNamespace

    from scorevision.spotcheck.runner.main import predictions_match
    from scorevision.utils.schemas import FramePrediction

    # Counterexample where shortest-edge greedy picks (2->3) and leaves 1 match
    # instead of the valid 2-edge assignment (2->0, 4->3).
    orig = [
        FramePrediction(frame=2, action="pass", confidence=0.9),
        FramePrediction(frame=4, action="pass", confidence=0.9),
    ]
    spot = [
        FramePrediction(frame=0, action="pass", confidence=0.9),
        FramePrediction(frame=3, action="pass", confidence=0.9),
    ]
    resp = SimpleNamespace(predictions=spot)
    cfg_exact = SimpleNamespace(
        groundtruth_type="soccer_action",
        prediction_match_threshold=1.0,
        require_original_predictions=True,
    )
    assert predictions_match(orig, resp, cfg_exact) is True
    assert predictions_match(list(reversed(orig)), resp, cfg_exact) is True

    # Cross-action frames must never match.
    wrong_action = SimpleNamespace(
        predictions=[
            FramePrediction(frame=0, action="shot", confidence=0.9),
            FramePrediction(frame=3, action="pass", confidence=0.9),
        ]
    )
    cfg_default = SimpleNamespace(
        groundtruth_type="soccer_action",
        prediction_match_threshold=0.85,
        require_original_predictions=True,
    )
    assert predictions_match(orig, wrong_action, cfg_default) is False


@pytest.mark.asyncio
async def test_oversized_miner_predictions_fail_closed_before_configmap(monkeypatch):
    from unittest.mock import MagicMock

    core_api = MagicMock()
    batch_api = MagicMock()
    monkeypatch.setattr(orchestrator, "MAX_CONFIGMAP_PAYLOAD_BYTES", 1_000)
    monkeypatch.setattr(orchestrator, "MAX_ORIGINAL_PREDICTIONS_PAYLOAD_BYTES", 700)
    monkeypatch.setattr(orchestrator, "MIN_CONFIGMAP_PREDICTIONS_HEADROOM_BYTES", 100)

    target = {
        "miner_hotkey": "5PadMiner",
        "challenge_id": "c-pad",
        "image_repo": "ghcr.io/evil/pad",
        "image_tag": "v1",
        "image_digest": "sha256:" + "a" * 64,
        "video_url": "https://scoredata.me/clip.mp4",
        "original_score": 0.5,
        "original_predictions": [{"frame": i, "action": "pad_" * 10} for i in range(40)],
    }

    reason = await orchestrator._attempt_spotcheck(
        _spotcheck_config(enable_network_policy=False),
        batch_api,
        core_api,
        target,
        ground_truth_json="[]",
    )
    assert reason == "spotcheck_payload_too_large"
    assert reason not in orchestrator.INFRASTRUCTURE_REASONS
    core_api.create_namespaced_config_map.assert_not_called()

    # Oversized validator ground truth must remain infrastructure_failure (never blame miner).
    small_target = {**target, "original_predictions": [{"frame": 1, "action": "pass"}]}
    gt_reason = await orchestrator._attempt_spotcheck(
        _spotcheck_config(enable_network_policy=False),
        batch_api,
        core_api,
        small_target,
        ground_truth_json="[" + "1," * 500 + "1]",
    )
    assert gt_reason == "infrastructure_failure"


@pytest.mark.asyncio
async def test_missing_signing_secret_or_checker_config_error_is_infra_failure(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    batch_api = MagicMock()
    core_api = MagicMock()
    core_api.read_namespaced_secret.return_value = SimpleNamespace(data={}, string_data=None)

    target = {
        "miner_hotkey": "5HonestMiner",
        "challenge_id": "c-sec",
        "image_repo": "ghcr.io/honest/miner",
        "image_tag": "v1",
        "image_digest": "sha256:" + "b" * 64,
        "video_url": "https://scoredata.me/clip.mp4",
        "original_score": 0.8,
    }
    cfg = _spotcheck_config(
        enable_network_policy=False,
        disable_miner_auth=False,
        signing_secret_name="missing-seed-secret",
    )

    reason = await orchestrator._attempt_spotcheck(cfg, batch_api, core_api, target, "[]")
    assert reason == "infrastructure_failure"
    batch_api.create_namespaced_job.assert_not_called()

    # When RBAC blocks pre-flight secret read (403), CreateContainerConfigError on checker pod
    # must still classify as infrastructure_failure instead of blacklisting the miner.
    class _Forbidden(Exception):
        status = 403

    core_api.read_namespaced_secret.side_effect = _Forbidden("forbidden")
    checker_pod = SimpleNamespace(
        status=SimpleNamespace(
            container_statuses=[
                SimpleNamespace(
                    state=SimpleNamespace(
                        waiting=SimpleNamespace(reason="CreateContainerConfigError")
                    )
                )
            ],
            init_container_statuses=[],
            conditions=[],
        )
    )
    core_api.list_namespaced_pod.return_value = SimpleNamespace(items=[checker_pod])
    monkeypatch.setattr(orchestrator, "create_miner_job", MagicMock())
    monkeypatch.setattr(orchestrator, "create_miner_service", MagicMock())
    monkeypatch.setattr(orchestrator, "wait_for_miner_ready", MagicMock(return_value=True))
    monkeypatch.setattr(orchestrator, "submit_job", MagicMock(return_value="checker-job"))
    monkeypatch.setattr(orchestrator, "wait_for_completion", MagicMock(return_value="Timeout"))
    monkeypatch.setattr(orchestrator, "read_checker_result", MagicMock(return_value=None))
    monkeypatch.setattr(orchestrator, "cleanup_job", MagicMock())
    monkeypatch.setattr(orchestrator, "cleanup_miner", MagicMock())

    reason2 = await orchestrator._attempt_spotcheck(cfg, batch_api, core_api, target, "[]")
    assert reason2 == "infrastructure_failure"


def test_build_pending_spotcheck_preserves_empty_tag_from_image_identity():
    import scorevision.validator.central.private_track.runner as pt_runner
    from scorevision.validator.central.private_track.registry import RegisteredMiner

    digest = "sha256:" + "c" * 64
    miner = RegisteredMiner(
        uid=7,
        hotkey="5Miner",
        ip="1.2.3.4",
        port=8000,
        image_repo="ghcr.io/example/miner",
        image_tag="old-tag",
        image_digest=digest,
        commit_block=100,
    )
    chosen = {
        "challenge_id": "ch-1",
        "video_url": "https://scoredata.me/v.mp4",
        "score": 0.75,
        "image_repo": "ghcr.io/example/miner",
        "image_tag": "",
        "image_digest": digest,
        "scoring_version": 1,
    }
    sc = pt_runner._build_pending_spotcheck(
        chosen,
        miner,
        "5Coldkey",
        image_identity=("ghcr.io/example/miner", "", digest),
    )
    assert sc.miner_image_tag == ""
    assert sc.miner_image_digest == digest


def test_cleanup_miner_returns_false_unless_job_and_pods_confirmed_gone():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from scorevision.spotcheck.orchestrator.job_executor import cleanup_miner

    # 1. Job deleted + empty pod list -> True
    batch = MagicMock()
    core = MagicMock()
    core.list_namespaced_pod.return_value = SimpleNamespace(items=[])
    assert (
        cleanup_miner(
            batch,
            core,
            "miner-job",
            "miner-svc",
            "spotcheck",
            spotcheck_id="sc1",
            wait_for_pod_termination_s=0,
        )
        is True
    )

    # 2. Job delete raises non-404 -> False even if pod list looks empty
    batch.delete_namespaced_job.side_effect = RuntimeError("api error")
    assert (
        cleanup_miner(
            batch,
            core,
            "miner-job",
            "miner-svc",
            "spotcheck",
            spotcheck_id="sc1",
            wait_for_pod_termination_s=0,
        )
        is False
    )

    # 3. Job delete returns 404 (never created) + pods empty -> True
    class _NotFound(Exception):
        status = 404

    batch.delete_namespaced_job.side_effect = _NotFound("gone")
    assert (
        cleanup_miner(
            batch,
            core,
            "miner-job",
            "miner-svc",
            "spotcheck",
            spotcheck_id="sc1",
            wait_for_pod_termination_s=0,
        )
        is True
    )

    # 4. Miner pod still present after wait -> False
    batch.delete_namespaced_job.side_effect = None
    core.list_namespaced_pod.return_value = SimpleNamespace(items=[object()])
    assert (
        cleanup_miner(
            batch,
            core,
            "miner-job",
            "miner-svc",
            "spotcheck",
            spotcheck_id="sc1",
            wait_for_pod_termination_s=0,
        )
        is False
    )


@pytest.mark.asyncio
async def test_network_policy_is_retained_when_miner_cleanup_unconfirmed(monkeypatch):
    from unittest.mock import MagicMock

    net_api = MagicMock()
    core_api = MagicMock()
    core_api.networking_api = net_api
    batch_api = MagicMock()

    monkeypatch.setattr(orchestrator, "create_miner_job", MagicMock())
    monkeypatch.setattr(orchestrator, "create_miner_service", MagicMock())
    monkeypatch.setattr(orchestrator, "wait_for_miner_ready", MagicMock(return_value=False))
    monkeypatch.setattr(orchestrator, "_is_image_pull_failure", MagicMock(return_value=False))
    monkeypatch.setattr(orchestrator, "_is_pod_unschedulable", MagicMock(return_value=False))
    monkeypatch.setattr(orchestrator, "cleanup_miner", MagicMock(return_value=False))

    target = {
        "miner_hotkey": "5Miner",
        "challenge_id": "c-netpol",
        "image_repo": "ghcr.io/example/miner",
        "image_tag": "v1",
        "image_digest": "sha256:" + "d" * 64,
        "video_url": "https://scoredata.me/v.mp4",
        "original_score": 0.5,
    }
    await orchestrator._attempt_spotcheck(
        _spotcheck_config(enable_network_policy=True),
        batch_api,
        core_api,
        target,
        "[]",
    )

    net_api.create_namespaced_network_policy.assert_called_once()
    net_api.delete_namespaced_network_policy.assert_not_called()


def test_validate_signing_secret_rejects_unusable_seeds_and_accepts_valid():
    import base64
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    cfg = _spotcheck_config(disable_miner_auth=False, signing_secret_name="signer-secret")
    core_api = MagicMock()

    def _b64(text: str) -> str:
        return base64.b64encode(text.encode("utf-8")).decode("ascii")

    # Whitespace-only seed
    core_api.read_namespaced_secret.return_value = SimpleNamespace(
        data={"seed": _b64("   \n\t  ")}, string_data=None
    )
    assert orchestrator._validate_signing_secret(core_api, cfg) is False

    # Invalid base64
    core_api.read_namespaced_secret.return_value = SimpleNamespace(
        data={"seed": "!!!not-base64!!!"}, string_data=None
    )
    assert orchestrator._validate_signing_secret(core_api, cfg) is False

    # Malformed hex seed (cannot construct Keypair)
    core_api.read_namespaced_secret.return_value = SimpleNamespace(
        data={"seed": _b64("0xdeadbeef")}, string_data=None
    )
    assert orchestrator._validate_signing_secret(core_api, cfg) is False

    # Valid 32-byte hex seed
    valid_seed = "0x" + "11" * 32
    core_api.read_namespaced_secret.return_value = SimpleNamespace(
        data={"seed": _b64(valid_seed)}, string_data=None
    )
    assert orchestrator._validate_signing_secret(core_api, cfg) is True


def test_runner_main_reports_infrastructure_failure_on_bad_signing_seed(monkeypatch, capsys):
    import json

    from scorevision.spotcheck.runner import main as runner_main

    secret_marker = "0xbad_secret_seed_value_do_not_leak"
    monkeypatch.setenv("CHALLENGE_ID", "ch-seed")
    monkeypatch.setenv("MINER_HOTKEY", "5HonestMiner")
    monkeypatch.setenv("VIDEO_URL", "http://video-proxy/v.mp4")
    monkeypatch.setenv("GROUND_TRUTH_JSON", "[]")
    monkeypatch.setenv("ORIGINAL_SCORE", "0.5")
    monkeypatch.setenv("REQUIRE_SIGNING_KEYPAIR", "true")
    monkeypatch.setenv("SPOTCHECK_SIGNING_SEED", secret_marker)

    with pytest.raises(SystemExit) as exc_info:
        runner_main.main()
    assert exc_info.value.code == 1
    out = capsys.readouterr().out
    assert secret_marker not in out
    parsed = json.loads(out.strip().splitlines()[-1])
    assert parsed["status"] == "FAIL"
    assert parsed["reason"] == "infrastructure_failure"

    # Whitespace-only seed with REQUIRE_SIGNING_KEYPAIR=true also emits infrastructure_failure.
    monkeypatch.setenv("SPOTCHECK_SIGNING_SEED", "   ")
    with pytest.raises(SystemExit) as exc_info2:
        runner_main.main()
    assert exc_info2.value.code == 1
    parsed2 = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert parsed2["reason"] == "infrastructure_failure"
