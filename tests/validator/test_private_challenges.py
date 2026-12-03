import pytest
from unittest.mock import patch, AsyncMock
from types import SimpleNamespace
from scorevision.validator.central.private_track.challenges import (
    get_challenge_with_ground_truth,
)
from scorevision.utils.schemas import (
    CricketDeliveryPrediction,
    FramePrediction,
    TCGGradingPrediction,
)


_FAKE_SETTINGS = SimpleNamespace(
    PRIVATE_MIN_ACTIONS_FOR_CHALLENGE=3,
    PRIVATE_GT_API_URL="https://gt.example.com",
)

_MODULE = "scorevision.validator.central.private_track.challenges"


def _patch_settings():
    return patch(f"{_MODULE}.get_settings", return_value=_FAKE_SETTINGS)


@pytest.mark.asyncio
async def test_get_challenge_returns_none_when_actions_insufficient():
    fake_chal = {"task_id": "c123", "video_url": "https://example.com/v1.mp4"}
    fake_gt = [FramePrediction(frame=25, action="pass")]

    with _patch_settings(), \
         patch(f"{_MODULE}.fetch_next_challenge", new_callable=AsyncMock, return_value=fake_chal), \
         patch(f"{_MODULE}.complete_task_assignment", new_callable=AsyncMock), \
         patch(f"{_MODULE}.fetch_ground_truth", new_callable=AsyncMock, return_value=fake_gt):

        challenge = await get_challenge_with_ground_truth(
            manifest_hash="abc123",
            element_id="elem1",
            keypair=None,
            max_retries=1,
        )

        assert challenge is None


@pytest.mark.asyncio
async def test_get_challenge_retries_on_ground_truth_fetch_error():
    fake_chal = {"task_id": "c123", "video_url": "https://example.com/v1.mp4"}
    fake_gt = [
        FramePrediction(frame=i * 25, action="pass") for i in range(5)
    ]

    fetch_gt_mock = AsyncMock(side_effect=[Exception("API down"), fake_gt])

    with _patch_settings(), \
         patch(f"{_MODULE}.fetch_next_challenge", new_callable=AsyncMock, return_value=fake_chal), \
         patch(f"{_MODULE}.complete_task_assignment", new_callable=AsyncMock), \
         patch(f"{_MODULE}.fetch_ground_truth", fetch_gt_mock):

        challenge = await get_challenge_with_ground_truth(
            manifest_hash="abc123",
            element_id="elem1",
            keypair=None,
            max_retries=2,
        )

        assert challenge is not None
        assert challenge.challenge_id == "c123"
        assert fetch_gt_mock.call_count == 2


@pytest.mark.asyncio
async def test_get_challenge_accepts_payload_frames_without_video_url():
    fake_chal = {
        "task_id": "c123",
        "payload": {
            "frames": [
                {"frame_id": 0, "url": "https://example.com/f0.jpg"},
                {"frame_id": 1, "url": "https://example.com/f1.jpg"},
            ]
        },
    }
    fake_gt = [FramePrediction(frame=i * 25, action="pass") for i in range(5)]

    with _patch_settings(), \
         patch(f"{_MODULE}.fetch_next_challenge", new_callable=AsyncMock, return_value=fake_chal), \
         patch(f"{_MODULE}.complete_task_assignment", new_callable=AsyncMock), \
         patch(f"{_MODULE}.fetch_ground_truth", new_callable=AsyncMock, return_value=fake_gt):
        challenge = await get_challenge_with_ground_truth(
            manifest_hash="abc123",
            element_id="elem1",
            keypair=None,
            max_retries=1,
        )

    assert challenge is not None
    assert challenge.challenge_id == "c123"
    assert challenge.video_url is None
    assert challenge.payload_frames is not None
    assert len(challenge.payload_frames) == 1
    assert challenge.payload_frames[0].frame_id == 1


@pytest.mark.asyncio
async def test_get_challenge_accepts_single_cricket_ground_truth():
    fake_chal = {"task_id": "c123", "video_url": "https://example.com/v1.mp4"}
    cricket_gt = CricketDeliveryPrediction(kph=126.8, bounce_x=8.0, stump_y=0.01, deviation=1.1)

    with _patch_settings(), \
         patch(f"{_MODULE}.fetch_next_challenge", new_callable=AsyncMock, return_value=fake_chal), \
         patch(f"{_MODULE}.complete_task_assignment", new_callable=AsyncMock), \
         patch(f"{_MODULE}.fetch_ground_truth", new_callable=AsyncMock, return_value=cricket_gt):
        challenge = await get_challenge_with_ground_truth(
            manifest_hash="abc123",
            element_id="elem1",
            keypair=None,
            groundtruth_type="cricket_delivery",
            max_retries=1,
        )

    assert challenge is not None
    assert challenge.groundtruth_type == "cricket_delivery"


@pytest.mark.asyncio
async def test_get_challenge_accepts_tcg_image_and_ground_truth():
    fake_chal = {
        "task_id": "76738",
        "payload": {"image_url": "https://example.com/card.png"},
    }
    tcg_gt = TCGGradingPrediction(
        Header={"card_grade": 6.0},
        Grading_Features={
            "subgrade_surface": 5.0,
            "subgrade_centering": 10.0,
            "subgrade_edges": 9.0,
            "subgrade_corners": 9.0,
        },
    )

    with _patch_settings(), \
         patch(f"{_MODULE}.fetch_next_challenge", new_callable=AsyncMock, return_value=fake_chal), \
         patch(f"{_MODULE}.complete_task_assignment", new_callable=AsyncMock), \
         patch(f"{_MODULE}.fetch_ground_truth", new_callable=AsyncMock, return_value=tcg_gt):
        challenge = await get_challenge_with_ground_truth(
            manifest_hash="abc123",
            element_id="manako/TCGGrading",
            keypair=None,
            groundtruth_type="tcg_grading",
            max_retries=1,
        )

    assert challenge is not None
    assert challenge.image_url == "https://example.com/card.png"
    assert challenge.groundtruth_type == "tcg_grading"


_WARMUP_SETTINGS = SimpleNamespace(
    PRIVATE_MIN_ACTIONS_FOR_CHALLENGE=3,
    PRIVATE_GT_API_URL="https://gt.example.com",
    PRIVATE_CLIP_WARMUP_TIMEOUT_S=5.0,
)


@pytest.mark.asyncio
async def test_get_challenge_skips_clip_that_fails_warm_up():
    bad = {"task_id": "c1", "video_url": "https://example.com/bad.mp4"}
    good = {"task_id": "c2", "video_url": "https://example.com/good.mp4"}
    fake_gt = [FramePrediction(frame=i * 25, action="pass") for i in range(5)]
    warm_up = AsyncMock(side_effect=[False, True])
    complete = AsyncMock()

    with patch(f"{_MODULE}.get_settings", return_value=_WARMUP_SETTINGS), \
         patch(f"{_MODULE}.fetch_next_challenge", new_callable=AsyncMock, side_effect=[bad, good]), \
         patch(f"{_MODULE}.warm_up_clip", warm_up), \
         patch(f"{_MODULE}.complete_task_assignment", complete), \
         patch(f"{_MODULE}.fetch_ground_truth", new_callable=AsyncMock, return_value=fake_gt):
        challenge = await get_challenge_with_ground_truth(
            manifest_hash="abc123", element_id="elem1", keypair=None, max_retries=2,
        )

    assert challenge is not None
    assert challenge.challenge_id == "c2"
    assert [c.args[0] for c in warm_up.call_args_list] == [bad["video_url"], good["video_url"]]
    # the rejected clip's task is never claimed
    assert complete.call_count == 1
    assert complete.call_args.kwargs["challenge_id"] == "c2"


@pytest.mark.asyncio
async def test_get_challenge_returns_none_when_every_clip_fails_warm_up():
    chal = {"task_id": "c1", "video_url": "https://example.com/bad.mp4"}
    complete = AsyncMock()

    with patch(f"{_MODULE}.get_settings", return_value=_WARMUP_SETTINGS), \
         patch(f"{_MODULE}.fetch_next_challenge", new_callable=AsyncMock, return_value=chal), \
         patch(f"{_MODULE}.warm_up_clip", new_callable=AsyncMock, return_value=False), \
         patch(f"{_MODULE}.complete_task_assignment", complete):
        challenge = await get_challenge_with_ground_truth(
            manifest_hash="abc123", element_id="elem1", keypair=None, max_retries=3,
        )

    assert challenge is None
    complete.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result, expected_ok",
    [((100, 100), True), ((40, 100), False), ((0, None), False), ((100, None), True)],
)
async def test_warm_up_clip_checks_full_size(result, expected_ok):
    from scorevision.validator.central.private_track.challenges import warm_up_clip

    with patch(f"{_MODULE}._download_clip", new_callable=AsyncMock, return_value=result):
        assert await warm_up_clip("https://example.com/v.mp4", 5.0) is expected_ok


@pytest.mark.asyncio
async def test_warm_up_clip_fails_on_stalled_download():
    import asyncio
    from scorevision.validator.central.private_track.challenges import warm_up_clip

    async def stall(_url):
        await asyncio.sleep(10)

    with patch(f"{_MODULE}._download_clip", side_effect=stall):
        assert await warm_up_clip("https://example.com/v.mp4", 0.1) is False
