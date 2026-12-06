import json
import logging
from dataclasses import dataclass

import bittensor as bt

from scorevision.utils.bittensor_commitments import get_all_revealed_commitments
from scorevision.utils.docker_hub import is_valid_image_digest

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegisteredMiner:
    uid: int
    hotkey: str
    image_repo: str
    image_tag: str
    image_digest: str


async def fetch_registered_miners(
    netuid: int,
    network: str,
) -> dict[str, RegisteredMiner]:
    subtensor = bt.AsyncSubtensor(network=network)
    metagraph = await subtensor.metagraph(netuid)

    try:
        commitments = await get_all_revealed_commitments(subtensor, netuid)
    except Exception as e:
        logger.error("Failed to fetch commitments: %s", e)
        return {}

    miners: dict[str, RegisteredMiner] = {}

    for uid, hotkey in enumerate(metagraph.hotkeys):
        commitment = commitments.get(hotkey)
        if not commitment:
            continue

        parsed = _pick_latest_private_commitment(commitment)
        if not parsed:
            continue

        image_repo, image_tag, image_digest = parsed
        miners[hotkey] = RegisteredMiner(
            uid=uid,
            hotkey=hotkey,
            image_repo=image_repo,
            image_tag=image_tag,
            image_digest=image_digest,
        )

    logger.info("Found %d registered private track miners", len(miners))
    return miners


def _pick_latest_private_commitment(
    commitments: list[tuple[int, str]],
) -> tuple[str, str, str] | None:
    latest_block: int | None = None
    latest: tuple[str, str, str] | None = None

    for block, raw_data in commitments:
        parsed = _parse_private_commitment(raw_data)
        if parsed is None:
            continue
        try:
            block_number = int(block)
        except (TypeError, ValueError):
            continue
        if latest_block is None or block_number > latest_block:
            latest_block = block_number
            latest = parsed

    return latest


def _parse_private_commitment(raw_data: str) -> tuple[str, str, str] | None:
    try:
        obj = json.loads(raw_data)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(obj, dict):
        return None
    if obj.get("track") != "private" or obj.get("role") not in (None, "miner"):
        return None

    image_repo = str(obj.get("image_repo") or "")
    image_tag = str(obj.get("image_tag") or "")
    image_digest = str(obj.get("image_digest") or "")

    if not image_repo or not is_valid_image_digest(image_digest):
        return None

    return image_repo, image_tag, image_digest
