import json
import logging
from dataclasses import dataclass

import bittensor as bt

from scorevision.utils.bittensor_commitments import get_all_revealed_commitments
from scorevision.utils.docker_hub import is_valid_image_digest, is_valid_image_repo

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RegisteredMiner:
    uid: int
    hotkey: str
    image_repo: str
    image_tag: str
    image_digest: str = ""


def _has_challenge_axon(axon) -> bool:
    return bool(axon and getattr(axon, "ip", None) and getattr(axon, "port", None))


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

    block_at_registration = getattr(metagraph, "block_at_registration", None)
    axons = getattr(metagraph, "axons", None)
    miners: dict[str, RegisteredMiner] = {}

    for uid, hotkey in enumerate(metagraph.hotkeys):
        if axons is not None and uid < len(axons) and not _has_challenge_axon(axons[uid]):
            continue

        commitment = commitments.get(hotkey)
        if not commitment:
            continue

        reg_block: int | None = None
        if block_at_registration is not None and uid < len(block_at_registration):
            reg_block = int(block_at_registration[uid])

        best_block: int | None = None
        best_parsed: tuple[str, str, str] | None = None
        for block, raw_data in commitment:
            try:
                block_i = int(block)
            except (TypeError, ValueError):
                continue

            if reg_block is not None and block_i < reg_block:
                continue

            parsed = _parse_private_commitment(raw_data)
            if not parsed:
                continue

            if best_block is None or block_i > best_block:
                best_block = block_i
                best_parsed = parsed

        if not best_parsed:
            continue

        image_repo, image_tag, image_digest = best_parsed
        miners[hotkey] = RegisteredMiner(
            uid=uid,
            hotkey=hotkey,
            image_repo=image_repo,
            image_tag=image_tag,
            image_digest=image_digest,
        )

    logger.info("Found %d registered private track miners", len(miners))
    return miners


def _parse_private_commitment(raw_data: str) -> tuple[str, str, str] | None:
    try:
        obj = json.loads(raw_data)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(obj, dict):
        return None

    if obj.get("track") != "private":
        return None
    if obj.get("role") not in (None, "miner"):
        return None

    image_repo = str(obj.get("image_repo") or "").strip()
    image_tag = str(obj.get("image_tag") or "").strip()
    image_digest = str(obj.get("image_digest") or "").strip()

    if not is_valid_image_repo(image_repo) or not is_valid_image_digest(image_digest):
        return None

    return image_repo, image_tag, image_digest
