import json
import logging
import re
from dataclasses import dataclass

import bittensor as bt

from scorevision.utils.bittensor_commitments import get_all_revealed_commitments
from scorevision.utils.docker_hub import is_valid_image_digest

_VALID_PRIVATE_IMAGE_REPO_RE = re.compile(
    r"^(?:ghcr\.io/)?[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,38})"
    r"(?:/[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?)+$"
)
from scorevision.utils.inactive_miners import (
    InactiveMinerTuple,
    fetch_inactive_miner_tuples,
    is_inactive_miner_tuple,
)
from scorevision.utils.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class RegisteredMiner:
    uid: int
    hotkey: str
    ip: str
    port: int
    image_repo: str
    image_tag: str
    image_digest: str
    commit_block: int


def _pick_latest_private_commit_for_element(
    commitments: list[tuple[int, str]],
    wanted_element_id: str | None,
) -> tuple[int | None, dict | None]:
    wanted = str(wanted_element_id).strip() if wanted_element_id is not None else None
    best_block: int | None = None
    best_obj: dict | None = None

    for block, data in commitments:
        try:
            block_i = int(block)
        except Exception:
            continue

        try:
            obj = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            continue

        if obj.get("track") != "private":
            continue
        if obj.get("role") not in (None, "miner"):
            continue

        committed_element_id = obj.get("element_id")
        committed_element_id = (
            str(committed_element_id).strip()
            if committed_element_id is not None
            else None
        )
        if wanted is not None and committed_element_id != wanted:
            continue

        if best_block is None or block_i > best_block:
            best_block = block_i
            best_obj = obj

    return best_block, best_obj


def _pick_earliest_private_commit_block_for_element(
    commitments: list[tuple[int, str]],
    wanted_element_id: str | None,
    *,
    min_block: int,
    hotkey: str,
    inactive_miner_tuples: set[InactiveMinerTuple] | None = None,
) -> int | None:
    wanted = str(wanted_element_id).strip() if wanted_element_id is not None else None
    earliest_block: int | None = None

    for block, data in commitments:
        try:
            block_i = int(block)
        except Exception:
            continue
        if block_i < min_block:
            continue
        try:
            obj = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("track") != "private":
            continue
        if obj.get("role") not in (None, "miner"):
            continue
        committed_element_id = obj.get("element_id")
        committed_element_id = (
            str(committed_element_id).strip()
            if committed_element_id is not None
            else None
        )
        if wanted is not None and committed_element_id != wanted:
            continue
        image_repo = str(obj.get("image_repo") or "").strip()
        if not image_repo or ".." in image_repo or not _VALID_PRIVATE_IMAGE_REPO_RE.fullmatch(image_repo):
            continue
        if not is_valid_image_digest(obj.get("image_digest")):
            continue
        if is_inactive_miner_tuple(
            inactive_miner_tuples,
            hotkey=hotkey,
            element_id=wanted,
            commit_block=block_i,
        ):
            continue
        if earliest_block is None or block_i < earliest_block:
            earliest_block = block_i

    return earliest_block


def _has_challenge_axon(axon) -> bool:
    return bool(axon.ip and axon.port)


async def get_valid_private_commitments(
    subtensor: bt.AsyncSubtensor,
    metagraph,
    blacklist: set[str],
    element_id: str | None = None,
    inactive_miner_tuples: set[InactiveMinerTuple] | None = None,
    out_first_commit_blocks: dict[str, int] | None = None,
) -> dict[str, tuple[int, dict]]:
    settings = get_settings()
    netuid = settings.SCOREVISION_NETUID

    if inactive_miner_tuples is None and element_id is not None:
        inactive_miner_tuples = await fetch_inactive_miner_tuples()

    try:
        commits = await get_all_revealed_commitments(subtensor, netuid)
    except Exception as e:
        logger.error("Failed to fetch commitments: %s", e)
        return {}

    valid: dict[str, tuple[int, dict]] = {}
    for uid, hotkey in enumerate(metagraph.hotkeys):
        if hotkey in blacklist:
            continue

        commitment = commits.get(hotkey)
        if not commitment:
            continue

        block, obj = _pick_latest_private_commit_for_element(commitment, element_id)
        if obj is None or block is None:
            continue
        image_digest = str(obj.get("image_digest") or "")
        if not is_valid_image_digest(image_digest):
            logger.info(
                "Private registry ignored hotkey=%s element_id=%s: "
                "invalid image digest",
                hotkey,
                element_id,
            )
            continue
        reg_block = int(metagraph.block_at_registration[uid])
        if block < reg_block:
            logger.info(
                "Private registry ignored hotkey=%s element_id=%s: commitment predates registration",
                hotkey,
                element_id,
            )
            continue
        if is_inactive_miner_tuple(
            inactive_miner_tuples,
            hotkey=hotkey,
            element_id=element_id,
            commit_block=block,
        ):
            logger.info(
                "Private registry ignored hotkey=%s element_id=%s commit_block=%s: inactive miner tuple",
                hotkey,
                element_id,
                block,
            )
            continue

        valid[hotkey] = (block, obj)
        if out_first_commit_blocks is not None:
            earliest_blk = _pick_earliest_private_commit_block_for_element(
                commitment,
                element_id,
                min_block=reg_block,
                hotkey=hotkey,
                inactive_miner_tuples=inactive_miner_tuples,
            )
            out_first_commit_blocks[hotkey] = (
                int(earliest_blk) if earliest_blk is not None else int(block)
            )

    return valid


async def get_registered_miners(
    subtensor: bt.AsyncSubtensor,
    metagraph,
    blacklist: set[str],
    element_id: str | None = None,
    inactive_miner_tuples: set[InactiveMinerTuple] | None = None,
) -> list[RegisteredMiner]:
    valid_commitments = await get_valid_private_commitments(
        subtensor,
        metagraph,
        blacklist,
        element_id=element_id,
        inactive_miner_tuples=inactive_miner_tuples,
    )
    miners = []
    for uid, hotkey in enumerate(metagraph.hotkeys):
        commitment = valid_commitments.get(hotkey)
        if commitment is None:
            continue
        axon = metagraph.axons[uid]
        if not _has_challenge_axon(axon):
            continue
        block, obj = commitment
        image_repo = str(obj.get("image_repo") or "")
        image_tag = str(obj.get("image_tag") or "")
        image_digest = str(obj.get("image_digest") or "")

        miners.append(
            RegisteredMiner(
                uid=uid,
                hotkey=hotkey,
                ip=axon.ip,
                port=int(axon.port),
                image_repo=image_repo,
                image_tag=image_tag,
                image_digest=image_digest,
                commit_block=int(block),
            )
        )

    logger.info("Found %d registered private track miners", len(miners))
    return miners
