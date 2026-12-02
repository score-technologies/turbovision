import asyncio
import sys
import time

import httpx

from scorevision.utils.schemas import ChallengeRequest, ChallengeResponse

READINESS_TIMEOUT_S = 300
READINESS_POLL_S = 3
LARGE_RESPONSE_BYTES = 1_000_000


class ResponseTooLargeError(Exception):
    pass


async def _post_with_size_limit(
    client: httpx.AsyncClient,
    url: str,
    payload: dict,
    headers: dict[str, str],
) -> httpx.Response:
    async with client.stream("POST", url, json=payload, headers=headers) as response:
        content_length = response.headers.get("content-length")
        if content_length is not None:
            try:
                declared_bytes = int(content_length)
            except ValueError:
                declared_bytes = None
            if declared_bytes is not None and declared_bytes > LARGE_RESPONSE_BYTES:
                raise ResponseTooLargeError

        body = bytearray()
        async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
            if len(body) + len(chunk) > LARGE_RESPONSE_BYTES:
                raise ResponseTooLargeError
            body.extend(chunk)

        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            content=bytes(body),
            request=response.request,
        )


async def wait_for_ready(miner_url: str) -> bool:
    deadline = time.monotonic() + READINESS_TIMEOUT_S
    while time.monotonic() < deadline:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                response = await client.get(f"{miner_url}/docs")
                if response.status_code == 200:
                    return True
        except Exception:
            pass
        await asyncio.sleep(READINESS_POLL_S)
    return False


async def send_challenge(
    challenge_id: str,
    video_url: str,
    timeout_s: float,
    miner_url: str,
    miner_hotkey: str = "",
) -> tuple[ChallengeResponse | None, float, bool]:
    request = ChallengeRequest(challenge_id=challenge_id, video_url=video_url)
    start = time.perf_counter()

    headers = {}
    if miner_hotkey:
        headers["X-Miner-Hotkey"] = miner_hotkey

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout=timeout_s)
        ) as client:
            response = await asyncio.wait_for(
                _post_with_size_limit(
                    client,
                    f"{miner_url}/challenge",
                    request.model_dump(),
                    headers,
                ),
                timeout=timeout_s,
            )
            elapsed = time.perf_counter() - start
            response.raise_for_status()
            return ChallengeResponse(**response.json()), elapsed, False

    except (asyncio.TimeoutError, httpx.TimeoutException):
        return None, time.perf_counter() - start, True

    except ResponseTooLargeError:
        print(
            f"Challenge error: response exceeded {LARGE_RESPONSE_BYTES} bytes",
            file=sys.stderr,
            flush=True,
        )
        return None, time.perf_counter() - start, False

    except Exception as e:
        print(f"Challenge error: {e}", file=sys.stderr, flush=True)
        return None, time.perf_counter() - start, False
