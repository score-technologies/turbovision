import asyncio
import sys
import time

import httpx

from scorevision.utils.request_signing import build_fiber_signed_headers
from scorevision.utils.schemas import ChallengeRequest, ChallengeResponse

READINESS_TIMEOUT_S = 300
READINESS_POLL_S = 3
LARGE_RESPONSE_BYTES = 1_000_000
AUTH_REJECTED_STATUS_CODES = frozenset({401, 403, 422})


class ResponseTooLargeError(Exception):
    pass


class MinerAuthRejectedError(Exception):
    def __init__(self, status_code: int, detail: str = "") -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"miner rejected request auth/schema with HTTP {status_code}: {detail}")


async def _post_with_size_limit(
    client: httpx.AsyncClient,
    url: str,
    payload: dict | bytes,
    headers: dict[str, str],
) -> httpx.Response:
    request_headers = dict(headers)
    request_kwargs: dict = {"headers": request_headers}
    if isinstance(payload, (bytes, bytearray)):
        request_headers.setdefault("Content-Type", "application/json")
        request_kwargs["content"] = bytes(payload)
    else:
        request_kwargs["json"] = payload

    async with client.stream("POST", url, **request_kwargs) as response:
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
            async with httpx.AsyncClient(timeout=5, follow_redirects=False) as client:
                response = await client.get(f"{miner_url}/docs")
                if response.status_code == 200:
                    return True
        except Exception:
            pass
        await asyncio.sleep(READINESS_POLL_S)
    return False


async def send_challenge(
    challenge_id: str,
    video_url: str | None,
    timeout_s: float,
    miner_url: str,
    miner_hotkey: str = "",
    keypair=None,
    image_url: str | None = None,
) -> tuple[ChallengeResponse | None, float, bool]:
    request = ChallengeRequest(
        challenge_id=challenge_id,
        video_url=video_url,
        image_url=image_url,
    )
    excluded_fields: set[str] = set()
    if request.image_url is None:
        excluded_fields.add("image_url")
    if request.video_url is None:
        excluded_fields.add("video_url")
    payload_bytes = request.model_dump_json(exclude=excluded_fields).encode()
    start = time.perf_counter()

    if keypair is not None:
        headers = build_fiber_signed_headers(
            keypair,
            payload_bytes,
            miner_hotkey=miner_hotkey,
        )
    else:
        headers = {}
        if miner_hotkey:
            headers["X-Miner-Hotkey"] = miner_hotkey

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout=timeout_s),
            follow_redirects=False,
        ) as client:
            response = await asyncio.wait_for(
                _post_with_size_limit(
                    client,
                    f"{miner_url}/challenge",
                    payload_bytes,
                    headers,
                ),
                timeout=timeout_s,
            )
            elapsed = time.perf_counter() - start
            if response.status_code in AUTH_REJECTED_STATUS_CODES:
                raise MinerAuthRejectedError(response.status_code, response.text[:200])
            response.raise_for_status()
            return ChallengeResponse(**response.json()), elapsed, False

    except (asyncio.TimeoutError, httpx.TimeoutException):
        return None, time.perf_counter() - start, True

    except MinerAuthRejectedError:
        raise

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
