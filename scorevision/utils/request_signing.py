import hashlib
import secrets
import time


def build_signed_headers(
    keypair,
    payload_bytes: bytes = b"",
    miner_hotkey: str | None = None,
) -> dict[str, str]:
    nonce = str(int(time.time() * 1e9))
    payload_hash = hashlib.blake2b(payload_bytes, digest_size=32).hexdigest()
    message = f"{nonce}{payload_hash}"
    signature = f"0x{keypair.sign(message.encode('utf-8')).hex()}"

    headers = {
        "X-Validator-Hotkey": keypair.ss58_address,
        "Validator-Hotkey": keypair.ss58_address,
        "X-Nonce": nonce,
        "Nonce": nonce,
        "X-Signature": signature,
        "Signature": signature,
    }

    if miner_hotkey:
        headers["X-Miner-Hotkey"] = miner_hotkey
        headers["Miner-Hotkey"] = miner_hotkey

    return headers


def build_fiber_signed_headers(
    keypair,
    payload_bytes: bytes,
    miner_hotkey: str,
) -> dict[str, str]:
    """Build Fiber-compatible signed headers matching `private_track.security.verify_request`."""
    if not miner_hotkey:
        raise ValueError("miner_hotkey is required for Fiber request signing")

    nonce = f"{time.time_ns()}_{secrets.token_hex(4)}"
    payload_hash = hashlib.sha256(payload_bytes).hexdigest()
    message = f"{nonce}:{miner_hotkey}:{payload_hash}"
    signature = f"0x{keypair.sign(message.encode('utf-8')).hex()}"

    return {
        "X-Validator-Hotkey": keypair.ss58_address,
        "Validator-Hotkey": keypair.ss58_address,
        "X-Miner-Hotkey": miner_hotkey,
        "Miner-Hotkey": miner_hotkey,
        "X-Nonce": nonce,
        "Nonce": nonce,
        "X-Signature": signature,
        "Signature": signature,
    }
