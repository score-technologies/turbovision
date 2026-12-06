#!/usr/bin/env python3
"""Replay real miner repos through the compliance sandbox, before and after a change.

Answers one question before deploying a change to security.py: does any miner that
ran fine in the compliance loop stop running? Each repo is run twice on the same
frames, once with the baseline security module (HEAD by default) and once with the
working-tree one, and the two outcomes are compared.

Run it where the compliance loop runs (Linux, the checker image, root so the worker
drops to nobody), not on a laptop: onnxruntime, the privilege drop and the network
namespace behave differently elsewhere.

    # miners of the last compliance run (reads the checker R2 bucket from .env)
    python scripts/check_security_regression.py --latest-run

    # miners of the latest public winners snapshot (no credentials needed)
    python scripts/check_security_regression.py --winners

    # a given run, a saved run payload, or explicit repos
    python scripts/check_security_regression.py --run-key <prefix>/runs/009647000.json
    python scripts/check_security_regression.py --targets-file run.json
    python scripts/check_security_regression.py --repo org/model@<revision> --repo ...

    # scan only (seconds per miner, runs no miner code)
    python scripts/check_security_regression.py --latest-run --scan-only

In the Docker image there is no git: extract the baseline first and pass it, e.g.
    git show HEAD:scorevision/validator/audit/open_source/security.py > scripts/_security_baseline.py
    ... --baseline scripts/_security_baseline.py

Exit code is 1 when at least one repo regresses (ok before, not ok after).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import importlib
import json
import logging
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SECURITY_REL = "scorevision/validator/audit/open_source/security.py"
BASELINE_MODULE = "sv_security_baseline"


@dataclass
class Outcome:
    ok: bool
    error: str | None = None
    raw_error: str | None = None
    predictions: Any = None


@dataclass
class Row:
    label: str
    model: str
    revision: str
    status_in_run: str | None = None
    before: Outcome | None = None
    after: Outcome | None = None
    notes: list[str] = field(default_factory=list)


class _RawErrorCapture(logging.Handler):
    """The sandbox now redacts worker errors; keep the raw text for diagnosis."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "raw_err=" in msg:
            self.messages.append(msg.split("raw_err=", 1)[1])


def _load_baseline(path: str | None) -> Any | None:
    if path:
        source = Path(path).read_text(encoding="utf-8")
    else:
        try:
            source = subprocess.run(
                ["git", "-C", str(ROOT), "show", f"HEAD:{SECURITY_REL}"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            print("[warn] no baseline (git unavailable, no --baseline): running the new code only")
            return None
    # Written as an importable module so spawn workers can import it by name.
    tmp = Path(tempfile.mkdtemp(prefix="sv-baseline-"))
    (tmp / f"{BASELINE_MODULE}.py").write_text(source, encoding="utf-8")
    sys.path.insert(0, str(tmp))
    return importlib.import_module(BASELINE_MODULE)


def _frames(image: str | None, count: int) -> list[dict[str, Any]]:
    if image:
        img = cv2.imread(image, cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"cannot read image {image}")
    else:
        img = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise SystemExit("cannot encode frame")
    data = base64.b64encode(buf.tobytes()).decode()
    return [{"frame_id": i, "data": data} for i in range(count)]


async def _targets_from_r2(run_key: str | None) -> list[dict[str, Any]]:
    from scorevision.validator.audit.open_source import compliance as comp

    key = run_key or await comp._load_last_run_key_from_runs_index()
    if not key:
        raise SystemExit("no compliance run found in the checker R2 index")
    payload = await comp._get_json(key)
    if not isinstance(payload, dict):
        raise SystemExit(f"cannot read run {key}")
    print(f"[info] using compliance run {key}")
    return list(payload.get("results") or [])


async def _targets_from_winners() -> list[dict[str, Any]]:
    """Same source and resolution as the compliance loop, read only.

    The snapshot names hotkeys; model and revision come from their on-chain
    commitments, exactly as the loop resolves them.
    """
    from scorevision.utils.settings import get_settings
    from scorevision.validator.audit.open_source import compliance as comp

    netuid = get_settings().SCOREVISION_NETUID
    block, snapshot = await comp._load_latest_winners_snapshot()
    targets = comp._targets_from_winners(snapshot)
    commits, hotkey_to_uid = await comp._fetch_commitment_context(netuid)
    try:
        recovered = await comp._recover_target_commitments(targets, commits, netuid=netuid)
    except Exception as e:
        print(f"[warn] commitment recovery unavailable: {e}")
        recovered = {}
    resolved: list[dict[str, Any]] = []
    skipped = 0
    for t in targets:
        r = await comp._resolve_target_commit(t, commits, hotkey_to_uid, recovered)
        if not r or r.get("skip_reason") or not r.get("model"):
            skipped += 1
            continue
        resolved.append(r)
    print(f"[info] winners snapshot block={block}: {len(targets)} target(s), {len(resolved)} resolved, {skipped} skipped")
    return resolved


def _targets(args) -> list[Row]:
    raw: list[dict[str, Any]] = []
    if args.repo:
        for spec in args.repo:
            model, _, revision = spec.partition("@")
            raw.append({"model": model, "revision": revision or "main"})
    elif args.targets_file:
        data = json.loads(Path(args.targets_file).read_text())
        raw = list(data.get("results") or []) if isinstance(data, dict) else list(data)
    elif args.winners:
        raw = asyncio.run(_targets_from_winners())
    else:
        raw = asyncio.run(_targets_from_r2(args.run_key))

    rows: list[Row] = []
    seen: set[tuple[str, str]] = set()
    for t in raw:
        model, revision = str(t.get("model") or ""), str(t.get("revision") or "")
        if not model or (model, revision) in seen:
            continue
        seen.add((model, revision))
        label = str(t.get("hotkey") or "")[:8] or model
        rows.append(Row(label, model, revision, t.get("status")))
    return rows


def _scan(mod: Any, model: str, revision: str, max_bytes: int) -> Outcome:
    """What _prepare_repo does, without starting a worker: download and vet."""
    try:
        repo = Path(mod.snapshot_download(model, revision=revision, token=mod._hf_token()))
        mod._validate_repo_artifacts(repo, max_repo_bytes=max_bytes)
        if hasattr(mod, "_scan_repo_python"):
            mod._scan_repo_python(repo)
        else:
            mod._scan_miner_ast(repo / "miner.py")
        return Outcome(True)
    except Exception as e:
        return Outcome(False, f"{type(e).__name__}:{e}")


def _run(mod: Any, model: str, revision: str, frames, max_bytes: int, timeout: int) -> Outcome:
    capture = _RawErrorCapture()
    log = logging.getLogger("scorevision.security")
    log.addHandler(capture)
    try:
        out = mod.run_local_inference_from_hf(
            model_repo=model,
            revision=revision,
            payload_frames=frames,
            max_repo_bytes=max_bytes,
            wall_timeout_seconds=timeout,
        )
    finally:
        log.removeHandler(capture)
    raw = capture.messages[-1] if capture.messages else None
    return Outcome(bool(out.success), out.error, raw, out.predictions)


def _same_predictions(a: Any, b: Any) -> bool:
    def norm(x: Any) -> Any:
        if isinstance(x, float):
            return round(x, 3)
        if isinstance(x, dict):
            return {k: norm(v) for k, v in sorted(x.items())}
        if isinstance(x, list):
            return [norm(v) for v in x]
        return x

    return json.dumps(norm(a), sort_keys=True) == json.dumps(norm(b), sort_keys=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--latest-run", action="store_true", help="miners of the last compliance run in R2")
    src.add_argument("--winners", action="store_true", help="miners of the latest public winners snapshot")
    src.add_argument("--run-key", help="R2 key of a compliance run")
    src.add_argument("--targets-file", help="saved run payload, or a list of {model, revision}")
    src.add_argument("--repo", action="append", help="org/model@revision (repeatable)")
    p.add_argument("--baseline", help="security.py to compare against (default: git HEAD)")
    p.add_argument("--scan-only", action="store_true", help="download and scan, run no miner code")
    p.add_argument("--image", help="frame to feed the miners (default: synthetic 1280x720)")
    p.add_argument("--frames", type=int, default=2)
    p.add_argument("--timeout", type=int, default=90, help="worker wall timeout, seconds")
    p.add_argument("--max-repo-mb", type=int, default=None)
    args = p.parse_args()

    logging.basicConfig(level=logging.ERROR)
    from scorevision.utils.settings import get_settings
    from scorevision.validator.audit.open_source import security as new

    if args.max_repo_mb is not None:
        max_bytes = args.max_repo_mb * 1024 * 1024
    else:
        max_bytes = int(getattr(get_settings(), "CHECKER_MAX_MODEL_BYTES", 30 * 1024 * 1024))
    old = _load_baseline(args.baseline)
    rows = _targets(args)
    if not rows:
        print("no repo to check")
        return 0
    frames = None if args.scan_only else _frames(args.image, args.frames)

    for i, row in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {row.model}@{row.revision[:12]} ...", flush=True)
        if args.scan_only:
            row.after = _scan(new, row.model, row.revision, max_bytes)
            if old is not None:
                row.before = _scan(old, row.model, row.revision, max_bytes)
        else:
            row.after = _run(new, row.model, row.revision, frames, max_bytes, args.timeout)
            if old is not None:
                row.before = _run(old, row.model, row.revision, frames, max_bytes, args.timeout)
        if row.before and row.after and row.before.ok and row.after.ok and not args.scan_only:
            if not _same_predictions(row.before.predictions, row.after.predictions):
                row.notes.append("predictions differ")

    regressions = [r for r in rows if r.after and not r.after.ok and (r.before is None or r.before.ok)]
    print()
    w = max(10, *(len(r.label) for r in rows))
    print(f"{'miner':<{w}} {'run status':<16} {'before':<7} {'after':<7} detail")
    for r in rows:
        before = "-" if r.before is None else ("ok" if r.before.ok else "FAIL")
        after = "ok" if r.after and r.after.ok else "FAIL"
        flag = "  <-- REGRESSION" if r in regressions and r.before is not None else ""
        detail = "; ".join(r.notes)
        if r.after and not r.after.ok:
            detail = (r.after.raw_error or r.after.error or "")[:160]
        print(f"{r.label:<{w}} {str(r.status_in_run or '-'):<16} {before:<7} {after:<7} {detail}{flag}")

    print()
    if old is None:
        print(f"{len(regressions)} repo(s) fail with the new code (no baseline to compare)")
    else:
        print(f"{len(regressions)} regression(s) out of {len(rows)} repo(s)")
    return 1 if regressions and old is not None else 0


if __name__ == "__main__":
    sys.exit(main())
