from __future__ import annotations

import ast
import builtins
import importlib
import importlib.util
import inspect
import logging
import multiprocessing as mp
import os
import pwd
import re
import resource
import shutil
import sys
import tempfile
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from json import dumps, loads
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen
from typing import Any

from cv2 import IMREAD_COLOR, imdecode
from huggingface_hub import snapshot_download
from numpy import frombuffer, uint8

from scorevision.utils.secret_env import scrub_secret_env, secret_env_names


logger = logging.getLogger("scorevision.security")


DISALLOWED_IMPORT_ROOTS = {
    "socket",
    "subprocess",
    "ctypes",
    "multiprocessing",
    "requests",
    "urllib",
    "http",
    "ftplib",
    "telnetlib",
    "paramiko",
    # Ways to run code the scan never sees: load a module by hand, from bytes,
    # or from a zip disguised as an allowed artifact.
    "importlib",
    "marshal",
    "zipimport",
    "builtins",
    "_socket",
    "asyncio",
    "ssl",
}
DISALLOWED_CALL_NAMES = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
}
DISALLOWED_ATTR_CALLS = {
    ("os", "system"),
    ("os", "popen"),
    ("os", "remove"),
    ("os", "unlink"),
    ("os", "rmdir"),
    ("os", "removedirs"),
    ("subprocess", "Popen"),
    ("subprocess", "run"),
    ("subprocess", "call"),
    ("subprocess", "check_output"),
}
ALLOWED_SUFFIXES = {
    ".onnx",
    ".py",
    ".json",
    ".txt",
    ".md",
    ".yml",
    ".yaml",
    ".labels",
    ".csv",
}
MAX_MINER_PY_BYTES = 1024 * 1024
MAX_REPO_PY_BYTES = 4 * 1024 * 1024
# A repo ships exactly one model, and everything that is not that .onnx must fit
# in this budget. Without the cap a second model could ride along as base64 in a
# .py, .json, .txt or suffix-less file and be loaded from bytes. Code, configs and
# licences of real miners stay well under it.
MAX_NON_ONNX_BYTES = 256 * 1024
DISALLOWED_BINARY_SUFFIXES = {
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
}


@dataclass
class LocalRunResult:
    success: bool
    predictions: dict[str, Any] | None
    latency_ms: float
    error: str | None = None
    memory_mb_peak: float | None = None


def _load_miner_from_hf_repo(
    *,
    path_hf_repo: Path,
    filename: str = "miner.py",
    classname: str = "Miner",
):
    module_path = Path(path_hf_repo) / filename
    if not module_path.exists():
        raise ValueError(f"missing_miner_file:{module_path}")

    spec = importlib.util.spec_from_file_location("scorevision_hf_miner", module_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"invalid_miner_spec:{module_path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cls = getattr(mod, classname, None)
    if cls is None:
        raise ValueError(f"missing_miner_class:{classname}")

    try:
        return cls(path_hf_repo=path_hf_repo)
    except TypeError:
        try:
            return cls(path_hf_repo=str(path_hf_repo))
        except TypeError:
            return cls()


def _hf_token() -> str | None:
    """Read the HF token from settings, not from the environment.

    The environment is scrubbed before any miner code runs, so the token has to
    travel in memory and be handed to snapshot_download explicitly.
    """
    try:
        from scorevision.utils.settings import get_settings

        token = get_settings().HUGGINGFACE_API_KEY.get_secret_value().strip()
    except Exception:
        token = ""
    return token or None


def _symlink_root(repo_path: Path) -> Path:
    """Where symlinks in a snapshot are allowed to point.

    huggingface_hub materialises files as symlinks into its own blob store, one
    level above the snapshot, so that directory is legitimate. Anything else is a
    link out of the repo and we refuse to even stat it.
    """
    resolved = repo_path.resolve()
    for parent in resolved.parents:
        if parent.name.startswith(("models--", "datasets--")):
            return parent
    return resolved


def _scan_python_file(path: Path, label: str) -> None:
    size = path.stat().st_size
    if size > MAX_MINER_PY_BYTES:
        raise ValueError(f"py_file_too_large:{label}:{size}>{MAX_MINER_PY_BYTES}")
    source = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(path))
    except (RecursionError, SyntaxError, ValueError):
        # Deeply nested source can blow the parser stack; that is a rejection,
        # not a crash of the checker.
        raise ValueError(f"py_file_unparseable:{label}") from None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in DISALLOWED_IMPORT_ROOTS:
                    raise ValueError(f"disallowed import '{root}' in {label}")
        if isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".", 1)[0]
                if root in DISALLOWED_IMPORT_ROOTS:
                    raise ValueError(f"disallowed import-from '{root}' in {label}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in DISALLOWED_CALL_NAMES:
                raise ValueError(f"disallowed call '{node.func.id}' in {label}")
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                pair = (node.func.value.id, node.func.attr)
                if pair in DISALLOWED_ATTR_CALLS:
                    raise ValueError(f"disallowed call '{pair[0]}.{pair[1]}' in {label}")


def _scan_miner_ast(miner_path: Path) -> None:
    _scan_python_file(miner_path, "miner.py")


def _scan_repo_python(repo_path: Path) -> None:
    """Scan every Python file of the repo, not only miner.py.

    miner.py can import any sibling module, so scanning it alone lets a repo keep
    its real payload in a helper file that is never looked at.
    """
    total = 0
    for path in sorted(repo_path.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        label = path.relative_to(repo_path).as_posix()
        total += path.stat().st_size
        if total > MAX_REPO_PY_BYTES:
            raise ValueError(f"repo_python_too_large:{total}>{MAX_REPO_PY_BYTES}")
        _scan_python_file(path, label)


def _validate_repo_artifacts(repo_path: Path, max_repo_bytes: int) -> tuple[int, int]:
    total_bytes = 0
    non_onnx_bytes = 0
    onnx_count = 0
    symlink_root = _symlink_root(repo_path)
    for p in repo_path.rglob("*"):
        if p.is_symlink() and not p.resolve().is_relative_to(symlink_root):
            raise ValueError(f"symlink_escapes_repo:{p.name}")
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix.lower() == ".pyc":
            continue

        size = p.stat().st_size
        total_bytes += size
        suffix = p.suffix.lower()
        if suffix == ".onnx":
            onnx_count += 1
        else:
            non_onnx_bytes += size
        if suffix in DISALLOWED_BINARY_SUFFIXES:
            raise ValueError(f"disallowed_binary_artifact:{p.name}")
        if suffix and suffix not in ALLOWED_SUFFIXES:
            raise ValueError(f"unsupported_artifact_suffix:{p.name}")

    if total_bytes > max_repo_bytes:
        raise ValueError(f"repo_size_exceeded:{total_bytes}>{max_repo_bytes}")
    if onnx_count == 0:
        raise ValueError("no_onnx_model_found")
    if onnx_count > 1:
        raise ValueError(f"multiple_onnx_models_found:{onnx_count}")
    if non_onnx_bytes > MAX_NON_ONNX_BYTES:
        raise ValueError(f"non_onnx_files_too_large:{non_onnx_bytes}>{MAX_NON_ONNX_BYTES}")
    return total_bytes, onnx_count


ONNX_CONTROL_FLOW_OPS = frozenset({"If", "Loop", "Scan"})
_ONNX_GRAPH_MARKERS = (
    "onnx_unreadable",
    "onnx_control_flow_not_allowed",
    "onnx_subgraph_not_allowed",
    "onnx_local_functions_not_allowed",
    "onnx_single_input_required",
    "onnx_single_output_required",
    "onnx_dynamic_input_shape",
)


def _validate_onnx_graph(repo_path: Path) -> None:
    """Refuse a model that can choose at run time which part of itself to run.

    Latency is measured on the challenges the checker samples. A graph with
    control flow (an If on an input flag or on the input size, a Loop or Scan)
    can carry two full models and run the heavy one only where it is not
    measured, so control flow and every other kind of subgraph are refused,
    and so are model-local functions, which could hide them. The model must
    also take one input of one fixed shape: onnxruntime then refuses any other
    size, so miner.py cannot pick a path by what it feeds in. It must have one
    output as well: onnxruntime only computes what the requested outputs need,
    so two merged models with an output each could still be run one at a time.
    Two models merged into one output are allowed: both run on every frame,
    and the latency measured is theirs.

    Runs in the worker: the file is untrusted protobuf, and the worker holds
    no key and has no network.
    """
    import onnx

    models = [p for p in repo_path.rglob("*.onnx") if p.is_file()]
    if len(models) != 1:
        raise ValueError(f"multiple_onnx_models_found:{len(models)}")
    try:
        model = onnx.load(str(models[0]), load_external_data=False)
    except Exception:
        raise ValueError("onnx_unreadable") from None

    if len(model.functions):
        raise ValueError("onnx_local_functions_not_allowed")

    graph = model.graph
    for node in graph.node:
        if node.op_type in ONNX_CONTROL_FLOW_OPS:
            raise ValueError(f"onnx_control_flow_not_allowed:{node.op_type}")
        for attr in node.attribute:
            if attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) or attr.HasField("g") or len(attr.graphs):
                raise ValueError(f"onnx_subgraph_not_allowed:{node.op_type}")

    constants = {t.name for t in graph.initializer}
    inputs = [i for i in graph.input if i.name not in constants]
    if len(inputs) != 1:
        raise ValueError(f"onnx_single_input_required:{len(inputs)}")
    if len(graph.output) != 1:
        raise ValueError(f"onnx_single_output_required:{len(graph.output)}")
    tensor_type = inputs[0].type.tensor_type
    dims = list(tensor_type.shape.dim) if tensor_type.HasField("shape") else []
    if not dims or any(not d.HasField("dim_value") or d.dim_value <= 0 for d in dims):
        raise ValueError("onnx_dynamic_input_shape")


def _decode_payload_frames(frames: list[dict[str, Any]]) -> tuple[list[Any], list[int]]:
    decoded = []
    frame_ids: list[int] = []

    for item in frames:
        frame_id = int(item.get("frame_id", 0))

        raw = item.get("data")
        if raw:
            content = raw if isinstance(raw, str) else str(raw)
            arr = frombuffer(b64decode(content), dtype=uint8)
            img = imdecode(arr, IMREAD_COLOR)
            if img is None:
                raise ValueError(f"failed_to_decode_base64_frame_id={frame_id}")
            decoded.append(img)
            frame_ids.append(frame_id)
            continue

        url = item.get("url")
        if isinstance(url, str) and url:
            req = Request(url, headers={"User-Agent": "scorevision-compliance/1.0"})
            with urlopen(req, timeout=15) as resp:
                blob = resp.read()
            arr = frombuffer(blob, dtype=uint8)
            img = imdecode(arr, IMREAD_COLOR)
            if img is None:
                raise ValueError(f"failed_to_decode_url_frame_id={frame_id}")
            decoded.append(img)
            frame_ids.append(frame_id)
            continue

        raise ValueError("payload frame missing base64 data/url")

    return decoded, frame_ids


def _validate_miner_interface(miner: Any) -> None:
    predict_batch = getattr(miner, "predict_batch", None)
    if not callable(predict_batch):
        raise ValueError("miner_missing_predict_batch")
    sig = inspect.signature(predict_batch)
    required = {"batch_images", "offset", "n_keypoints"}
    if not required.issubset(set(sig.parameters.keys())):
        raise ValueError("predict_batch_signature_invalid")


def _validate_prediction_output(rows: list[dict[str, Any]]) -> None:
    for idx, row in enumerate(rows):
        if "frame_id" not in row:
            raise ValueError(f"output_missing_frame_id_at_{idx}")
        boxes = row.get("boxes") or []
        polygons = row.get("polygons") or []
        if not isinstance(boxes, list):
            raise ValueError(f"output_boxes_invalid_at_{idx}")
        if not isinstance(polygons, list):
            raise ValueError(f"output_polygons_invalid_at_{idx}")
        for j, box in enumerate(boxes):
            for key in ("x1", "y1", "x2", "y2", "cls_id"):
                if key not in box:
                    raise ValueError(f"output_box_missing_{key}_at_{idx}_{j}")
        for j, polygon in enumerate(polygons):
            if "cls_id" not in polygon:
                raise ValueError(f"output_polygon_missing_cls_id_at_{idx}_{j}")
            points = polygon.get("points") or polygon.get("polygon") or polygon.get("masks")
            if not isinstance(points, list) or not points:
                raise ValueError(f"output_polygon_points_invalid_at_{idx}_{j}")
            for k, point in enumerate(points):
                if not isinstance(point, (list, tuple)) or len(point) != 2:
                    raise ValueError(f"output_polygon_point_invalid_at_{idx}_{j}_{k}")


def _safe_setrlimit(which: int, soft: int, hard: int | None = None) -> None:
    try:
        _cur_soft, cur_hard = resource.getrlimit(which)
        max_hard = cur_hard if cur_hard != resource.RLIM_INFINITY else soft
        target_soft = min(soft, max_hard)
        target_hard = target_soft if hard is None else min(hard, max_hard)
        resource.setrlimit(which, (target_soft, target_hard))
    except Exception:
        pass


def _peak_rss_mb() -> float:
    peak_rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return peak_rss / (1024.0 * 1024.0)
    return peak_rss / 1024.0


def _sandbox_limits(*, memory_bytes: int, max_processes: int) -> None:
    # Keep memory/process/file protections.
    # CPU hard limit disabled for persistent worker mode to avoid SIGXCPU (-24)
    # after accumulated inferences.
    _safe_setrlimit(resource.RLIMIT_AS, memory_bytes)
    _safe_setrlimit(resource.RLIMIT_NPROC, max_processes)
    _safe_setrlimit(resource.RLIMIT_NOFILE, 128)


UNPRIVILEGED_USERS = ("sv-worker", "nobody", "nfsnobody")


def _unprivileged_ids() -> tuple[int, int] | None:
    override = (os.getenv("CHECKER_WORKER_USER") or "").strip()
    for name in ((override,) if override else ()) + UNPRIVILEGED_USERS:
        try:
            entry = pwd.getpwnam(name)
        except KeyError:
            continue
        if entry.pw_uid != 0:
            return entry.pw_uid, entry.pw_gid
    return None


_PRIVILEGE_STATE = "unknown"


def _drop_privileges(tmp_dir: str) -> None:
    """Become an unprivileged user before any miner code is loaded.

    This is what puts the parent out of reach: once the worker runs as another
    user it can no longer read /proc/<parent>/environ, where the container's
    original environment - credentials included - still lives, nor any
    root-owned mount such as the wallet.
    """
    global _PRIVILEGE_STATE
    if os.geteuid() != 0:
        _PRIVILEGE_STATE = f"NOT_DROPPED(already uid={os.getuid()}, parent env still readable)"
        logger.warning(
            "[worker] not running as root: cannot drop privileges, the parent "
            "environment stays readable from this process"
        )
        return

    ids = _unprivileged_ids()
    if ids is None:
        raise RuntimeError("no_unprivileged_user_available")
    uid, gid = ids

    for root, dirs, files in os.walk(tmp_dir):
        for name in dirs + files:
            os.chown(os.path.join(root, name), uid, gid)
    os.chown(tmp_dir, uid, gid)

    os.setgroups([])
    os.setgid(gid)
    os.setuid(uid)
    if os.geteuid() == 0 or os.getuid() == 0:
        raise RuntimeError("privilege_drop_failed")
    _PRIVILEGE_STATE = f"dropped to uid={uid} gid={gid}"
    logger.info("[worker] dropped privileges to uid=%s gid=%s", uid, gid)


def _harden_worker_process(tmp_dir: str) -> None:
    """Strip anything the miner code must not reach before it is loaded.

    The worker inherits the parent environment, so any credential still present
    here is readable by miner.py. Caches are redirected into the throwaway
    directory so nothing is written next to the validator's own state.
    """
    scrub_secret_env()
    for name in ("HOME", "TMPDIR", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):
        os.environ[name] = tmp_dir
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    leaked = secret_env_names()
    if leaked:
        raise RuntimeError(f"secret_env_visible:worker:{','.join(leaked)}")
    _isolate_network()
    _drop_privileges(tmp_dir)


_NETNS_STATE = "unknown"


def _isolate_network() -> None:
    """Move the worker into an empty network namespace, if the kernel lets us.

    This is the real network cut: no interface but a down loopback, so nothing
    the miner does in Python, C or through onnxruntime can reach a host. It needs
    root with CAP_SYS_ADMIN (cap_add: SYS_ADMIN on the compliance container); it
    must run before the privilege drop. Without it the audit hook below is the
    only barrier. CHECKER_REQUIRE_NETNS=1 turns the fallback into a refusal.
    """
    global _NETNS_STATE
    required = (os.getenv("CHECKER_REQUIRE_NETNS") or "").strip() == "1"
    if not hasattr(os, "unshare") or not hasattr(os, "CLONE_NEWNET"):
        _NETNS_STATE = "unavailable(platform)"
    elif os.geteuid() != 0:
        _NETNS_STATE = "unavailable(not_root)"
    else:
        try:
            os.unshare(os.CLONE_NEWNET)
            _NETNS_STATE = "isolated"
            return
        except OSError as e:
            _NETNS_STATE = f"unavailable(errno={e.errno})"
    if required:
        raise RuntimeError(f"netns_required:{_NETNS_STATE}")


NETWORK_BLOCKED = "network_disabled_in_compliance_runner"
# Audit events are raised from C, under any Python-level wrapper: a miner that
# re-imports _socket, resolves DNS, or reaches libc through ctypes still trips them.
_BLOCKED_AUDIT_EVENTS = {
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.fork",
    "os.forkpty",
    "pty.spawn",
    "ctypes.dlopen",
    "ctypes.dlsym",
    "ctypes.dlsym/handle",
    "ctypes.call_function",
    "webbrowser.open",
}
_SENSITIVE_PATH_PATTERN = re.compile(
    r"(/\.bittensor(/|$)|/proc/[^/]+/environ$|/\.env$|/\.aws(/|$)|/rclone(/|$)"
    r"|/var/run/secrets(/|$)|/run/secrets(/|$)|/\.ssh(/|$)|/\.chutes(/|$)"
    r"|/\.cache/huggingface/token$|/\.netrc$|/\.kube(/|$))"
)


CV2_MODEL_LOADING_BLOCKED = "sandbox_blocked:cv2_model_loading"
_CV2_DNN_LOADER_PREFIXES = (
    "readNet",
    "readTensorFromONNX",
    "readTorchBlob",
    "Net_readFromModelOptimizer",
    "shrinkCaffeModel",
    "writeTextGraph",
)


def _disable_cv2_model_loading() -> frozenset[str]:
    """Take away OpenCV's ways to load and run a model; keep the rest of cv2.

    cv2.dnn reads an .onnx by path in native code, past the audit hook, and
    Net.forward(name) stops at any node, so it could run one half of a merged
    graph that onnxruntime only runs whole. The loaders go: the read* functions
    are replaced wherever they are referenced, so no copy is left to find, and
    Net and every Model class get a constructor that refuses, which also covers
    reaching them through object.__subclasses__(). The G-API inference backends
    are disabled the same way. NMSBoxes, blobFromImage and the other helpers
    miners use stay as they are.

    Returns the cv2 modules already loaded: importing one of them again can only
    be an attempt to rebuild what was removed, and the audit hook refuses it.
    """
    try:
        import cv2
    except Exception:
        return frozenset()
    import gc

    def blocked(*args, **kwargs):
        raise RuntimeError(CV2_MODEL_LOADING_BLOCKED)

    dnn = getattr(cv2, "dnn", None)
    functions = []
    classes = []
    if dnn is not None:
        functions += [getattr(dnn, n) for n in dir(dnn) if n.startswith(_CV2_DNN_LOADER_PREFIXES)]
        pending = [c for c in (getattr(dnn, "Net", None), getattr(dnn, "Model", None)) if c is not None]
        while pending:
            cls = pending.pop()
            classes.append(cls)
            pending += cls.__subclasses__()
    gapi = getattr(cv2, "gapi", None)
    for backend in ("onnx", "ie", "ov"):
        mod = getattr(gapi, backend, None)
        if mod is None:
            continue
        if callable(getattr(mod, "params", None)):
            functions.append(mod.params)
        if isinstance(getattr(mod, "PyParams", None), type):
            classes.append(mod.PyParams)

    for fn in functions:
        for ref in gc.get_referrers(fn):
            if isinstance(ref, dict):
                for key, value in list(ref.items()):
                    if value is fn:
                        ref[key] = blocked
    for cls in classes:
        cls.__new__ = staticmethod(blocked)
        cls.__init__ = blocked
        for name in [n for n in vars(cls) if n.startswith("read")]:
            setattr(cls, name, staticmethod(blocked))

    return frozenset(m for m in sys.modules if m == "cv2" or m.startswith("cv2."))


ORT_MODEL_SAVING_BLOCKED = "sandbox_blocked:onnxruntime_model_saving"


def _disable_onnxruntime_model_saving() -> frozenset[str]:
    """Stop onnxruntime from writing the model it loaded to a file.

    SessionOptions.optimized_model_filepath makes onnxruntime save the graph it
    loaded, weights included, from native code, past the audit hook. Python
    could then read that copy, which is not the repo's .onnx, cut the graph and
    run half of it. The property is replaced by one that refuses to be set; the
    original is not kept, so there is nothing left to call. It is the only way
    onnxruntime saves a model: the config entries about saved models do nothing
    without it.

    Returns the onnxruntime modules already loaded, for the audit hook to refuse
    importing them again.
    """
    try:
        from onnxruntime.capi import _pybind_state
    except Exception:
        return frozenset()

    def refuse(self, value):
        raise RuntimeError(ORT_MODEL_SAVING_BLOCKED)

    options = getattr(_pybind_state, "SessionOptions", None)
    if options is not None and hasattr(options, "optimized_model_filepath"):
        options.optimized_model_filepath = property(lambda self: "", refuse)
    return frozenset(m for m in sys.modules if m == "onnxruntime" or m.startswith("onnxruntime."))


def _install_sandbox_audit_hook(repo_path: Path, guarded_modules: frozenset[str] = frozenset()) -> None:
    """Refuse network, processes, native calls and secret files for the worker's life.

    Installed before miner.py is imported, so it also covers what a repo does at
    import time; an audit hook cannot be removed once added. It is a second
    layer: the network namespace and the privilege drop are what hold if native
    code gets around it.

    It also refuses to compile any file under the repo that the parent did not
    scan, which is how code would arrive from a zip disguised as an artifact.

    It refuses to import again a cv2 or onnxruntime module loaded before the
    miner, since that could rebuild what _disable_cv2_model_loading and
    _disable_onnxruntime_model_saving removed.

    And it refuses to open the repo's .onnx from Python. onnxruntime opens the
    file by path in native code, which this hook does not see, so loading the
    model is unaffected; reading its bytes is only needed to cut or rewrite the
    graph that _validate_onnx_graph accepted, for instance to run half of it.
    """
    repo_root = os.path.realpath(repo_path)
    scanned = frozenset(
        os.path.realpath(p) for p in repo_path.rglob("*.py") if "__pycache__" not in p.parts
    )

    def _is_repo_model(full: str) -> bool:
        return full.lower().endswith(".onnx") and full.startswith(repo_root + os.sep)

    def _as_text(value) -> str | None:
        if isinstance(value, bytes):
            return value.decode("utf-8", "replace")
        if isinstance(value, str):
            return value
        if isinstance(value, os.PathLike):
            return os.fspath(value)
        return None

    def hook(event: str, args) -> None:
        if event.startswith("socket."):
            raise RuntimeError(NETWORK_BLOCKED)
        if event in _BLOCKED_AUDIT_EVENTS:
            raise RuntimeError(f"sandbox_blocked:{event}")
        if event == "import" and args and args[0] in guarded_modules:
            raise RuntimeError(CV2_MODEL_LOADING_BLOCKED if args[0].startswith("cv2") else ORT_MODEL_SAVING_BLOCKED)
        if event == "open" and args:
            path = _as_text(args[0])
            if path:
                full = os.path.realpath(path)
                if _SENSITIVE_PATH_PATTERN.search(full):
                    raise PermissionError("sandbox_blocked:open")
                if _is_repo_model(full):
                    raise PermissionError("sandbox_blocked:onnx_read")
        if event in ("os.link", "os.rename") and args:
            # A second name for the model would not end in .onnx.
            source = _as_text(args[0])
            if source and _is_repo_model(os.path.realpath(source)):
                raise PermissionError("sandbox_blocked:onnx_read")
        if event == "compile" and len(args) > 1:
            filename = _as_text(args[1])
            if filename and not filename.startswith("<"):
                full = os.path.realpath(filename)
                if (full == repo_root or full.startswith(repo_root + os.sep)) and full not in scanned:
                    raise RuntimeError("sandbox_blocked:unscanned_code")

    sys.addaudithook(hook)


class ChannelClosed(Exception):
    """The pipe was closed by the other end."""


def _send_json(conn, obj) -> None:
    conn.send_bytes(dumps(obj, default=str).encode("utf-8"))


def _recv_json(conn):
    try:
        raw = conn.recv_bytes()
    except EOFError as e:
        raise ChannelClosed() from e
    return loads(raw.decode("utf-8"))


def _worker_main(conn, *, memory_bytes: int, cpu_seconds: int):
    _ = cpu_seconds  # kept for API compatibility
    tmp_dir = tempfile.mkdtemp(prefix="sv-comp-")
    miner = None
    try:
        logging.raiseExceptions = False
        logging.disable(logging.CRITICAL)
        _sandbox_limits(memory_bytes=memory_bytes, max_processes=16)
        os.chdir(tmp_dir)
        _harden_worker_process(tmp_dir)

        while True:
            try:
                msg = _recv_json(conn)
            except ChannelClosed:
                return
            op = msg.get("op")

            if op == "close":
                _send_json(conn, {"ok": True})
                return

            if op == "init":
                # The repo is downloaded and validated by the parent: this process
                # never needs the network, so it can run with none at all.
                repo_path = Path(str(msg["repo_path"]))
                model_repo = str(msg.get("model_repo") or "")
                revision = str(msg.get("revision") or "")
                t0 = monotonic()

                miner_py = repo_path / "miner.py"
                if not miner_py.exists():
                    _send_json(conn, {"ok": False, "error": "miner.py missing in HF repo"})
                    continue

                _validate_onnx_graph(repo_path)

                guarded_modules = _disable_cv2_model_loading() | _disable_onnxruntime_model_saving()

                # From here on the worker runs miner code, import time included.
                _install_sandbox_audit_hook(repo_path, guarded_modules)
                miner = _load_miner_from_hf_repo(path_hf_repo=repo_path, filename="miner.py", classname="Miner")
                _validate_miner_interface(miner)

                _send_json(conn, 
                    {
                        "ok": True,
                        "init_ms": (monotonic() - t0) * 1000.0,
                        "model_repo": model_repo,
                        "revision": revision,
                        "privileges": _PRIVILEGE_STATE,
                        "netns": _NETNS_STATE,
                        "uid": os.getuid(),
                    }
                )
                continue

            if op == "infer":
                if miner is None:
                    _send_json(conn, {"ok": False, "error": "worker_not_initialized"})
                    continue

                payload_frames = msg["payload_frames"]
                n_keypoints = int(msg["n_keypoints"])
                challenge_id = str(msg.get("challenge_id", "unknown"))

                try:
                    t_decode0 = monotonic()
                    images, frame_ids = _decode_payload_frames(payload_frames)
                    decode_ms = (monotonic() - t_decode0) * 1000.0

                    t_infer0 = monotonic()
                    frame_results = miner.predict_batch(
                        batch_images=images,
                        offset=0,
                        n_keypoints=n_keypoints,
                    )
                    infer_ms = (monotonic() - t_infer0) * 1000.0
                    memory_mb_peak = _peak_rss_mb()

                    rows = []
                    for frame_id, frame_result in zip(frame_ids, frame_results, strict=True):
                        dumped = frame_result.model_dump() if hasattr(frame_result, "model_dump") else dict(frame_result)
                        dumped["frame_id"] = frame_id
                        rows.append(dumped)

                    _validate_prediction_output(rows)

                    _send_json(conn, 
                        {
                            "ok": True,
                            "challenge_id": challenge_id,
                            "decode_ms": decode_ms,
                            "infer_ms": infer_ms,
                            "latency_ms": infer_ms,
                            "memory_mb_peak": memory_mb_peak,
                            "predictions": {"frames": rows},
                        }
                    )
                except Exception as e:
                    _send_json(conn, {"ok": False, "error": f"worker_infer_error:{type(e).__name__}:{e}"})
                continue

            _send_json(conn, {"ok": False, "error": f"unknown_op:{op}"})

    except Exception as e:
        try:
            _send_json(conn, {"ok": False, "error": f"worker_fatal:{type(e).__name__}:{e}"})
        except Exception:
            pass
    finally:
        try:
            logging.shutdown()
        except Exception:
            pass
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


_WORKER_ERROR_CODES = {
    "worker_infer_error",
    "worker_fatal",
    "worker_not_initialized",
    "worker_infer_failed",
    "worker_init_failed",
    "miner.py missing in HF repo",
}
# Exact markers only: a pattern would let a forged message carry data in the
# part it lets through.
_SAFE_DETAIL_MARKERS = (
    "output_missing_frame_id",
    "output_boxes_invalid",
    "output_polygons_invalid",
    *(f"output_box_missing_{k}" for k in ("x1", "y1", "x2", "y2", "cls_id")),
    "output_polygon_missing_cls_id",
    "output_polygon_points_invalid",
    "output_polygon_point_invalid",
    "failed_to_decode_base64_frame_id",
    "payload frame missing base64 data/url",
    "missing_miner_class",
    "miner_missing_predict_batch",
    "predict_batch_signature_invalid",
    "sandbox_blocked",
    "multiple_onnx_models_found",
    *_ONNX_GRAPH_MARKERS,
)


def _safe_detail_marker(detail: str) -> str | None:
    for marker in _SAFE_DETAIL_MARKERS:
        if detail == marker or detail.startswith((marker + "_at_", marker + "=", marker + ":")):
            return marker
    return None


def _builtin_exception_name(name: str) -> str:
    obj = getattr(builtins, name, None)
    if isinstance(obj, type) and issubclass(obj, BaseException):
        return name
    return "MinerError"


def _public_worker_error(raw: Any) -> str:
    """Reduce an error that came out of the worker to a fixed vocabulary.

    The worker runs miner code, which can raise any message or write straight to
    the pipe, and these strings end up in public compliance reasons. Passing them
    through would give a miner a channel to publish whatever it read inside the
    sandbox, so only known codes, builtin exception names and our own validation
    markers survive. The raw text stays in the local log.
    """
    text = str(raw or "")
    parts = text.split(":", 2)
    code = parts[0]
    if code not in _WORKER_ERROR_CODES:
        return "worker_error_redacted"
    if len(parts) == 1:
        return code
    out = f"{code}:{_builtin_exception_name(parts[1])}"
    detail = parts[2] if len(parts) > 2 else ""
    if NETWORK_BLOCKED in text:
        return f"{out}:{NETWORK_BLOCKED}"
    marker = _safe_detail_marker(detail)
    if marker:
        if marker == "sandbox_blocked":
            event = detail.split(":", 1)[1] if ":" in detail else ""
            if event in _BLOCKED_AUDIT_EVENTS or event in {"open", "unscanned_code", "onnx_read", "cv2_model_loading", "onnxruntime_model_saving"}:
                return f"{out}:sandbox_blocked:{event}"
            return f"{out}:sandbox_blocked"
        return f"{out}:{marker}"
    return out


class PersistentInferenceWorker:
    def __init__(
        self,
        *,
        model_repo: str,
        revision: str,
        n_keypoints: int = 32,
        max_repo_bytes: int = 30 * 1024 * 1024,
        memory_bytes: int = 8 * 1024 * 1024 * 1024,
        cpu_seconds: int = 30,
        wall_timeout_seconds: int = 45,
    ):
        self.model_repo = model_repo
        self.revision = revision
        self.n_keypoints = n_keypoints
        self.max_repo_bytes = max_repo_bytes
        self.memory_bytes = memory_bytes
        self.cpu_seconds = cpu_seconds
        self.wall_timeout_seconds = wall_timeout_seconds

        # Must be spawn, never fork. The parent holds the run-signing hotkey and the
        # R2 credentials in memory; fork would copy that memory into the worker, which
        # runs untrusted miner code. Spawn starts a fresh interpreter that inherits
        # nothing, which is the only reason it is safe to keep the key in this process.
        self._ctx = mp.get_context("spawn")
        if self._ctx.get_start_method() != "spawn":
            raise RuntimeError("inference worker must use spawn: fork would leak the signing key")
        self._parent_conn = None
        self._proc = None
        self._staging: Path | None = None

    def _prepare_repo(self) -> Path:
        """Download and vet the miner repo in the parent, before any of it runs.

        Nothing here executes miner code: it downloads, walks files and parses
        miner.py. Doing it on this side is what lets the worker live without a
        network.
        """
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                snapshot_download,
                self.model_repo,
                revision=self.revision,
                token=_hf_token(),
            )
            try:
                repo_path = Path(future.result(timeout=self.wall_timeout_seconds * 2))
            except FuturesTimeout:
                pool.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError("worker_repo_download_timeout") from None

        miner_py = repo_path / "miner.py"
        if not miner_py.exists():
            raise RuntimeError("miner.py missing in HF repo")
        _validate_repo_artifacts(repo_path, max_repo_bytes=self.max_repo_bytes)
        _scan_repo_python(repo_path)
        return self._stage_repo(repo_path)

    def _stage_repo(self, repo_path: Path) -> Path:
        """Copy the vetted repo somewhere the unprivileged worker can read it.

        The HF cache lives under the parent's home, which the worker loses access
        to once it drops privileges; symlinks are resolved on the way out.
        """
        staging = Path(tempfile.mkdtemp(prefix="sv-repo-"))
        target = staging / "repo"
        # Bytecode is dropped: an unchecked-hash .pyc is imported without looking
        # at its .py, so shipping one would run code the scan never saw.
        shutil.copytree(
            repo_path,
            target,
            symlinks=False,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )
        os.chmod(staging, 0o755)
        for path in [target, *target.rglob("*")]:
            os.chmod(path, 0o755 if path.is_dir() else 0o644)
        self._staging = staging
        return target

    def start(self) -> None:
        if self._proc is not None:
            return

        repo_path = self._prepare_repo()

        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=_worker_main,
            args=(child_conn,),
            kwargs={
                "memory_bytes": self.memory_bytes,
                "cpu_seconds": self.cpu_seconds,
            },
            daemon=False,
        )
        proc.start()
        child_conn.close()

        self._parent_conn = parent_conn
        self._proc = proc

        logger.info(
            "[worker] start model=%s revision=%s",
            self.model_repo,
            self.revision,
        )

        t0 = monotonic()
        _send_json(
            self._parent_conn,
            {
                "op": "init",
                "repo_path": str(repo_path),
                "model_repo": self.model_repo,
                "revision": self.revision,
            }
        )
        if not self._parent_conn.poll(self.wall_timeout_seconds):
            self.close()
            raise RuntimeError("worker_init_timeout")
        out = _recv_json(self._parent_conn)
        if not out.get("ok"):
            raw = out.get("error", "worker_init_failed")
            logger.warning("[worker] init failed model=%s raw_err=%.500s", self.model_repo, raw)
            self.close()
            raise RuntimeError(_public_worker_error(raw))

        logger.info(
            "[worker] ready model=%s revision=%s init_ms=%.1f total_start_ms=%.1f uid=%s privileges=%s netns=%s",
            self.model_repo,
            self.revision,
            float(out.get("init_ms", 0.0)),
            (monotonic() - t0) * 1000.0,
            out.get("uid"),
            out.get("privileges"),
            out.get("netns"),
        )

    def infer(self, *, payload_frames: list[dict[str, Any]], challenge_id: str) -> LocalRunResult:
        if self._proc is None or self._parent_conn is None:
            return LocalRunResult(False, None, 0.0, "worker_not_started")

        try:
            _send_json(
                self._parent_conn,
                {
                    "op": "infer",
                    "payload_frames": payload_frames,
                    "n_keypoints": self.n_keypoints,
                    "challenge_id": challenge_id,
                }
            )
        except BrokenPipeError:
            exitcode = self._proc.exitcode if self._proc is not None else None
            return LocalRunResult(False, None, 0.0, f"worker_broken_pipe_on_send:exitcode={exitcode}")
        except Exception as e:
            exitcode = self._proc.exitcode if self._proc is not None else None
            return LocalRunResult(False, None, 0.0, f"worker_send_exception:{type(e).__name__}:{e}:exitcode={exitcode}")

        if not self._parent_conn.poll(self.wall_timeout_seconds):
            logger.warning("[worker] infer timeout challenge_id=%s", challenge_id)
            exitcode = self._proc.exitcode if self._proc is not None else None
            return LocalRunResult(False, None, 0.0, f"worker_infer_timeout:exitcode={exitcode}")

        try:
            out = _recv_json(self._parent_conn)
        except EOFError:
            exitcode = self._proc.exitcode if self._proc is not None else None
            return LocalRunResult(False, None, 0.0, f"worker_channel_eof:exitcode={exitcode}")
        except BrokenPipeError:
            exitcode = self._proc.exitcode if self._proc is not None else None
            return LocalRunResult(False, None, 0.0, f"worker_broken_pipe_on_recv:exitcode={exitcode}")
        except Exception as e:
            exitcode = self._proc.exitcode if self._proc is not None else None
            return LocalRunResult(False, None, 0.0, f"worker_recv_exception:{type(e).__name__}:{e}:exitcode={exitcode}")

        if not out.get("ok"):
            err = out.get("error", "worker_infer_failed")
            logger.warning("[worker] infer failed challenge_id=%s raw_err=%.500s", challenge_id, err)
            return LocalRunResult(False, None, 0.0, _public_worker_error(err))

        decode_ms = float(out.get("decode_ms", 0.0))
        infer_ms = float(out.get("infer_ms", 0.0))
        memory_mb_peak = float(out.get("memory_mb_peak", 0.0))
        logger.info(
            "[worker] infer done challenge_id=%s decode_ms=%.1f infer_ms=%.1f memory_mb_peak=%.1f",
            challenge_id,
            decode_ms,
            infer_ms,
            memory_mb_peak,
        )
        return LocalRunResult(
            True,
            out.get("predictions"),
            float(out.get("latency_ms", 0.0)),
            None,
            memory_mb_peak,
        )

    def _clear_staging(self) -> None:
        if self._staging is not None:
            shutil.rmtree(self._staging, ignore_errors=True)
            self._staging = None

    def close(self) -> None:
        if self._proc is None or self._parent_conn is None:
            self._clear_staging()
            return

        try:
            _send_json(self._parent_conn, {"op": "close"})
            self._parent_conn.poll(1.0)
        except Exception:
            pass

        try:
            self._proc.join(timeout=2.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=2.0)
        except Exception:
            pass

        try:
            self._parent_conn.close()
        except Exception:
            pass

        self._clear_staging()

        logger.info("[worker] close model=%s revision=%s", self.model_repo, self.revision)

        self._proc = None
        self._parent_conn = None


def run_local_inference_from_hf(
    *,
    model_repo: str,
    revision: str,
    payload_frames: list[dict[str, Any]],
    n_keypoints: int = 32,
    max_repo_bytes: int = 30 * 1024 * 1024,
    memory_bytes: int = 8 * 1024 * 1024 * 1024,
    cpu_seconds: int = 30,
    wall_timeout_seconds: int = 45,
) -> LocalRunResult:
    worker = PersistentInferenceWorker(
        model_repo=model_repo,
        revision=revision,
        n_keypoints=n_keypoints,
        max_repo_bytes=max_repo_bytes,
        memory_bytes=memory_bytes,
        cpu_seconds=cpu_seconds,
        wall_timeout_seconds=wall_timeout_seconds,
    )
    try:
        worker.start()
        return worker.infer(payload_frames=payload_frames, challenge_id="oneshot")
    except Exception as e:
        return LocalRunResult(False, None, 0.0, f"runtime_failed:{type(e).__name__}:{e}")
    finally:
        worker.close()
