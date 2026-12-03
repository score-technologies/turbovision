from logging import getLogger
from os import getenv
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, SecretStr

__version__ = "0.2.0"

logger = getLogger(__name__)

DEFAULT_FAILING_TUPLES_URL = "https://turbo.scoredata.me/manako/conformity/failing_tuples.json"
# The latency machine no longer writes this file, and anyone holding the conformity
# key still can. Honouring a stale override would leave a validator reading an
# attacker-writable ban list, so the value is refused rather than used.
LEGACY_FAILING_TUPLES_URLS = (
    "https://conformity.scoredata.me/compliance/failing_tuples.json",
)


def _failing_tuples_url() -> str:
    configured = (getenv("SCOREVISION_FAILING_TUPLES_URL", "") or "").strip()
    if not configured:
        return DEFAULT_FAILING_TUPLES_URL
    if configured.rstrip("/") in LEGACY_FAILING_TUPLES_URLS:
        logger.warning(
            "[settings] SCOREVISION_FAILING_TUPLES_URL points at the retired conformity "
            "list (%s), which is no longer written and is writable by whoever holds the "
            "conformity key; using %s instead",
            configured,
            DEFAULT_FAILING_TUPLES_URL,
        )
        return DEFAULT_FAILING_TUPLES_URL
    return configured


class Settings(BaseModel):
    # Bittensor
    BITTENSOR_WALLET_COLD: str
    BITTENSOR_WALLET_HOT: str
    BITTENSOR_WALLET_PATH: Path
    BITTENSOR_SUBTENSOR_ENDPOINT: str
    BITTENSOR_SUBTENSOR_FALLBACK: str

    # Chutes
    CHUTES_USERNAME: str
    CHUTES_VLM: str
    CHUTES_VLM_ENDPOINT: str
    CHUTES_SAM3_ENDPOINT: str
    CHUTES_SAM3_ID: str
    CHUTES_MINERS_ENDPOINT: str
    CHUTES_MINER_PREDICT_ENDPOINT: str
    CHUTES_MINER_BASE_URL_TEMPLATE: str
    CHUTES_API_KEY: SecretStr
    CHUTES_HF_TOKEN: SecretStr
    PATH_CHUTE_TEMPLATES: Path
    PATH_CHUTE_SCRIPT: Path
    FILENAME_CHUTE_MAIN: str
    FILENAME_CHUTE_SCHEMAS: str
    FILENAME_CHUTE_SETUP_UTILS: str
    FILENAME_CHUTE_LOAD_UTILS: str
    FILENAME_CHUTE_PREDICT_UTILS: str

    # OpenRouter
    OPENROUTER_API_KEY: SecretStr
    OPENROUTER_VLM_ENDPOINT: str
    OPENROUTER_VLM: str

    # HuggingFace
    HUGGINGFACE_USERNAME: str
    HUGGINGFACE_API_KEY: SecretStr
    HUGGINGFACE_CONCURRENCY: int

    # Generic Cloudflare R2 (manifest publishing)
    R2_BUCKET: str
    R2_ACCOUNT_ID: SecretStr
    R2_WRITE_ACCESS_KEY_ID: SecretStr
    R2_WRITE_SECRET_ACCESS_KEY: SecretStr
    R2_CONCURRENCY: int
    R2_BUCKET_PUBLIC_URL: str

    # Central and Audit Validator
    URL_MANIFEST: str
    SCOREVISION_BUCKET: str
    SCOREVISION_PUBLIC_RESULTS_URL: str

    # Central Validator Cloudflare R2
    CENTRAL_R2_ACCOUNT_ID: SecretStr
    CENTRAL_R2_WRITE_ACCESS_KEY_ID: SecretStr
    CENTRAL_R2_WRITE_SECRET_ACCESS_KEY: SecretStr
    CENTRAL_R2_CONCURRENCY: int
    CENTRAL_R2_RESULTS_PREFIX: str

    # Audit Validator Cloudflare R2
    AUDIT_R2_BUCKET: str
    AUDIT_R2_ACCOUNT_ID: SecretStr
    AUDIT_R2_WRITE_ACCESS_KEY_ID: SecretStr
    AUDIT_R2_WRITE_SECRET_ACCESS_KEY: SecretStr
    AUDIT_R2_CONCURRENCY: int
    AUDIT_R2_BUCKET_PUBLIC_URL: str
    AUDIT_R2_RESULTS_PREFIX: str

    # Signer
    SIGNER_URL: str
    SIGNER_SEED: SecretStr
    SIGNER_HOST: str
    SIGNER_PORT: int

    # ScoreVision
    SCOREVISION_NETUID: int
    SCOREVISION_MECHID: int
    SCOREVISION_VERSION: str
    SCOREVISION_API: str
    SCOREVISION_VIDEO_FRAMES_PER_SECOND: int
    SCOREVISION_VIDEO_MIN_FRAME_NUMBER: int
    SCOREVISION_VIDEO_MAX_FRAME_NUMBER: int
    SCOREVISION_IMAGE_JPEG_QUALITY: int
    SCOREVISION_IMAGE_HEIGHT: int
    SCOREVISION_IMAGE_WIDTH: int
    SCOREVISION_VLM_SELECT_N_FRAMES: int
    SCOREVISION_VLM_TEMPERATURE: float
    SCOREVISION_API_TIMEOUT_S: int
    SCOREVISION_COLD_START_TIMEOUT_S: int
    SCOREVISION_API_RETRY_DELAY_S: int
    SCOREVISION_API_N_RETRIES: int
    SCOREVISION_LOCAL_ROOT: Path
    SCOREVISION_WARMUP_CALLS: int
    SCOREVISION_MAX_CONCURRENT_API_CALLS: int
    SCOREVISION_BACKOFF_RATE: float
    SCOREVISION_TAIL: int
    SCOREVISION_M_MIN: int
    SCOREVISION_TEMPO: int
    SCOREVISION_CACHE_DIR: Path
    SCOREVISION_WINDOW_TIEBREAK_ENABLE: bool
    SCOREVISION_WINDOW_K_PER_VALIDATOR: int
    SCOREVISION_WINDOW_DELTA_ABS: float
    SCOREVISION_WINDOW_DELTA_REL: float
    SCOREVISION_WINDOW_HALF_LIFE: float
    SCOREVISION_CENTRAL_VALIDATOR_HOTKEY: str
    SCOREVISION_PUBLIC_MIN_CHALLENGES: int
    SCOREVISION_PUBLIC_EVAL_WINDOW_DAYS: float
    SCOREVISION_FAILING_TUPLES_URL: str

    # Runner
    RUNNER_GET_BLOCK_TIMEOUT_S: float
    RUNNER_WAIT_BLOCK_TIMEOUT_S: float
    RUNNER_RECONNECT_DELAY_S: float
    RUNNER_DEFAULT_ELEMENT_TEMPO: int
    RUNNER_PGT_MAX_BBOX_RETRIES: int
    RUNNER_PGT_MAX_QUALITY_RETRIES: int

    # Bittensor
    BLOCKS_PER_DAY: int

    # Validator
    VALIDATOR_TAIL_BLOCKS: int
    VALIDATOR_FALLBACK_UID: int

    # Audit Validator
    AUDIT_SPOTCHECK_MIN_INTERVAL_S: int
    AUDIT_SPOTCHECK_MAX_INTERVAL_S: int
    AUDIT_SPOTCHECK_THRESHOLD: float
    AUDIT_COMMIT_MAX_RETRIES: int
    AUDIT_COMMIT_RETRY_DELAY_S: float

    # Private Track
    PRIVATE_CHALLENGE_INTERVAL_S: int
    PRIVATE_SPOTCHECK_INTERVAL_S: int
    PRIVATE_MINER_TIMEOUT_S: float
    PRIVATE_CLIP_WARMUP_TIMEOUT_S: float
    PRIVATE_GT_API_URL: str
    PRIVATE_R2_RESULTS_PREFIX: str
    PRIVATE_R2_PUBLIC_INDEX_URL: str
    PRIVATE_RESPONSES_R2_BUCKET: str
    PRIVATE_RESPONSES_R2_ACCOUNT_ID: SecretStr
    PRIVATE_RESPONSES_R2_WRITE_ACCESS_KEY_ID: SecretStr
    PRIVATE_RESPONSES_R2_WRITE_SECRET_ACCESS_KEY: SecretStr
    PRIVATE_RESPONSES_R2_READ_ACCESS_KEY_ID: SecretStr
    PRIVATE_RESPONSES_R2_READ_SECRET_ACCESS_KEY: SecretStr
    PRIVATE_RESPONSES_R2_PREFIX: str
    PRIVATE_AUDIT_EXPORT_INTERVAL_BLOCKS: int
    PRIVATE_AUDIT_EXPORT_POLL_INTERVAL_S: int
    PRIVATE_AUDIT_EXPORT_PREFIX: str
    PRIVATE_AUDIT_MANIFEST_INDEX_URL: str
    PRIVATE_AUDIT_TEMPO: int
    PRIVATE_AUDIT_MIN_SAMPLES: int
    PRIVATE_GHCR_NAMESPACE: str
    PRIVATE_DOCKER_TIMEOUT_S: float
    PRIVATE_SPOTCHECK_MATCH_THRESHOLD: float
    BLACKLIST_API_URL: str
    PRIVATE_SPOTCHECK_API_URL: str
    PRIVATE_FRAME_RATE: int
    PRIVATE_MIN_ACTIONS_FOR_CHALLENGE: int
    PRIVATE_AUDIT_SPOTCHECK_MIN_INTERVAL_S: int
    PRIVATE_AUDIT_SPOTCHECK_MAX_INTERVAL_S: int
    PRIVATE_MINER_RESPONSES_API_URL: str
    PRIVATE_BENCHMARK_R2_PREFIX: str

    # Benchmark
    BENCHMARK_VERSION: int
    BENCHMARK_PRECISION_RECALL_THRESHOLDS: int
    BENCHMARK_AP_INTERPOLATION_POINTS: int
    BENCHMARK_MAX_VIDEO_DURATION_MINUTES: int
    SCOREVISION_WINNERS_INDEX_URL: str
    CHECKER_R2_BUCKET: str
    CHECKER_R2_ACCOUNT_ID: SecretStr
    CHECKER_R2_WRITE_ACCESS_KEY_ID: SecretStr
    CHECKER_R2_WRITE_SECRET_ACCESS_KEY: SecretStr
    CHECKER_R2_CONCURRENCY: int
    CHECKER_R2_BUCKET_PUBLIC_URL: str
    CHECKER_R2_RESULTS_PREFIX: str
    CHECKER_INTERVAL_BLOCKS: int
    CHECKER_POLL_INTERVAL_S: int
    CHECKER_CHALLENGES_PER_TARGET: int
    CHECKER_IOU_MATCH_THRESHOLD: float
    CHECKER_OUTPUT_DRIFT_MAX_MISSING: int
    CHECKER_OUTPUT_DRIFT_MAX_EXTRA: int
    CHECKER_OUTPUT_DRIFT_MIN_MATCHED_IOU: float
    CHECKER_OUTPUT_DRIFT_MAX_PER_TARGET: int
    CHECKER_LATENCY_P95_MS: float
    CHECKER_LATENCY_TOLERANCE_MS: float
    CHECKER_LATENCY_FAIL_STREAK_THRESHOLD: int
    CHECKER_MAX_MODEL_BYTES: int
    CHECKER_RUNTIME_MEMORY_BYTES: int
    CHECKER_RUNTIME_CPU_SECONDS: int
    CHECKER_RUNTIME_WALL_TIMEOUT_S: int
    CHECKER_R2_READ_ACCESS_KEY_ID: SecretStr
    CHECKER_R2_READ_SECRET_ACCESS_KEY: SecretStr
    CHECKER_SIGNING_WALLET: str
    CHECKER_SIGNING_HOTKEY: str
    LATENCY_LOOP_HOTKEY: str
    FINAL_CHECKER_OUTPUT_KEY: str
    FINAL_CHECKER_STATE_KEY: str
    FINAL_CHECKER_POLL_INTERVAL_S: int


def _env_bool(name: str, default: bool) -> bool:
    v = getenv(name, str(default))
    return str(v).strip().lower() not in ("0", "false", "no", "off", "")


@lru_cache
def get_settings() -> Settings:
    load_dotenv()
    central_results_prefix = getenv(
        "SCOREVISION_RESULTS_PREFIX",
        "results_soccer",
    )
    shared_r2_concurrency = getenv(
        "SCOREVISION_R2_CONCURRENCY",
        getenv("R2_CONCURRENCY", "8"),
    )
    return Settings(
        # Bittensor
        BITTENSOR_WALLET_COLD=getenv("BITTENSOR_WALLET_COLD", "default"),
        BITTENSOR_WALLET_HOT=getenv("BITTENSOR_WALLET_HOT", "default"),
        BITTENSOR_WALLET_PATH=Path(
            getenv(
                "BITTENSOR_WALLET_PATH",
                str(Path.home() / ".bittensor" / "wallets"),
            )
        ).expanduser(),
        BITTENSOR_SUBTENSOR_ENDPOINT=getenv("BITTENSOR_SUBTENSOR_ENDPOINT", "finney"),
        BITTENSOR_SUBTENSOR_FALLBACK=getenv(
            "BITTENSOR_SUBTENSOR_FALLBACK", "wss://entrypoint-finney.opentensor.ai:443"
        ),
        # Chutes
        CHUTES_USERNAME=getenv("CHUTES_USERNAME", ""),
        CHUTES_VLM=getenv("CHUTES_VLM", "Qwen/Qwen2.5-VL-72B-Instruct"),
        CHUTES_VLM_ENDPOINT=getenv(
            "CHUTES_VLM_ENDPOINT", "https://llm.chutes.ai/v1/chat/completions"
        ),
        CHUTES_SAM3_ENDPOINT=getenv(
            "CHUTES_SAM3_ENDPOINT", "https://score-test-sam3.chutes.ai/sam3/segment"
        ),
        CHUTES_SAM3_ID=getenv("CHUTES_SAM3_ID", "e97a02fe-1932-5f43-84b5-5dced5443012"),
        CHUTES_MINERS_ENDPOINT=getenv(
            "CHUTES_MINERS_ENDPOINT", "https://api.chutes.ai"
        ),
        CHUTES_MINER_PREDICT_ENDPOINT=getenv(
            "CHUTES_MINER_PREDICT_ENDPOINT", "predict"
        ),
        CHUTES_MINER_BASE_URL_TEMPLATE=getenv(
            "CHUTES_MINER_BASE_URL_TEMPLATE",
            "https://{slug}.chutes.ai",
        ),
        CHUTES_API_KEY=getenv("CHUTES_API_KEY", ""),
        CHUTES_HF_TOKEN=getenv("CHUTES_HF_TOKEN", ""),
        PATH_CHUTE_TEMPLATES=Path(
            getenv(
                "PATH_CHUTE_TEMPLATES",
                "scorevision/miner/open_source/chute_template",
            )
        ),
        PATH_CHUTE_SCRIPT=Path(
            getenv(
                "PATH_CHUTE_SCRIPT",
                "scorevision/miner/open_source/chute_template/turbovision_chute.py.j2",
            )
        ),
        FILENAME_CHUTE_MAIN=getenv("FILENAME_CHUTE_MAIN", "chute.py.j2"),
        FILENAME_CHUTE_SCHEMAS=getenv("FILENAME_CHUTE_SCHEMAS", "schemas.py"),
        FILENAME_CHUTE_SETUP_UTILS=getenv("FILENAME_CHUTE_SETUP_UTILS", "setup.py"),
        FILENAME_CHUTE_LOAD_UTILS=getenv("FILENAME_CHUTE_LOAD_UTILS", "load.py"),
        FILENAME_CHUTE_PREDICT_UTILS=getenv(
            "FILENAME_CHUTE_PREDICT_UTILS", "predict.py"
        ),
        # OpenRouter
        OPENROUTER_API_KEY=getenv("OPENROUTER_API_KEY", ""),
        OPENROUTER_VLM_ENDPOINT=getenv(
            "OPENROUTER_VLM_ENDPOINT", "https://openrouter.ai/api/v1/chat/completions"
        ),
        OPENROUTER_VLM=getenv("OPENROUTER_VLM", "qwen/qwen2.5-vl-72b-instruct:free"),
        # HuggingFace
        HUGGINGFACE_USERNAME=getenv("HF_USER", ""),
        HUGGINGFACE_API_KEY=getenv("HF_TOKEN", ""),
        HUGGINGFACE_CONCURRENCY=int(getenv("HUGGINGFACE_CONCURRENCY", 2)),
        # Generic Cloudflare R2 (manifest publishing)
        R2_BUCKET=getenv("R2_BUCKET", ""),
        R2_ACCOUNT_ID=getenv("R2_ACCOUNT_ID", ""),
        R2_WRITE_ACCESS_KEY_ID=getenv("R2_WRITE_ACCESS_KEY_ID", ""),
        R2_WRITE_SECRET_ACCESS_KEY=getenv("R2_WRITE_SECRET_ACCESS_KEY", ""),
        R2_CONCURRENCY=int(getenv("R2_CONCURRENCY", 8)),
        R2_BUCKET_PUBLIC_URL=getenv("R2_BUCKET_PUBLIC_URL", ""),
        # Cloudflare R2
        SCOREVISION_BUCKET=getenv("R2_BUCKET", ""),
        SCOREVISION_PUBLIC_RESULTS_URL=getenv(
            "SCOREVISION_PUBLIC_RESULTS_URL",
            getenv("R2_BUCKET_PUBLIC_URL", ""),
        ),
        CENTRAL_R2_ACCOUNT_ID=getenv("R2_ACCOUNT_ID", ""),
        CENTRAL_R2_WRITE_ACCESS_KEY_ID=getenv("R2_WRITE_ACCESS_KEY_ID", ""),
        CENTRAL_R2_WRITE_SECRET_ACCESS_KEY=getenv("R2_WRITE_SECRET_ACCESS_KEY", ""),
        CENTRAL_R2_CONCURRENCY=int(shared_r2_concurrency),
        URL_MANIFEST=getenv("URL_MANIFEST", "https://turbo.scoredata.me/manifest/index.json"),
        AUDIT_R2_BUCKET=getenv("R2_BUCKET", ""),
        AUDIT_R2_ACCOUNT_ID=getenv("R2_ACCOUNT_ID", ""),
        AUDIT_R2_WRITE_ACCESS_KEY_ID=getenv("R2_WRITE_ACCESS_KEY_ID", ""),
        AUDIT_R2_WRITE_SECRET_ACCESS_KEY=getenv("R2_WRITE_SECRET_ACCESS_KEY", ""),
        AUDIT_R2_CONCURRENCY=int(shared_r2_concurrency),
        AUDIT_R2_BUCKET_PUBLIC_URL=getenv("R2_BUCKET_PUBLIC_URL", ""),
        AUDIT_R2_RESULTS_PREFIX=getenv("AUDIT_R2_RESULTS_PREFIX", "audit_spotcheck"),
        CENTRAL_R2_RESULTS_PREFIX=central_results_prefix,
        # Signer
        SIGNER_URL=getenv("SIGNER_URL", "http://signer:8080"),
        SIGNER_SEED=getenv("SIGNER_SEED", ""),
        SIGNER_HOST=getenv("SIGNER_HOST", "127.0.0.1"),
        SIGNER_PORT=int(getenv("SIGNER_PORT", 8080)),
        # ScoreVision
        SCOREVISION_NETUID=int(getenv("SCOREVISION_NETUID", 44)),
        SCOREVISION_MECHID=int(getenv("SCOREVISION_MECHID", 1)),
        SCOREVISION_VERSION=getenv("SCOREVISION_VERSION", __version__),
        SCOREVISION_API=getenv("SCOREVISION_API", "https://api.scorevision.io"),
        SCOREVISION_VIDEO_FRAMES_PER_SECOND=int(
            getenv("SCOREVISION_VIDEO_FRAMES_PER_SECOND", 30)
        ),
        SCOREVISION_VIDEO_MIN_FRAME_NUMBER=int(
            getenv("SCOREVISION_VIDEO_MIN_FRAME_NUMBER", 1)
        ),
        SCOREVISION_VIDEO_MAX_FRAME_NUMBER=int(
            getenv("SCOREVISION_VIDEO_MAX_FRAME_NUMBER", 750)
        ),
        SCOREVISION_IMAGE_JPEG_QUALITY=int(
            getenv("SCOREVISION_IMAGE_JPEG_QUALITY", 80)
        ),
        SCOREVISION_IMAGE_HEIGHT=int(getenv("SCOREVISION_IMAGE_HEIGHT", 540)),
        SCOREVISION_IMAGE_WIDTH=int(getenv("SCOREVISION_IMAGE_WIDTH", 960)),
        SCOREVISION_VLM_SELECT_N_FRAMES=int(
            getenv("SCOREVISION_VLM_SELECT_N_FRAMES", 3)
        ),
        SCOREVISION_VLM_TEMPERATURE=float(getenv("SCOREVISION_VLM_TEMPERATURE", 0.1)),
        SCOREVISION_API_TIMEOUT_S=int(getenv("SCOREVISION_API_TIMEOUT_S", 300)),
        SCOREVISION_COLD_START_TIMEOUT_S=int(
            getenv("SCOREVISION_COLD_START_TIMEOUT_S", 30)
        ),
        SCOREVISION_API_RETRY_DELAY_S=int(getenv("SCOREVISION_API_RETRY_DELAY_S", 3)),
        SCOREVISION_API_N_RETRIES=int(getenv("SCOREVISION_API_N_RETRIES", 3)),
        SCOREVISION_LOCAL_ROOT=Path(
            getenv(
                "SCOREVISION_LOCAL_ROOT",
                Path.home() / ".cache" / "scorevision" / "local",
            )
        ),
        SCOREVISION_WARMUP_CALLS=int(getenv("SCOREVISION_WARMUP_CALLS", "3")),
        SCOREVISION_MAX_CONCURRENT_API_CALLS=int(
            getenv("SCOREVISION_MAX_CONCURRENT_API_CALLS", 8)
        ),
        SCOREVISION_BACKOFF_RATE=float(getenv("SCOREVISION_BACKOFF_RATE", 0.5)),
        SCOREVISION_TAIL=int(getenv("SCOREVISION_TAIL", 28800)),
        SCOREVISION_M_MIN=int(getenv("SCOREVISION_M_MIN", 25)),
        SCOREVISION_TEMPO=int(getenv("SCOREVISION_TEMPO", 150)),
        SCOREVISION_CACHE_DIR=Path(
            getenv("SCOREVISION_CACHE_DIR", "~/.cache/scorevision/blocks")
        ).expanduser(),
        SCOREVISION_WINDOW_TIEBREAK_ENABLE=_env_bool(
            "SCOREVISION_WINDOW_TIEBREAK_ENABLE", True
        ),
        SCOREVISION_WINDOW_K_PER_VALIDATOR=int(
            getenv("SCOREVISION_WINDOW_K_PER_VALIDATOR", 10)
        ),
        SCOREVISION_WINDOW_DELTA_ABS=float(
            getenv("SCOREVISION_WINDOW_DELTA_ABS", 0.003)
        ),
        SCOREVISION_WINDOW_DELTA_REL=float(
            getenv("SCOREVISION_WINDOW_DELTA_REL", 0.03)
        ),
        SCOREVISION_WINDOW_HALF_LIFE=float(getenv("SCOREVISION_WINDOW_HALF_LIFE", 3.0)),
        SCOREVISION_CENTRAL_VALIDATOR_HOTKEY=getenv(
            "SCOREVISION_CENTRAL_VALIDATOR_HOTKEY",
            "5DFwFpurRFaT5VtjdsATUnRakGhvUdgCghF61457QbWdsnJp",
        ),
        SCOREVISION_PUBLIC_MIN_CHALLENGES=int(getenv("SCOREVISION_PUBLIC_MIN_CHALLENGES", 30)),
        SCOREVISION_PUBLIC_EVAL_WINDOW_DAYS=float(getenv("SCOREVISION_PUBLIC_EVAL_WINDOW_DAYS", 3.0)),
        SCOREVISION_FAILING_TUPLES_URL=_failing_tuples_url(),
        # Runner
        RUNNER_GET_BLOCK_TIMEOUT_S=float(getenv("SUBTENSOR_GET_BLOCK_TIMEOUT_S", 15.0)),
        RUNNER_WAIT_BLOCK_TIMEOUT_S=float(getenv("SUBTENSOR_WAIT_BLOCK_TIMEOUT_S", 15.0)),
        RUNNER_RECONNECT_DELAY_S=float(getenv("SUBTENSOR_RECONNECT_DELAY_S", 5.0)),
        RUNNER_DEFAULT_ELEMENT_TEMPO=int(getenv("SV_DEFAULT_ELEMENT_TEMPO_BLOCKS", 300)),
        RUNNER_PGT_MAX_BBOX_RETRIES=int(getenv("SV_PGT_MAX_BBOX_RETRIES", 3)),
        RUNNER_PGT_MAX_QUALITY_RETRIES=int(getenv("SV_PGT_MAX_QUALITY_RETRIES", 4)),
        # Bittensor
        BLOCKS_PER_DAY=7200,
        # Validator
        VALIDATOR_TAIL_BLOCKS=int(getenv("SCOREVISION_VALIDATOR_TAIL", 28800)),
        VALIDATOR_FALLBACK_UID=int(getenv("SCOREVISION_FALLBACK_UID", 6)),
        # Audit Validator
        AUDIT_SPOTCHECK_MIN_INTERVAL_S=int(getenv("AUDIT_SPOTCHECK_MIN_INTERVAL_S", 7200)),
        AUDIT_SPOTCHECK_MAX_INTERVAL_S=int(getenv("AUDIT_SPOTCHECK_MAX_INTERVAL_S", 14400)),
        AUDIT_SPOTCHECK_THRESHOLD=float(getenv("AUDIT_SPOTCHECK_THRESHOLD", 0.95)),
        AUDIT_COMMIT_MAX_RETRIES=int(getenv("AUDIT_COMMIT_MAX_RETRIES", 3)),
        AUDIT_COMMIT_RETRY_DELAY_S=float(getenv("AUDIT_COMMIT_RETRY_DELAY_S", 2.0)),
        # Private Track
        PRIVATE_CHALLENGE_INTERVAL_S=int(getenv("PRIVATE_CHALLENGE_INTERVAL_S", 1800)),
        PRIVATE_SPOTCHECK_INTERVAL_S=int(getenv("PRIVATE_SPOTCHECK_INTERVAL_S", 18000)),
        PRIVATE_MINER_TIMEOUT_S=float(getenv("PRIVATE_MINER_TIMEOUT_S", 30.0)),
        # Validator downloads the clip before sending it to miners: warms the CDN cache and
        # skips clips the origin cannot serve in full within this budget. 0 disables.
        PRIVATE_CLIP_WARMUP_TIMEOUT_S=float(getenv("PRIVATE_CLIP_WARMUP_TIMEOUT_S", 20.0)),
        PRIVATE_GT_API_URL=getenv("PRIVATE_GT_API_URL", ""),
        PRIVATE_R2_RESULTS_PREFIX=getenv("PRIVATE_R2_RESULTS_PREFIX", "privatevision_results"),
        PRIVATE_R2_PUBLIC_INDEX_URL=getenv("PRIVATE_R2_PUBLIC_INDEX_URL", ""),
        PRIVATE_RESPONSES_R2_BUCKET=getenv("PRIVATE_RESPONSES_R2_BUCKET", ""),
        PRIVATE_RESPONSES_R2_ACCOUNT_ID=getenv("PRIVATE_RESPONSES_R2_ACCOUNT_ID", ""),
        PRIVATE_RESPONSES_R2_WRITE_ACCESS_KEY_ID=getenv("PRIVATE_RESPONSES_R2_WRITE_ACCESS_KEY_ID", ""),
        PRIVATE_RESPONSES_R2_WRITE_SECRET_ACCESS_KEY=getenv("PRIVATE_RESPONSES_R2_WRITE_SECRET_ACCESS_KEY", ""),
        PRIVATE_RESPONSES_R2_READ_ACCESS_KEY_ID=getenv("PRIVATE_RESPONSES_R2_READ_ACCESS_KEY_ID", ""),
        PRIVATE_RESPONSES_R2_READ_SECRET_ACCESS_KEY=getenv("PRIVATE_RESPONSES_R2_READ_SECRET_ACCESS_KEY", ""),
        PRIVATE_RESPONSES_R2_PREFIX=getenv("PRIVATE_RESPONSES_R2_PREFIX", "private_responses"),
        PRIVATE_AUDIT_EXPORT_INTERVAL_BLOCKS=int(getenv("PRIVATE_AUDIT_EXPORT_INTERVAL_BLOCKS", 7200)),
        PRIVATE_AUDIT_EXPORT_POLL_INTERVAL_S=int(getenv("PRIVATE_AUDIT_EXPORT_POLL_INTERVAL_S", 60)),
        PRIVATE_AUDIT_EXPORT_PREFIX=getenv("PRIVATE_AUDIT_EXPORT_PREFIX", "manako/audit"),
        PRIVATE_AUDIT_MANIFEST_INDEX_URL=getenv(
            "PRIVATE_AUDIT_MANIFEST_INDEX_URL",
            "https://turbo.scoredata.me/manifest/index.json",
        ),
        PRIVATE_AUDIT_TEMPO=int(getenv("PRIVATE_AUDIT_TEMPO", 100)),
        PRIVATE_AUDIT_MIN_SAMPLES=int(getenv("PRIVATE_AUDIT_MIN_SAMPLES", 30)),
        PRIVATE_GHCR_NAMESPACE=getenv("PRIVATE_GHCR_NAMESPACE", "scorevision"),
        PRIVATE_DOCKER_TIMEOUT_S=float(getenv("PRIVATE_DOCKER_TIMEOUT_S", 300.0)),
        PRIVATE_SPOTCHECK_MATCH_THRESHOLD=float(getenv("PRIVATE_SPOTCHECK_MATCH_THRESHOLD", 0.98)),
        BLACKLIST_API_URL=getenv("BLACKLIST_API_URL", ""),
        PRIVATE_SPOTCHECK_API_URL=getenv("PRIVATE_SPOTCHECK_API_URL", ""),
        PRIVATE_FRAME_RATE=int(getenv("PRIVATE_FRAME_RATE", 25)),
        PRIVATE_MIN_ACTIONS_FOR_CHALLENGE=int(getenv("PRIVATE_MIN_ACTIONS_FOR_CHALLENGE", 3)),
        PRIVATE_AUDIT_SPOTCHECK_MIN_INTERVAL_S=int(getenv("PRIVATE_AUDIT_SPOTCHECK_MIN_INTERVAL_S", 172800)),
        PRIVATE_AUDIT_SPOTCHECK_MAX_INTERVAL_S=int(getenv("PRIVATE_AUDIT_SPOTCHECK_MAX_INTERVAL_S", 259200)),
        PRIVATE_MINER_RESPONSES_API_URL=getenv("PRIVATE_MINER_RESPONSES_API_URL", ""),
        PRIVATE_BENCHMARK_R2_PREFIX=getenv("PRIVATE_BENCHMARK_R2_PREFIX", "private_benchmark"),
        # Benchmark
        BENCHMARK_VERSION=int(getenv("BENCHMARK_VERSION", 1)),
        BENCHMARK_PRECISION_RECALL_THRESHOLDS=int(getenv("BENCHMARK_PRECISION_RECALL_THRESHOLDS", 200)),
        BENCHMARK_AP_INTERPOLATION_POINTS=int(getenv("BENCHMARK_AP_INTERPOLATION_POINTS", 11)),
        BENCHMARK_MAX_VIDEO_DURATION_MINUTES=int(getenv("BENCHMARK_MAX_VIDEO_DURATION_MINUTES", 120)),
        SCOREVISION_WINNERS_INDEX_URL=getenv(
            "SCOREVISION_WINNERS_INDEX_URL",
            "https://turbo.scoredata.me/manako/winners/index.json",
        ),
        CHECKER_R2_BUCKET=getenv("CHECKER_R2_BUCKET", ""),
        CHECKER_R2_ACCOUNT_ID=getenv("CHECKER_R2_ACCOUNT_ID", ""),
        CHECKER_R2_WRITE_ACCESS_KEY_ID=getenv("CHECKER_R2_WRITE_ACCESS_KEY_ID", ""),
        CHECKER_R2_WRITE_SECRET_ACCESS_KEY=getenv("CHECKER_R2_WRITE_SECRET_ACCESS_KEY", ""),
        CHECKER_R2_CONCURRENCY=int(getenv("CHECKER_R2_CONCURRENCY", shared_r2_concurrency)),
        CHECKER_R2_BUCKET_PUBLIC_URL=getenv("CHECKER_R2_BUCKET_PUBLIC_URL", ""),
        CHECKER_R2_RESULTS_PREFIX=getenv("CHECKER_R2_RESULTS_PREFIX", "manako/compliances"),
        CHECKER_INTERVAL_BLOCKS=int(getenv("CHECKER_INTERVAL_BLOCKS", 360)),
        CHECKER_POLL_INTERVAL_S=int(getenv("CHECKER_POLL_INTERVAL_S", 60)),
        CHECKER_CHALLENGES_PER_TARGET=int(getenv("CHECKER_CHALLENGES_PER_TARGET", 10)),
        CHECKER_IOU_MATCH_THRESHOLD=float(getenv("CHECKER_IOU_MATCH_THRESHOLD", 0.95)),
        CHECKER_OUTPUT_DRIFT_MAX_MISSING=int(getenv("CHECKER_OUTPUT_DRIFT_MAX_MISSING", 2)),
        CHECKER_OUTPUT_DRIFT_MAX_EXTRA=int(getenv("CHECKER_OUTPUT_DRIFT_MAX_EXTRA", 2)),
        CHECKER_OUTPUT_DRIFT_MIN_MATCHED_IOU=float(getenv("CHECKER_OUTPUT_DRIFT_MIN_MATCHED_IOU", 0.90)),
        CHECKER_OUTPUT_DRIFT_MAX_PER_TARGET=int(getenv("CHECKER_OUTPUT_DRIFT_MAX_PER_TARGET", 2)),
        CHECKER_LATENCY_P95_MS=float(getenv("CHECKER_LATENCY_P95_MS", 100.0)),
        CHECKER_LATENCY_TOLERANCE_MS=float(getenv("CHECKER_LATENCY_TOLERANCE_MS", 10.0)),
        CHECKER_LATENCY_FAIL_STREAK_THRESHOLD=int(getenv("CHECKER_LATENCY_FAIL_STREAK_THRESHOLD", 3)),
        CHECKER_MAX_MODEL_BYTES=int(getenv("CHECKER_MAX_MODEL_BYTES", 31457280)),
        CHECKER_RUNTIME_MEMORY_BYTES=int(getenv("CHECKER_RUNTIME_MEMORY_BYTES", 8589934592)),
        CHECKER_RUNTIME_CPU_SECONDS=int(getenv("CHECKER_RUNTIME_CPU_SECONDS", 30)),
        CHECKER_RUNTIME_WALL_TIMEOUT_S=int(getenv("CHECKER_RUNTIME_WALL_TIMEOUT_S", 45)),
        # Path to the run-signing key: a root-only file, never an env variable.
        # Read-only conformity token, owner side only: lets the final checker
        # enumerate runs from the bucket instead of trusting a mutable index.
        CHECKER_R2_READ_ACCESS_KEY_ID=getenv("CHECKER_R2_READ_ACCESS_KEY_ID", ""),
        CHECKER_R2_READ_SECRET_ACCESS_KEY=getenv("CHECKER_R2_READ_SECRET_ACCESS_KEY", ""),
        # Run signing wallet, resolved like the signer does. Leave the hotkey
        # empty to run unsigned.
        CHECKER_SIGNING_WALLET=getenv("CHECKER_SIGNING_WALLET", ""),
        CHECKER_SIGNING_HOTKEY=getenv("CHECKER_SIGNING_HOTKEY", ""),
        # ss58 address the final checker expects on every signed run.
        LATENCY_LOOP_HOTKEY=getenv("LATENCY_LOOP_HOTKEY", ""),
        FINAL_CHECKER_OUTPUT_KEY=getenv(
            "FINAL_CHECKER_OUTPUT_KEY", "manako/conformity/failing_tuples.json"
        ),
        FINAL_CHECKER_STATE_KEY=getenv(
            "FINAL_CHECKER_STATE_KEY", "manako/conformity/latency_state.json"
        ),
        FINAL_CHECKER_POLL_INTERVAL_S=int(getenv("FINAL_CHECKER_POLL_INTERVAL_S", 300)),
    )
