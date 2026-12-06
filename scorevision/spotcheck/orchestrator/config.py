import os
from dataclasses import dataclass, field

DEFAULT_AUDIT_R2_PREFIX = "manako/audit_private_container_spotcheck"


@dataclass(frozen=True)
class SpotcheckConfig:
    namespace: str
    runner_image: str
    ghcr_secret: str
    ghcr_token: str
    runner_image_secret: str
    match_threshold: str
    miner_timeout_s: str
    job_active_deadline_s: int
    job_ttl_after_finished_s: int
    spotcheck_api_url: str
    gt_api_url: str
    blacklist_api_url: str
    netuid: int
    subtensor_network: str
    allowed_video_domains: str
    max_image_size_gb: float
    miner_ready_timeout_s: int
    max_spotcheck_retries: int
    max_spotchecks_per_run: int
    auth_token: str
    test_mode: bool
    audit_r2_bucket: str = ""
    audit_r2_account_id: str = ""
    audit_r2_access_key_id: str = ""
    audit_r2_secret_access_key: str = field(default="", repr=False)
    audit_r2_prefix: str = DEFAULT_AUDIT_R2_PREFIX


def _first_env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def load_config() -> SpotcheckConfig:
    audit_prefix = (
        _first_env("SPOTCHECK_AUDIT_R2_PREFIX").strip("/").strip()
        or DEFAULT_AUDIT_R2_PREFIX
    )
    return SpotcheckConfig(
        namespace=os.environ.get("SPOTCHECK_NAMESPACE", "spotcheck"),
        runner_image=os.environ["RUNNER_IMAGE"],
        ghcr_secret=os.environ.get("GHCR_SECRET", "ghcr-creds"),
        ghcr_token=os.environ.get("GHCR_TOKEN", ""),
        runner_image_secret=os.environ.get("RUNNER_IMAGE_SECRET", "manakoai-registry"),
        match_threshold=os.environ.get("MATCH_THRESHOLD", "0.98"),
        miner_timeout_s=os.environ.get("MINER_TIMEOUT_S", "30"),
        job_active_deadline_s=int(os.environ.get("JOB_ACTIVE_DEADLINE_S", "600")),
        job_ttl_after_finished_s=int(os.environ.get("JOB_TTL_AFTER_FINISHED_S", "300")),
        spotcheck_api_url=os.environ["SPOTCHECK_API_URL"],
        gt_api_url=os.environ["GT_API_URL"],
        blacklist_api_url=os.environ["BLACKLIST_API_URL"],
        netuid=int(os.environ.get("NETUID", "44")),
        subtensor_network=os.environ.get("SUBTENSOR_NETWORK", "finney"),
        allowed_video_domains=os.environ.get("ALLOWED_VIDEO_DOMAINS", "scoredata.me"),
        max_image_size_gb=float(os.environ.get("MAX_IMAGE_SIZE_GB", "30")),
        miner_ready_timeout_s=int(os.environ.get("MINER_READY_TIMEOUT_S", "720")),
        max_spotcheck_retries=int(os.environ.get("MAX_SPOTCHECK_RETRIES", "2")),
        max_spotchecks_per_run=int(os.environ.get("MAX_SPOTCHECKS_PER_RUN", "20")),
        auth_token=os.environ["SPOTCHECK_AUTH_TOKEN"],
        test_mode=os.environ.get("TEST_MODE", "").lower() in ("1", "true", "yes"),
        audit_r2_bucket=_first_env(
            "SPOTCHECK_AUDIT_R2_BUCKET",
            "AUDIT_R2_BUCKET",
            "SCOREVISION_BUCKET",
            "R2_BUCKET",
        ),
        audit_r2_account_id=_first_env(
            "SPOTCHECK_AUDIT_R2_ACCOUNT_ID",
            "AUDIT_R2_ACCOUNT_ID",
            "CENTRAL_R2_ACCOUNT_ID",
            "R2_ACCOUNT_ID",
        ),
        audit_r2_access_key_id=_first_env(
            "SPOTCHECK_AUDIT_R2_WRITE_ACCESS_KEY_ID",
            "AUDIT_R2_WRITE_ACCESS_KEY_ID",
            "CENTRAL_R2_WRITE_ACCESS_KEY_ID",
            "R2_WRITE_ACCESS_KEY_ID",
        ),
        audit_r2_secret_access_key=_first_env(
            "SPOTCHECK_AUDIT_R2_WRITE_SECRET_ACCESS_KEY",
            "AUDIT_R2_WRITE_SECRET_ACCESS_KEY",
            "CENTRAL_R2_WRITE_SECRET_ACCESS_KEY",
            "R2_WRITE_SECRET_ACCESS_KEY",
        ),
        audit_r2_prefix=audit_prefix,
    )
