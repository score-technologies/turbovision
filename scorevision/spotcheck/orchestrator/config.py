import os
from dataclasses import dataclass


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
    enable_network_policy: bool = True
    disable_miner_auth: bool = True
    signing_secret_name: str = ""
    prediction_match_threshold: str = "0.85"
    require_original_predictions: bool = False


def load_config() -> SpotcheckConfig:
    disable_miner_auth = os.environ.get("SPOTCHECK_DISABLE_MINER_AUTH", "true").lower() in (
        "1",
        "true",
        "yes",
    )
    signing_secret_name = os.environ.get("SPOTCHECK_SIGNING_SECRET", "").strip()
    if not disable_miner_auth and not signing_secret_name:
        raise ValueError(
            "SPOTCHECK_SIGNING_SECRET must be set when SPOTCHECK_DISABLE_MINER_AUTH=false"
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
        enable_network_policy=os.environ.get("ENABLE_MINER_NETWORK_POLICY", "true").lower()
        in ("1", "true", "yes"),
        disable_miner_auth=disable_miner_auth,
        signing_secret_name=signing_secret_name,
        prediction_match_threshold=os.environ.get("PREDICTION_MATCH_THRESHOLD", "0.85"),
        require_original_predictions=os.environ.get("REQUIRE_ORIGINAL_PREDICTIONS", "false").lower()
        in ("1", "true", "yes"),
    )
