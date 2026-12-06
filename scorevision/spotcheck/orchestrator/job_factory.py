import hashlib
import secrets
import time

from kubernetes import client as k8s

from scorevision.spotcheck.orchestrator.config import SpotcheckConfig
from scorevision.utils.docker_hub import is_valid_image_digest

CHECKER_PAYLOAD_MOUNT_PATH = "/etc/spotcheck"


def generate_spotcheck_id(hotkey: str, challenge_id: str) -> str:
    salt = secrets.token_hex(8)
    suffix = hashlib.sha256(
        f"{hotkey}-{challenge_id}-{time.time_ns()}-{salt}".encode()
    ).hexdigest()[:12]
    return suffix


def _build_image_reference(image_repo: str, image_tag: str, image_digest: str) -> str:
    del image_tag
    if not is_valid_image_digest(image_digest):
        raise ValueError("a valid sha256 image digest is required")
    return f"{image_repo}@{image_digest}"


def build_miner_job(
    cfg: SpotcheckConfig,
    spotcheck_id: str,
    image_repo: str,
    image_tag: str,
    image_digest: str,
    miner_hotkey: str,
) -> k8s.V1Job:
    if not cfg.disable_miner_auth and not cfg.signing_secret_name:
        raise ValueError("signing_secret_name must be configured when disable_miner_auth is False")

    name = f"spotcheck-miner-{spotcheck_id}"
    image_ref = _build_image_reference(image_repo, image_tag, image_digest)
    labels = {
        "app": "spotcheck",
        "role": "miner",
        "spotcheck-id": spotcheck_id,
        "miner-hotkey": miner_hotkey[:16],
    }

    # BLACKLIST_ENABLED checks validator stake via Subtensor + local wallet, which is
    # intentionally unreachable inside an isolated spotcheck pod; only VERIFY_ENABLED
    # (pure cryptographic signature verification) is toggled by disable_miner_auth.
    miner_env = [
        k8s.V1EnvVar(name="BLACKLIST_ENABLED", value="false"),
        k8s.V1EnvVar(name="BLACKLIST", value="false"),
        k8s.V1EnvVar(name="NETUID", value=str(cfg.netuid)),
    ]
    if cfg.disable_miner_auth:
        miner_env = [
            k8s.V1EnvVar(name="VERIFY_ENABLED", value="false"),
            k8s.V1EnvVar(name="VERIFY", value="false"),
            *miner_env,
        ]

    container = k8s.V1Container(
        name="miner",
        image=image_ref,
        image_pull_policy="Always",
        ports=[k8s.V1ContainerPort(container_port=8000)],
        env=miner_env,
        resources=k8s.V1ResourceRequirements(
            requests={
                "nvidia.com/gpu": "1",
                "cpu": "4",
                "memory": "16Gi",
                "ephemeral-storage": "10Gi",
            },
            limits={
                "nvidia.com/gpu": "1",
                "cpu": "14",
                "memory": "180Gi",
                "ephemeral-storage": "50Gi",
            },
        ),
        readiness_probe=k8s.V1Probe(
            http_get=k8s.V1HTTPGetAction(path="/docs", port=8000),
            initial_delay_seconds=10,
            period_seconds=5,
            failure_threshold=50,
        ),
        security_context=k8s.V1SecurityContext(
            run_as_non_root=False,
            allow_privilege_escalation=False,
            read_only_root_filesystem=False,
            capabilities=k8s.V1Capabilities(drop=["ALL"]),
            seccomp_profile=k8s.V1SeccompProfile(type="RuntimeDefault"),
        ),
    )

    pod_spec = k8s.V1PodSpec(
        containers=[container],
        restart_policy="OnFailure",
        automount_service_account_token=False,
        enable_service_links=False,
        image_pull_secrets=[k8s.V1LocalObjectReference(name=cfg.ghcr_secret)],
        tolerations=[
            k8s.V1Toleration(
                key="spotcheck-gpu",
                operator="Equal",
                value="true",
                effect="NoSchedule",
            ),
            k8s.V1Toleration(
                key="nvidia.com/gpu",
                operator="Exists",
                effect="NoSchedule",
            ),
        ],
        node_selector={"spotcheck-role": "gpu-worker"},
    )

    return k8s.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=k8s.V1ObjectMeta(
            name=name,
            namespace=cfg.namespace,
            labels=labels,
        ),
        spec=k8s.V1JobSpec(
            backoff_limit=3,
            active_deadline_seconds=cfg.miner_ready_timeout_s,
            ttl_seconds_after_finished=cfg.job_ttl_after_finished_s,
            template=k8s.V1PodTemplateSpec(
                metadata=k8s.V1ObjectMeta(labels=labels),
                spec=pod_spec,
            ),
        ),
    )


def build_miner_network_policy(
    cfg: SpotcheckConfig,
    spotcheck_id: str,
) -> k8s.V1NetworkPolicy:
    """Restrict untrusted miner pod ingress (checker only) and egress (video-proxy + DNS only)."""
    return k8s.V1NetworkPolicy(
        api_version="networking.k8s.io/v1",
        kind="NetworkPolicy",
        metadata=k8s.V1ObjectMeta(
            name=f"spotcheck-miner-netpol-{spotcheck_id}",
            namespace=cfg.namespace,
            labels={
                "app": "spotcheck",
                "role": "miner-network-policy",
                "spotcheck-id": spotcheck_id,
            },
        ),
        spec=k8s.V1NetworkPolicySpec(
            pod_selector=k8s.V1LabelSelector(
                match_labels={"spotcheck-id": spotcheck_id, "role": "miner"},
            ),
            policy_types=["Ingress", "Egress"],
            ingress=[
                k8s.V1NetworkPolicyIngressRule(
                    _from=[
                        k8s.V1NetworkPolicyPeer(
                            pod_selector=k8s.V1LabelSelector(
                                match_labels={
                                    "spotcheck-id": spotcheck_id,
                                    "role": "checker",
                                }
                            ),
                        )
                    ],
                    ports=[k8s.V1NetworkPolicyPort(protocol="TCP", port=8000)],
                ),
            ],
            egress=[
                k8s.V1NetworkPolicyEgressRule(
                    to=[
                        k8s.V1NetworkPolicyPeer(
                            pod_selector=k8s.V1LabelSelector(match_labels={"app": "video-proxy"}),
                        )
                    ],
                    ports=[k8s.V1NetworkPolicyPort(protocol="TCP", port=80)],
                ),
                k8s.V1NetworkPolicyEgressRule(
                    to=[
                        k8s.V1NetworkPolicyPeer(
                            namespace_selector=k8s.V1LabelSelector(
                                match_labels={"kubernetes.io/metadata.name": "kube-system"}
                            ),
                            pod_selector=k8s.V1LabelSelector(match_labels={"k8s-app": "kube-dns"}),
                        )
                    ],
                    ports=[
                        k8s.V1NetworkPolicyPort(protocol="UDP", port=53),
                        k8s.V1NetworkPolicyPort(protocol="TCP", port=53),
                    ],
                ),
            ],
        ),
    )


def build_miner_service(
    cfg: SpotcheckConfig,
    spotcheck_id: str,
) -> k8s.V1Service:
    name = f"spotcheck-miner-{spotcheck_id}"
    return k8s.V1Service(
        api_version="v1",
        kind="Service",
        metadata=k8s.V1ObjectMeta(
            name=name,
            namespace=cfg.namespace,
            labels={
                "app": "spotcheck",
                "spotcheck-id": spotcheck_id,
            },
        ),
        spec=k8s.V1ServiceSpec(
            type="ClusterIP",
            selector={"spotcheck-id": spotcheck_id, "role": "miner"},
            ports=[k8s.V1ServicePort(port=8000, target_port=8000, protocol="TCP")],
        ),
    )


def build_checker_payload_configmap(
    cfg: SpotcheckConfig,
    spotcheck_id: str,
    ground_truth_json: str,
    original_predictions_json: str = "",
) -> k8s.V1ConfigMap:
    """Store checker payloads in a ConfigMap to avoid Linux 128 KB V1EnvVar E2BIG limits."""
    data = {"ground_truth.json": ground_truth_json}
    if original_predictions_json:
        data["original_predictions.json"] = original_predictions_json
    return k8s.V1ConfigMap(
        api_version="v1",
        kind="ConfigMap",
        metadata=k8s.V1ObjectMeta(
            name=f"spotcheck-payload-{spotcheck_id}",
            namespace=cfg.namespace,
            labels={
                "app": "spotcheck",
                "role": "checker-payload",
                "spotcheck-id": spotcheck_id,
            },
        ),
        data=data,
    )


def build_checker_job(
    cfg: SpotcheckConfig,
    spotcheck_id: str,
    challenge_id: str,
    video_url: str,
    ground_truth_json: str,
    original_score: float,
    miner_hotkey: str,
    groundtruth_type: str = "",
    original_predictions_json: str = "",
    pillar_weights_json: str = "",
    payload_configmap_name: str = "",
) -> k8s.V1Job:
    if not cfg.disable_miner_auth and not cfg.signing_secret_name:
        raise ValueError("signing_secret_name must be configured when disable_miner_auth is False")

    job_name = f"spotcheck-checker-{spotcheck_id}"
    miner_service_url = f"http://spotcheck-miner-{spotcheck_id}:8000"
    labels = {
        "app": "spotcheck",
        "role": "checker",
        "spotcheck-id": spotcheck_id,
        "miner-hotkey": miner_hotkey[:16],
    }

    checker_env = [
        k8s.V1EnvVar(name="MINER_URL", value=miner_service_url),
        k8s.V1EnvVar(name="CHALLENGE_ID", value=challenge_id),
        k8s.V1EnvVar(name="VIDEO_URL", value=video_url),
        k8s.V1EnvVar(name="ORIGINAL_SCORE", value=str(original_score)),
        k8s.V1EnvVar(name="MINER_HOTKEY", value=miner_hotkey),
        k8s.V1EnvVar(name="MATCH_THRESHOLD", value=cfg.match_threshold),
        k8s.V1EnvVar(
            name="PREDICTION_MATCH_THRESHOLD",
            value=cfg.prediction_match_threshold,
        ),
        k8s.V1EnvVar(
            name="REQUIRE_ORIGINAL_PREDICTIONS",
            value="true" if cfg.require_original_predictions else "false",
        ),
        k8s.V1EnvVar(name="MINER_TIMEOUT_S", value=cfg.miner_timeout_s),
        k8s.V1EnvVar(
            name="ALLOWED_VIDEO_DOMAINS",
            value=f"{cfg.allowed_video_domains},video-proxy",
        ),
    ]
    volume_mounts: list[k8s.V1VolumeMount] = []
    volumes: list[k8s.V1Volume] = []

    if payload_configmap_name:
        checker_env.append(
            k8s.V1EnvVar(
                name="GROUND_TRUTH_FILE",
                value=f"{CHECKER_PAYLOAD_MOUNT_PATH}/ground_truth.json",
            )
        )
        if original_predictions_json:
            checker_env.append(
                k8s.V1EnvVar(
                    name="ORIGINAL_PREDICTIONS_FILE",
                    value=f"{CHECKER_PAYLOAD_MOUNT_PATH}/original_predictions.json",
                )
            )
        volume_mounts.append(
            k8s.V1VolumeMount(
                name="spotcheck-payload",
                mount_path=CHECKER_PAYLOAD_MOUNT_PATH,
                read_only=True,
            )
        )
        volumes.append(
            k8s.V1Volume(
                name="spotcheck-payload",
                config_map=k8s.V1ConfigMapVolumeSource(name=payload_configmap_name),
            )
        )
    else:
        checker_env.append(k8s.V1EnvVar(name="GROUND_TRUTH_JSON", value=ground_truth_json))
        if original_predictions_json:
            checker_env.append(
                k8s.V1EnvVar(name="ORIGINAL_PREDICTIONS_JSON", value=original_predictions_json)
            )

    if groundtruth_type:
        checker_env.append(k8s.V1EnvVar(name="GROUNDTRUTH_TYPE", value=groundtruth_type))
        if groundtruth_type.strip().lower() == "tcg_grading":
            checker_env.append(k8s.V1EnvVar(name="IMAGE_URL", value=video_url))
    if pillar_weights_json:
        checker_env.append(k8s.V1EnvVar(name="PILLAR_WEIGHTS_JSON", value=pillar_weights_json))
    if not cfg.disable_miner_auth:
        checker_env.append(k8s.V1EnvVar(name="REQUIRE_SIGNING_KEYPAIR", value="true"))
    if cfg.signing_secret_name:
        checker_env.append(
            k8s.V1EnvVar(
                name="SPOTCHECK_SIGNING_SEED",
                value_from=k8s.V1EnvVarSource(
                    secret_key_ref=k8s.V1SecretKeySelector(
                        name=cfg.signing_secret_name,
                        key="seed",
                    )
                ),
            )
        )

    container = k8s.V1Container(
        name="checker",
        image=cfg.runner_image,
        env=checker_env,
        volume_mounts=volume_mounts or None,
        resources=k8s.V1ResourceRequirements(
            requests={"cpu": "1", "memory": "2Gi"},
            limits={"cpu": "2", "memory": "4Gi"},
        ),
        security_context=k8s.V1SecurityContext(
            run_as_non_root=True,
            run_as_user=1000,
            allow_privilege_escalation=False,
            read_only_root_filesystem=True,
            capabilities=k8s.V1Capabilities(drop=["ALL"]),
            seccomp_profile=k8s.V1SeccompProfile(type="RuntimeDefault"),
        ),
    )

    pod_spec = k8s.V1PodSpec(
        containers=[container],
        volumes=volumes or None,
        restart_policy="Never",
        automount_service_account_token=False,
        enable_service_links=False,
        node_selector={"spotcheck-role": "system"},
        image_pull_secrets=[k8s.V1LocalObjectReference(name=cfg.runner_image_secret)],
        affinity=k8s.V1Affinity(
            pod_anti_affinity=k8s.V1PodAntiAffinity(
                required_during_scheduling_ignored_during_execution=[
                    k8s.V1PodAffinityTerm(
                        label_selector=k8s.V1LabelSelector(
                            match_labels={"role": "miner"},
                        ),
                        topology_key="kubernetes.io/hostname",
                    ),
                ],
            ),
        ),
    )

    return k8s.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=k8s.V1ObjectMeta(
            name=job_name,
            namespace=cfg.namespace,
            labels=labels,
        ),
        spec=k8s.V1JobSpec(
            backoff_limit=0,
            active_deadline_seconds=cfg.job_active_deadline_s,
            ttl_seconds_after_finished=cfg.job_ttl_after_finished_s,
            template=k8s.V1PodTemplateSpec(
                metadata=k8s.V1ObjectMeta(labels=labels),
                spec=pod_spec,
            ),
        ),
    )
