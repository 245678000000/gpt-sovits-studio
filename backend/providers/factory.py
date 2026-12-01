"""算力 Provider 工厂：按当前配置与私密凭据构建对应驱动实例。"""

from __future__ import annotations

from typing import Any

from backend.config import SecretStore
from backend.providers.autodl import AutoDLProvider
from backend.providers.base import ComputeProvider
from backend.providers.manual import ManualWebhookProvider
from backend.providers.runpod import RunPodProvider


def build_compute_provider(settings: dict[str, Any], secrets: SecretStore) -> ComputeProvider:
    compute_cfg = settings.get("compute", {})
    provider_type = compute_cfg.get("provider", "manual")

    if provider_type == "runpod":
        cfg = compute_cfg.get("runpod", {})
        return RunPodProvider(
            api_key=str(secrets.get("runpod_api_key", "")),
            pod_id=str(cfg.get("pod_id", "")),
            gpu_count=int(cfg.get("gpu_count", 1)),
            api_base_url=str(cfg.get("api_base_url", "https://api.runpod.io/graphql")),
        )

    if provider_type == "autodl":
        cfg = compute_cfg.get("autodl", {})
        return AutoDLProvider(
            api_token=str(secrets.get("autodl_api_token", "")),
            instance_uuid=str(cfg.get("instance_uuid", "")),
            api_base_url=str(cfg.get("api_base_url", "https://www.autodl.com/api/v1")),
        )

    cfg = compute_cfg.get("manual", {})
    return ManualWebhookProvider(
        start_webhook_url=str(cfg.get("start_webhook_url", "")),
        stop_webhook_url=str(cfg.get("stop_webhook_url", "")),
        status_webhook_url=str(cfg.get("status_webhook_url", "")),
        webhook_header_name=str(cfg.get("webhook_header_name", "Authorization")),
        webhook_secret=str(secrets.get("manual_webhook_secret", "")),
    )
