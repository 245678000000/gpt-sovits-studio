"""RunPod GraphQL API 按需启停算力驱动。"""

from __future__ import annotations

from typing import Any

import httpx

from backend.providers.base import ComputeProvider, ComputeStatus


class RunPodProvider(ComputeProvider):
    """通过 RunPod GraphQL 控制指定 Pod 的按需启动（podResume）与释放（podStop）。"""

    provider_name = "runpod"

    def __init__(
        self,
        *,
        api_key: str,
        pod_id: str,
        gpu_count: int = 1,
        api_base_url: str = "https://api.runpod.io/graphql",
        http_client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._pod_id = pod_id.strip()
        self._gpu_count = max(1, int(gpu_count or 1))
        self._api_url = (api_base_url or "https://api.runpod.io/graphql").strip()
        self._http = http_client

    def _ensure_configured(self) -> None:
        if not self._api_key or not self._pod_id:
            raise ValueError("RunPod 需要配置 API Key 与 Pod ID")

    def _graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        self._ensure_configured()
        client = self._http or httpx.Client(timeout=25.0)
        try:
            resp = client.post(
                self._api_url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json={"query": query, "variables": variables or {}},
            )
            resp.raise_for_status()
            payload = resp.json()
            if payload.get("errors"):
                msg = "; ".join(str(e.get("message", e)) for e in payload["errors"])
                raise RuntimeError(f"RunPod API 返回错误: {msg}")
            return payload.get("data") or {}
        finally:
            if self._http is None:
                client.close()

    @staticmethod
    def _map_status(desired_status: str) -> str:
        upper = (desired_status or "").upper()
        if upper == "RUNNING":
            return "running"
        if upper in ("EXITED", "STOPPED", "TERMINATED"):
            return "stopped"
        if upper in ("CREATED", "STARTING", "RESTARTING"):
            return "starting"
        return "unknown"

    def start(self) -> ComputeStatus:
        mutation = """
        mutation PodResume($podId: String!, $gpuCount: Int!) {
            podResume(input: { podId: $podId, gpuCount: $gpuCount }) {
                id
                desiredStatus
                costPerHr
            }
        }
        """
        data = self._graphql(mutation, {"podId": self._pod_id, "gpuCount": self._gpu_count})
        pod = data.get("podResume") or {}
        return ComputeStatus(
            provider=self.provider_name,
            state="starting",
            instance_id=str(pod.get("id") or self._pod_id),
            cost_per_hour=float(pod["costPerHr"]) if pod.get("costPerHr") is not None else None,
            detail="已向 RunPod 发送开机指令，等待容器拉起 Worker",
        )

    def stop(self) -> ComputeStatus:
        mutation = """
        mutation PodStop($podId: String!) {
            podStop(input: { podId: $podId }) {
                id
                desiredStatus
            }
        }
        """
        data = self._graphql(mutation, {"podId": self._pod_id})
        pod = data.get("podStop") or {}
        return ComputeStatus(
            provider=self.provider_name,
            state="stopped",
            instance_id=str(pod.get("id") or self._pod_id),
            detail="已向 RunPod 发送停止指令，GPU 算力已释放",
        )

    def status(self) -> ComputeStatus:
        try:
            query = """
            query PodStatus($podId: String!) {
                pod(input: { podId: $podId }) {
                    id
                    name
                    desiredStatus
                    costPerHr
                    machine { gpuDisplayName }
                }
            }
            """
            data = self._graphql(query, {"podId": self._pod_id})
            pod = data.get("pod") or {}
            if not pod:
                return ComputeStatus(
                    provider=self.provider_name,
                    state="unknown",
                    instance_id=self._pod_id,
                    detail="未找到对应 RunPod 实例",
                )
            gpu_name = (pod.get("machine") or {}).get("gpuDisplayName") or ""
            return ComputeStatus(
                provider=self.provider_name,
                state=self._map_status(str(pod.get("desiredStatus", ""))),
                instance_id=str(pod.get("id") or self._pod_id),
                gpu_name=str(gpu_name),
                cost_per_hour=float(pod["costPerHr"]) if pod.get("costPerHr") is not None else None,
                detail=f"RunPod 实例 {pod.get('name') or self._pod_id} 状态: {pod.get('desiredStatus')}",
            )
        except Exception as exc:
            return ComputeStatus(
                provider=self.provider_name,
                state="unknown",
                instance_id=self._pod_id,
                detail=f"RunPod 状态查询失败: {exc}",
            )
