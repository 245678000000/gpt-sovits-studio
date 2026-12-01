"""AutoDL 云 GPU 按需开关机驱动。"""

from __future__ import annotations

from typing import Any

import httpx

from backend.providers.base import ComputeProvider, ComputeStatus


class AutoDLProvider(ComputeProvider):
    """通过 AutoDL OpenAPI 按实例 UUID 执行开机、关机与状态查询。"""

    provider_name = "autodl"

    def __init__(
        self,
        *,
        api_token: str,
        instance_uuid: str,
        api_base_url: str = "https://www.autodl.com/api/v1",
        http_client: httpx.Client | None = None,
    ) -> None:
        self._token = api_token.strip()
        self._instance_uuid = instance_uuid.strip()
        self._base_url = (api_base_url or "https://www.autodl.com/api/v1").rstrip("/")
        self._http = http_client

    def _ensure_configured(self) -> None:
        if not self._token or not self._instance_uuid:
            raise ValueError("AutoDL 需要配置 API Token 与实例 UUID")

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        self._ensure_configured()
        client = self._http or httpx.Client(timeout=25.0)
        try:
            resp = client.request(
                method,
                f"{self._base_url}{path}",
                headers={
                    "Authorization": self._token,
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            code = data.get("code")
            if code not in (None, "Success", 0, "0"):
                raise RuntimeError(f"AutoDL 返回错误 ({code}): {data.get('msg') or data}")
            return data.get("data") or {}
        finally:
            if self._http is None:
                client.close()

    @staticmethod
    def _map_status(raw_status: str) -> str:
        lower = (raw_status or "").lower()
        if lower in ("running", "active"):
            return "running"
        if lower in ("starting", "creating", "booting"):
            return "starting"
        if lower in ("shutdown", "stopped", "shutoff", "exited"):
            return "stopped"
        if lower in ("stopping", "shutting_down"):
            return "stopping"
        return "unknown"

    def start(self) -> ComputeStatus:
        self._call("POST", "/dev/instance/power_on", {"instance_uuid": self._instance_uuid})
        return ComputeStatus(
            provider=self.provider_name,
            state="starting",
            instance_id=self._instance_uuid,
            detail="已向 AutoDL 发送开机指令，等待实例启动并连接 Worker",
        )

    def stop(self) -> ComputeStatus:
        self._call("POST", "/dev/instance/power_off", {"instance_uuid": self._instance_uuid})
        return ComputeStatus(
            provider=self.provider_name,
            state="stopped",
            instance_id=self._instance_uuid,
            detail="已向 AutoDL 发送关机指令，GPU 算力已释放",
        )

    def status(self) -> ComputeStatus:
        try:
            data = self._call(
                "POST",
                "/dev/instance/list",
                {"instance_uuid": self._instance_uuid, "page_index": 1, "page_size": 10},
            )
            items = data.get("list") or []
            matched = next((x for x in items if x.get("uuid") == self._instance_uuid), items[0] if items else None)
            if not matched:
                return ComputeStatus(
                    provider=self.provider_name,
                    state="unknown",
                    instance_id=self._instance_uuid,
                    detail="未查找到对应 AutoDL 实例",
                )
            return ComputeStatus(
                provider=self.provider_name,
                state=self._map_status(str(matched.get("status", ""))),
                instance_id=self._instance_uuid,
                gpu_name=str(matched.get("gpu_name") or ""),
                detail=f"AutoDL 实例状态: {matched.get('status')}",
            )
        except Exception as exc:
            return ComputeStatus(
                provider=self.provider_name,
                state="unknown",
                instance_id=self._instance_uuid,
                detail=f"AutoDL 状态查询失败: {exc}",
            )
