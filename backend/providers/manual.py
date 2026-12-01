"""通用远程/Docker Worker 与自定义 Webhook 算力驱动。

适用场景：
1. 本地或自建 8GB NVIDIA GPU 服务器手动/常驻启动 Worker。
2. 通过自定义 Webhook 对接 Vast.ai、Modal、云函数、阿里云函数计算或 Wake-on-LAN。
"""

from __future__ import annotations

from typing import Any

import httpx

from backend.providers.base import ComputeProvider, ComputeStatus


class ManualWebhookProvider(ComputeProvider):
    """无绑定厂商的通用算力适配器。"""

    provider_name = "manual"

    def __init__(
        self,
        *,
        start_webhook_url: str = "",
        stop_webhook_url: str = "",
        status_webhook_url: str = "",
        webhook_header_name: str = "Authorization",
        webhook_secret: str = "",
        http_client: httpx.Client | None = None,
    ) -> None:
        self._start_url = start_webhook_url.strip()
        self._stop_url = stop_webhook_url.strip()
        self._status_url = status_webhook_url.strip()
        self._header_name = (webhook_header_name or "Authorization").strip()
        self._secret = webhook_secret.strip()
        self._http = http_client

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._secret:
            headers[self._header_name] = self._secret
        return headers

    def _request(self, method: str, url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        client = self._http or httpx.Client(timeout=20.0)
        try:
            resp = client.request(method, url, headers=self._headers(), json=payload)
            resp.raise_for_status()
            try:
                data = resp.json()
                return data if isinstance(data, dict) else {"raw": resp.text}
            except ValueError:
                return {"raw": resp.text}
        finally:
            if self._http is None:
                client.close()

    def start(self) -> ComputeStatus:
        if not self._start_url:
            return ComputeStatus(
                provider=self.provider_name,
                state="starting",
                detail="当前为手动 Worker 模式（未配置开机 Webhook），请启动本地或云端 GPU Worker 接入控制面",
            )
        data = self._request("POST", self._start_url, {"action": "start"})
        return ComputeStatus(
            provider=self.provider_name,
            state=str(data.get("state") or "starting"),
            instance_id=str(data.get("instance_id") or ""),
            gpu_name=str(data.get("gpu_name") or ""),
            detail=str(data.get("detail") or "已触发自定义开机 Webhook，等待 GPU Worker 上线"),
        )

    def stop(self) -> ComputeStatus:
        if not self._stop_url:
            return ComputeStatus(
                provider=self.provider_name,
                state="stopped",
                detail="未配置关机 Webhook，已标记算力释放（若使用手动节点请自行停止容器）",
            )
        data = self._request("POST", self._stop_url, {"action": "stop"})
        return ComputeStatus(
            provider=self.provider_name,
            state=str(data.get("state") or "stopped"),
            instance_id=str(data.get("instance_id") or ""),
            detail=str(data.get("detail") or "已触发自定义关机 Webhook 释放 GPU"),
        )

    def status(self) -> ComputeStatus:
        if not self._status_url:
            return ComputeStatus(
                provider=self.provider_name,
                state="stopped",
                detail="通用 Worker 模式（状态由已连接 Worker 实时心跳汇报）",
            )
        try:
            data = self._request("GET", self._status_url)
            return ComputeStatus(
                provider=self.provider_name,
                state=str(data.get("state") or "unknown"),
                instance_id=str(data.get("instance_id") or ""),
                gpu_name=str(data.get("gpu_name") or ""),
                detail=str(data.get("detail") or "Webhook 状态查询成功"),
            )
        except Exception as exc:
            return ComputeStatus(
                provider=self.provider_name,
                state="unknown",
                detail=f"状态 Webhook 请求失败: {exc}",
            )

    def test_connection(self) -> dict[str, Any]:
        if not self._status_url and not self._start_url:
            return {
                "ok": True,
                "provider": self.provider_name,
                "state": "ready",
                "detail": "通用远程/Docker Worker 模式就绪，使用 WORKER_TOKEN 即可接入任意 GPU 节点",
            }
        st = self.status() if self._status_url else ComputeStatus(
            provider=self.provider_name,
            state="ready",
            detail="已配置开机/关机 Webhook",
        )
        return {
            "ok": st.state != "unknown",
            "provider": self.provider_name,
            "state": st.state,
            "detail": st.detail,
        }
