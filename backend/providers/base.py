"""GPU 算力提供方抽象基类与状态结构。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ComputeStatus:
    """统一描述外部 GPU 实例状态（与厂商无关）。"""

    provider: str
    state: str  # stopped | starting | running | stopping | unknown
    instance_id: str = ""
    gpu_name: str = ""
    cost_per_hour: float | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ComputeProvider(ABC):
    """算力调度抽象接口，负责按需启动、释放与状态探测。"""

    provider_name: str = "unknown"

    @abstractmethod
    def start(self) -> ComputeStatus:
        """按需启动云端 GPU 实例或触发外部开机钩子。"""

    @abstractmethod
    def stop(self) -> ComputeStatus:
        """释放/停止 GPU 实例以停止计费。"""

    @abstractmethod
    def status(self) -> ComputeStatus:
        """查询远端实例当前状态。"""

    def test_connection(self) -> dict[str, Any]:
        """探测 Provider 凭证与配置是否有效。"""
        st = self.status()
        return {
            "ok": st.state != "unknown",
            "provider": self.provider_name,
            "state": st.state,
            "detail": st.detail,
        }
