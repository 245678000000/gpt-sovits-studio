"""算力 Provider 抽象包（Manual/Webhook、RunPod、AutoDL）。"""

from backend.providers.base import ComputeProvider, ComputeStatus
from backend.providers.factory import build_compute_provider

__all__ = ["ComputeProvider", "ComputeStatus", "build_compute_provider"]
