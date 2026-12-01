"""存储后端抽象协议、安全 Key 校验与模型权重识别。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StorageObject:
    """存储层中单个对象的统一元数据视图。"""

    key: str
    size: int = 0
    modified_at: str = ""
    etag: str = ""
    content_type: str = "application/octet-stream"


def normalize_storage_key(key: str) -> str:
    """规范化对象 Key 并严防路径穿越攻击。"""
    cleaned = (key or "").replace("\\", "/").strip().lstrip("/")
    if not cleaned:
        raise ValueError("存储对象 Key 不能为空")
    parts = [p for p in cleaned.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"非法存储对象路径: {key}")
    return "/".join(parts)


def classify_model_object(obj: StorageObject) -> dict[str, Any] | None:
    """识别 models/ 目录下的 GPT-SoVITS 权重文件（.ckpt 为 GPT，.pth 为 SoVITS）。"""
    lower = obj.key.lower()
    if lower.endswith(".ckpt"):
        model_kind = "gpt"
    elif lower.endswith(".pth"):
        model_kind = "sovits"
    else:
        return None
    filename = obj.key.rsplit("/", 1)[-1]
    return {
        "key": obj.key,
        "name": filename,
        "kind": model_kind,
        "size": obj.size,
        "modified_at": obj.modified_at,
    }


class StorageBackend(ABC):
    """统一存储接口，屏蔽本地卷、S3/R2 与 Google Drive 差异。"""

    backend_name: str = "unknown"

    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> StorageObject:
        """上传字节数据并覆盖同名 Key。"""

    @abstractmethod
    def get_bytes(self, key: str) -> bytes:
        """读取对象完整字节内容；不存在时抛出 FileNotFoundError。"""

    @abstractmethod
    def delete(self, key: str) -> bool:
        """删除指定对象，存在并删除返回 True。"""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """检查对象是否存在。"""

    @abstractmethod
    def list_prefix(self, prefix: str = "") -> list[StorageObject]:
        """按前缀列出全部对象（用于扫描模型权重与资产同步）。"""

    def presign_get(self, key: str, expires_seconds: int = 900) -> str | None:
        """若驱动支持直连预签名下载（如 S3/R2），返回 URL；否则返回 None 由控制面流式中转。"""
        return None

    def presign_put(
        self,
        key: str,
        content_type: str = "application/octet-stream",
        expires_seconds: int = 900,
    ) -> str | None:
        """若驱动支持直连预签名上传（如 S3/R2），返回 URL；否则返回 None 由控制面流式中转。"""
        return None

    @abstractmethod
    def test_connection(self) -> dict[str, Any]:
        """探测存储连通性与基础空间状态。"""
