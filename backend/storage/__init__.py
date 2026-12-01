"""统一存储后端包（Local / S3-R2-OSS / Google Drive）。"""

from backend.storage.base import StorageBackend, StorageObject, normalize_storage_key
from backend.storage.factory import StorageManager

__all__ = ["StorageBackend", "StorageObject", "StorageManager", "normalize_storage_key"]
