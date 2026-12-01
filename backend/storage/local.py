"""VPS 本地持久化卷存储驱动（零外部依赖，适合开箱即用或离线兜底）。"""

from __future__ import annotations

import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.storage.base import StorageBackend, StorageObject, normalize_storage_key


class LocalStorageBackend(StorageBackend):
    """基于本地目录的原子读写存储驱动。"""

    backend_name = "local"

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, key: str) -> Path:
        norm = normalize_storage_key(key)
        target = (self._root / norm).resolve()
        if self._root != target and self._root not in target.parents:
            raise ValueError(f"存储路径越界: {key}")
        return target

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> StorageObject:
        norm = normalize_storage_key(key)
        target = self._resolve_path(norm)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".obj-", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        stat_res = target.stat()
        mtime = datetime.fromtimestamp(stat_res.st_mtime, tz=timezone.utc).isoformat()
        return StorageObject(key=norm, size=stat_res.st_size, modified_at=mtime, content_type=content_type)

    def get_bytes(self, key: str) -> bytes:
        target = self._resolve_path(key)
        if not target.is_file():
            raise FileNotFoundError(f"本地存储对象不存在: {key}")
        return target.read_bytes()

    def delete(self, key: str) -> bool:
        target = self._resolve_path(key)
        if not target.is_file():
            return False
        target.unlink()
        return True

    def exists(self, key: str) -> bool:
        return self._resolve_path(key).is_file()

    def list_prefix(self, prefix: str = "") -> list[StorageObject]:
        clean_prefix = prefix.strip().lstrip("/")
        items: list[StorageObject] = []
        for path in self._root.rglob("*"):
            if not path.is_file() or path.name.startswith(".obj-"):
                continue
            rel = path.relative_to(self._root).as_posix()
            if clean_prefix and not rel.startswith(clean_prefix):
                continue
            st = path.stat()
            mtime = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
            items.append(StorageObject(key=rel, size=st.st_size, modified_at=mtime))
        items.sort(key=lambda x: x.key)
        return items

    def test_connection(self) -> dict[str, Any]:
        self._root.mkdir(parents=True, exist_ok=True)
        usage = shutil.disk_usage(self._root)
        return {
            "ok": True,
            "backend": self.backend_name,
            "detail": f"本地持久化卷就绪（可用空间 {usage.free / (1024 ** 3):.1f} GB）",
            "path": str(self._root),
            "free_bytes": usage.free,
        }
