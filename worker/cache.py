"""GPU Worker 本地磁盘 LRU 缓存：复用参考音频与 GPT/SoVITS 权重文件，避免重复下载。"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import httpx


class LocalArtifactCache:
    """管理 Worker 临时盘内的参考音频与模型权重文件，按访问时间自动 LRU 瘦身。"""

    def __init__(self, cache_dir: Path, max_bytes: int = 8 * 1024 * 1024 * 1024) -> None:
        self._dir = cache_dir.resolve()
        self._dir.mkdir(parents=True, exist_ok=True)
        self._max_bytes = max(1024 * 1024, int(max_bytes))

    def _path_for_key(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        ext = Path(key).suffix.lower() or ".bin"
        return self._dir / f"{digest}{ext}"

    def ensure_downloaded(
        self,
        *,
        key: str,
        url: str,
        http_client: httpx.Client,
        force_refresh: bool = False,
    ) -> Path:
        """确保目标 Key 已缓存到本地磁盘并返回绝对路径；命中缓存则更新 mtime 直接复用。"""
        target = self._path_for_key(key)
        if target.is_file() and not force_refresh and target.stat().st_size > 0:
            os.utime(target, None)
            return target

        fd, tmp_name = tempfile.mkstemp(prefix=".dl-", dir=str(self._dir))
        try:
            with os.fdopen(fd, "wb") as fh:
                with http_client.stream("GET", url, follow_redirects=True) as resp:
                    resp.raise_for_status()
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        self.evict_if_needed(protected={target})
        return target

    def evict_if_needed(self, protected: set[Path] | None = None) -> int:
        """当缓存总大小超出上限时，按最久未访问顺序清理非受保护文件，返回释放字节数。"""
        keep = {p.resolve() for p in (protected or set())}
        entries: list[tuple[float, int, Path]] = []
        total_size = 0
        for p in self._dir.iterdir():
            if not p.is_file() or p.name.startswith(".dl-"):
                continue
            st = p.stat()
            total_size += st.st_size
            entries.append((st.st_mtime, st.st_size, p.resolve()))

        if total_size <= self._max_bytes:
            return 0

        entries.sort(key=lambda x: x[0])  # 最久未访问优先淘汰
        freed = 0
        for _mtime, size, path in entries:
            if total_size <= self._max_bytes:
                break
            if path in keep:
                continue
            try:
                path.unlink()
                total_size -= size
                freed += size
            except OSError:
                continue
        return freed
