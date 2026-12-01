"""控制面路径配置、私密凭据安全落盘（0600）与脱敏工具。"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StudioPaths:
    """集中管理控制面运行时所需的全部目录与文件路径。"""

    root_dir: Path
    data_dir: Path
    config_dir: Path
    private_dir: Path
    web_dist_dir: Path
    db_path: Path
    local_storage_dir: Path
    admin_password_file: Path

    @classmethod
    def from_env(cls, root_override: str | Path | None = None) -> "StudioPaths":
        """从环境变量解析目录布局并自动创建必要目录与安全权限。"""
        root = Path(
            root_override
            or os.environ.get("STUDIO_ROOT")
            or Path(__file__).resolve().parent.parent
        ).resolve()
        data_dir = Path(os.environ.get("STUDIO_DATA_DIR") or (root / "data")).resolve()
        config_dir = Path(os.environ.get("STUDIO_CONFIG_DIR") or (root / "config")).resolve()
        private_dir = (config_dir / "private").resolve()
        web_dist_dir = Path(os.environ.get("STUDIO_WEB_DIST") or (root / "web" / "dist")).resolve()

        data_dir.mkdir(parents=True, exist_ok=True)
        config_dir.mkdir(parents=True, exist_ok=True)
        private_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(private_dir, 0o700)
        except OSError:
            pass

        local_storage_dir = (data_dir / "storage").resolve()
        local_storage_dir.mkdir(parents=True, exist_ok=True)

        return cls(
            root_dir=root,
            data_dir=data_dir,
            config_dir=config_dir,
            private_dir=private_dir,
            web_dist_dir=web_dist_dir,
            db_path=(data_dir / "studio.db").resolve(),
            local_storage_dir=local_storage_dir,
            admin_password_file=(data_dir / "admin-password").resolve(),
        )


def atomic_write_private_text(path: Path, content: str) -> None:
    """以 0600 权限原子写入敏感文本文件，避免半写入或权限泄露。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    try:
        os.chmod(tmp_name, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
        os.chmod(path, 0o600)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_write_private_json(path: Path, payload: dict[str, Any]) -> None:
    """以 0600 权限原子写入私密 JSON 文件。"""
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_private_text(path, serialized)


def read_private_json(path: Path) -> dict[str, Any]:
    """读取私密 JSON 文件；文件不存在或损坏时返回空字典。"""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


class SecretStore:
    """统一管理 config/private/secrets.json 中的第三方凭据与 Worker 令牌。"""

    def __init__(self, private_dir: Path) -> None:
        self._path = (private_dir / "secrets.json").resolve()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> dict[str, Any]:
        return read_private_json(self._path)

    def get(self, key: str, default: Any = None) -> Any:
        return self.load().get(key, default)

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        """合并更新指定敏感字段，传入空字符串则保留空值，None 则跳过。"""
        data = self.load()
        for k, v in patch.items():
            if v is not None:
                data[k] = v
        atomic_write_private_json(self._path, data)
        return data

    def delete_keys(self, keys: list[str]) -> dict[str, Any]:
        data = self.load()
        for k in keys:
            data.pop(k, None)
        atomic_write_private_json(self._path, data)
        return data


def mask_secret(value: str | None, keep_prefix: int = 4, keep_suffix: int = 4) -> str:
    """将敏感凭据脱敏展示，严禁在普通配置接口返回明文。"""
    if not value:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if len(text) <= keep_prefix + keep_suffix + 2:
        return "*" * max(6, len(text))
    return f"{text[:keep_prefix]}...{text[-keep_suffix:]}"


# 控制面默认公开配置（非敏感项）
DEFAULT_SETTINGS: dict[str, Any] = {
    "storage": {
        "backend": "local",  # local | s3 | gdrive
        "s3": {
            "endpoint_url": "",
            "region": "auto",
            "bucket": "",
            "prefix": "gpt-sovits-studio",
            "access_key_id": "",
            "force_path_style": False,
            "public_base_url": "",
        },
        "gdrive": {
            "root_folder_name": "GPTSoVITSStudio",
            "root_folder_id": "",
            "root_folder_url": "",
            "auto_prune_local": False,
        },
    },
    "compute": {
        "provider": "manual",  # manual | runpod | autodl
        "runtime_mode": "temporary",  # temporary | persistent
        "auto_start_gpu": True,
        "idle_timeout_minutes": 60,
        "manual": {
            "start_webhook_url": "",
            "stop_webhook_url": "",
            "status_webhook_url": "",
            "webhook_header_name": "Authorization",
        },
        "runpod": {
            "pod_id": "",
            "gpu_count": 1,
            "api_base_url": "https://api.runpod.io/graphql",
        },
        "autodl": {
            "instance_uuid": "",
            "api_base_url": "https://www.autodl.com/api/v1",
        },
    },
    "inference": {
        "model_version": "v2ProPlus",  # v2ProPlus | v2Pro | v4 | v2
        "default_text_lang": "zh",
        "default_prompt_lang": "zh",
        "default_speed": 1.0,
        "default_top_k": 15,
        "default_top_p": 1.0,
        "default_temperature": 1.0,
        "default_repetition_penalty": 1.35,
        "default_sample_steps": 16,
        "default_text_split_method": "cut5",
        "default_batch_size": 1,
        "auto_clean_text": True,
        "task_lease_seconds": 90,
        "task_max_retries": 2,
    },
    "public_base_url": "",
}
