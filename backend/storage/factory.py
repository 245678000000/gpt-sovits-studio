"""存储后端动态工厂：根据系统配置返回 Local / S3 / Google Drive 实例。"""

from __future__ import annotations

from typing import Any

from backend.config import SecretStore, StudioPaths
from backend.database import Database
from backend.storage.base import StorageBackend, classify_model_object
from backend.storage.gdrive import DriveOAuthManager, GoogleDriveStorageBackend
from backend.storage.local import LocalStorageBackend
from backend.storage.s3 import S3StorageBackend


class StorageManager:
    """集中管理当前激活存储驱动、Google Drive OAuth 与云端模型索引扫描。"""

    def __init__(self, db: Database, paths: StudioPaths, secrets: SecretStore) -> None:
        self._db = db
        self._paths = paths
        self._secrets = secrets
        self.drive_oauth = DriveOAuthManager(paths.private_dir)

    def get_backend(self, override_name: str | None = None) -> StorageBackend:
        settings = self._db.get_app_settings()
        storage_cfg = settings.get("storage", {})
        backend_type = override_name or storage_cfg.get("backend", "local")

        if backend_type == "s3":
            s3_cfg = storage_cfg.get("s3", {})
            secret_key = str(self._secrets.get("s3_secret_access_key", ""))
            return S3StorageBackend(
                bucket=s3_cfg.get("bucket", ""),
                access_key_id=s3_cfg.get("access_key_id", ""),
                secret_access_key=secret_key,
                endpoint_url=s3_cfg.get("endpoint_url", ""),
                region=s3_cfg.get("region", "auto"),
                prefix=s3_cfg.get("prefix", "gpt-sovits-studio"),
                force_path_style=bool(s3_cfg.get("force_path_style", False)),
            )

        if backend_type == "gdrive":
            gd_cfg = storage_cfg.get("gdrive", {})
            return GoogleDriveStorageBackend(
                self.drive_oauth,
                root_folder_name=gd_cfg.get("root_folder_name", "GPTSoVITSStudio"),
                root_folder_id=gd_cfg.get("root_folder_id", ""),
            )

        return LocalStorageBackend(self._paths.local_storage_dir)

    def get_gdrive_cache_context(self, archive_name: str) -> dict[str, Any] | None:
        """若已授权 Google Drive，返回供 Colab 短期使用的环境加速包上下文（仅短期 access_token）。"""
        cred = self.drive_oauth.load_credentials()
        if not (cred.get("refresh_token") or cred.get("access_token")):
            return None
        token = self.drive_oauth.get_valid_access_token()
        settings = self._db.get_app_settings()
        gd_cfg = settings.get("storage", {}).get("gdrive", {})
        gd = GoogleDriveStorageBackend(
            self.drive_oauth,
            root_folder_name=gd_cfg.get("root_folder_name", "GPTSoVITSStudio"),
            root_folder_id=gd_cfg.get("root_folder_id", ""),
        )
        cache_folder_id = gd.ensure_cache_folder()
        return {
            "access_token": token,
            "cache_folder_id": cache_folder_id,
            "archive_name": archive_name,
        }

    def get_gdrive_models_context(self) -> dict[str, Any] | None:
        """若当前主存储为 Google Drive 或已授权 Drive，返回供微调训练直传专属权重的短期上下文。"""
        cred = self.drive_oauth.load_credentials()
        if not (cred.get("refresh_token") or cred.get("access_token")):
            return None
        token = self.drive_oauth.get_valid_access_token()
        settings = self._db.get_app_settings()
        gd_cfg = settings.get("storage", {}).get("gdrive", {})
        gd = GoogleDriveStorageBackend(
            self.drive_oauth,
            root_folder_name=gd_cfg.get("root_folder_name", "GPTSoVITSStudio"),
            root_folder_id=gd_cfg.get("root_folder_id", ""),
        )
        folders = gd.ensure_models_folders()
        return {"access_token": token, **folders}

    def scan_models(self) -> list[dict[str, Any]]:
        """扫描当前存储后端 models/ 目录下的 GPT (.ckpt) 与 SoVITS (.pth) 权重文件并缓存结果。"""
        backend = self.get_backend()
        objects = backend.list_prefix("models")
        models: list[dict[str, Any]] = []
        for obj in objects:
            parsed = classify_model_object(obj)
            if parsed:
                parsed["backend"] = backend.backend_name
                models.append(parsed)
        self._db.set_setting("cached_models", models)
        return models

    def get_cached_models(self) -> list[dict[str, Any]]:
        cached = self._db.get_setting("cached_models", [])
        return cached if isinstance(cached, list) else []
