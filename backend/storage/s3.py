"""S3 兼容对象存储驱动（支持 Cloudflare R2 / AWS S3 / 阿里云 OSS / MinIO）。"""

from __future__ import annotations

from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from backend.storage.base import StorageBackend, StorageObject, normalize_storage_key


class S3StorageBackend(StorageBackend):
    """通过 boto3 接入任意 S3 兼容云存储，支持为 GPU Worker 签发预签名直传/直下 URL。"""

    backend_name = "s3"

    def __init__(
        self,
        *,
        bucket: str,
        access_key_id: str,
        secret_access_key: str,
        endpoint_url: str = "",
        region: str = "auto",
        prefix: str = "gpt-sovits-studio",
        force_path_style: bool = False,
        client: Any | None = None,
    ) -> None:
        if not bucket:
            raise ValueError("S3 Bucket 名称不能为空")
        self._bucket = bucket
        self._prefix = prefix.strip("/")
        if client is not None:
            self._client = client
        else:
            s3_cfg = Config(
                signature_version="s3v4",
                s3={"addressing_style": "path" if force_path_style else "auto"},
            )
            kwargs: dict[str, Any] = {
                "service_name": "s3",
                "aws_access_key_id": access_key_id,
                "aws_secret_access_key": secret_access_key,
                "region_name": region or "auto",
                "config": s3_cfg,
            }
            if endpoint_url:
                kwargs["endpoint_url"] = endpoint_url
            self._client = boto3.client(**kwargs)

    def _full_key(self, key: str) -> str:
        norm = normalize_storage_key(key)
        return f"{self._prefix}/{norm}" if self._prefix else norm

    def _strip_prefix(self, full_key: str) -> str:
        if self._prefix and full_key.startswith(f"{self._prefix}/"):
            return full_key[len(self._prefix) + 1 :]
        return full_key

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> StorageObject:
        norm = normalize_storage_key(key)
        resp = self._client.put_object(
            Bucket=self._bucket,
            Key=self._full_key(norm),
            Body=data,
            ContentType=content_type,
        )
        return StorageObject(
            key=norm,
            size=len(data),
            etag=str(resp.get("ETag", "")).strip('"'),
            content_type=content_type,
        )

    def get_bytes(self, key: str) -> bytes:
        try:
            resp = self._client.get_object(Bucket=self._bucket, Key=self._full_key(key))
            return resp["Body"].read()
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in ("NoSuchKey", "404", "NotFound"):
                raise FileNotFoundError(f"S3 对象不存在: {key}") from exc
            raise

    def delete(self, key: str) -> bool:
        self._client.delete_object(Bucket=self._bucket, Key=self._full_key(key))
        return True

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self._bucket, Key=self._full_key(key))
            return True
        except ClientError:
            return False

    def list_prefix(self, prefix: str = "") -> list[StorageObject]:
        clean = prefix.strip().lstrip("/")
        full_prefix = f"{self._prefix}/{clean}" if (self._prefix and clean) else (self._prefix or clean)
        paginator = self._client.get_paginator("list_objects_v2")
        items: list[StorageObject] = []
        for page in paginator.paginate(Bucket=self._bucket, Prefix=full_prefix):
            for obj in page.get("Contents", []):
                rel = self._strip_prefix(obj["Key"])
                if not rel or rel.endswith("/"):
                    continue
                lm = obj.get("LastModified")
                items.append(
                    StorageObject(
                        key=rel,
                        size=int(obj.get("Size", 0)),
                        modified_at=lm.isoformat() if hasattr(lm, "isoformat") else str(lm or ""),
                        etag=str(obj.get("ETag", "")).strip('"'),
                    )
                )
        items.sort(key=lambda x: x.key)
        return items

    def presign_get(self, key: str, expires_seconds: int = 900) -> str | None:
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self._bucket, "Key": self._full_key(key)},
            ExpiresIn=expires_seconds,
        )

    def presign_put(
        self,
        key: str,
        content_type: str = "application/octet-stream",
        expires_seconds: int = 900,
    ) -> str | None:
        return self._client.generate_presigned_url(
            "put_object",
            Params={
                "Bucket": self._bucket,
                "Key": self._full_key(key),
                "ContentType": content_type,
            },
            ExpiresIn=expires_seconds,
        )

    def test_connection(self) -> dict[str, Any]:
        try:
            self._client.head_bucket(Bucket=self._bucket)
            return {
                "ok": True,
                "backend": self.backend_name,
                "detail": f"S3 存储桶 {self._bucket} 连接正常",
                "bucket": self._bucket,
            }
        except Exception as exc:
            return {
                "ok": False,
                "backend": self.backend_name,
                "detail": f"S3 连通性检测失败: {exc}",
            }
