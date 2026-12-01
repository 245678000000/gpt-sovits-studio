"""测试三后端存储驱动：Local、S3（Mock）与 Google Drive（PKCE + API v3 Mock）。"""

from __future__ import annotations

import json
import os
import stat
import time
from io import BytesIO
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from backend.storage.base import classify_model_object, normalize_storage_key
from backend.storage.gdrive import DriveOAuthManager, GoogleDriveStorageBackend
from backend.storage.local import LocalStorageBackend
from backend.storage.s3 import S3StorageBackend


def test_local_storage_and_traversal_protection(tmp_path):
    store = LocalStorageBackend(tmp_path / "storage")

    obj = store.put_bytes("voices/v1/ref.wav", b"RIFF-test-wav", "audio/wav")
    assert obj.size == len(b"RIFF-test-wav")
    assert store.exists("voices/v1/ref.wav") is True
    assert store.get_bytes("voices/v1/ref.wav") == b"RIFF-test-wav"

    store.put_bytes("models/custom/my_gpt.ckpt", b"gpt-bytes")
    store.put_bytes("models/custom/my_sovits.pth", b"sovits-bytes")
    listed = store.list_prefix("models")
    assert len(listed) == 2
    kinds = sorted(classify_model_object(x)["kind"] for x in listed)
    assert kinds == ["gpt", "sovits"]

    assert store.delete("voices/v1/ref.wav") is True
    assert store.exists("voices/v1/ref.wav") is False
    assert store.test_connection()["ok"] is True

    # 严格拦截路径穿越
    with pytest.raises(ValueError):
        normalize_storage_key("../../etc/passwd")


class _FakeS3Client:
    """最小内存态 S3 客户端，用于无外网单元测试。"""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = ""):
        self.objects[f"{Bucket}/{Key}"] = Body
        return {"ETag": '"fake-etag"'}

    def get_object(self, Bucket: str, Key: str):
        full = f"{Bucket}/{Key}"
        if full not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": BytesIO(self.objects[full])}

    def delete_object(self, Bucket: str, Key: str):
        self.objects.pop(f"{Bucket}/{Key}", None)

    def head_object(self, Bucket: str, Key: str):
        if f"{Bucket}/{Key}" not in self.objects:
            from botocore.exceptions import ClientError

            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}

    def head_bucket(self, Bucket: str):
        return {}

    def get_paginator(self, op_name: str):
        outer = self

        class _Pag:
            def paginate(self, Bucket: str, Prefix: str = ""):
                prefix_full = f"{Bucket}/{Prefix}"
                contents = [
                    {"Key": k.split("/", 1)[1], "Size": len(v), "ETag": '"e1"'}
                    for k, v in outer.objects.items()
                    if k.startswith(prefix_full)
                ]
                return [{"Contents": contents}]

        return _Pag()

    def generate_presigned_url(self, ClientMethod: str, Params: dict, ExpiresIn: int = 900):
        return f"https://r2.example.com/{Params['Bucket']}/{Params['Key']}?op={ClientMethod}&exp={ExpiresIn}"


def test_s3_storage_presign_and_crud():
    fake = _FakeS3Client()
    s3 = S3StorageBackend(
        bucket="my-voice-bucket",
        access_key_id="ak",
        secret_access_key="sk",
        prefix="studio",
        client=fake,
    )

    s3.put_bytes("outputs/2026-12/t1.wav", b"wav-data", "audio/wav")
    assert s3.exists("outputs/2026-12/t1.wav") is True
    assert s3.get_bytes("outputs/2026-12/t1.wav") == b"wav-data"

    get_url = s3.presign_get("outputs/2026-12/t1.wav")
    put_url = s3.presign_put("outputs/2026-12/t2.wav", "audio/wav")
    assert "studio/outputs/2026-12/t1.wav" in get_url
    assert "op=put_object" in put_url

    listed = s3.list_prefix("outputs")
    assert [x.key for x in listed] == ["outputs/2026-12/t1.wav"]
    assert s3.test_connection()["ok"] is True


def test_gdrive_pkce_and_drive_v3_operations(tmp_path):
    """使用内存 Mock Google Drive API v3 验证 PKCE 授权、目录创建、读写与模型扫描。"""
    folders: dict[str, dict] = {"root": {"id": "root", "name": "root", "parents": []}}
    files: dict[str, dict] = {}
    seq = {"n": 1}

    def next_id(prefix: str) -> str:
        seq["n"] += 1
        return f"{prefix}_{seq['n']}"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        path = request.url.path

        if url.startswith("https://oauth2.googleapis.com/token"):
            return httpx.Response(
                200,
                json={
                    "access_token": "ya29.mock-access",
                    "refresh_token": "1//mock-refresh",
                    "expires_in": 3600,
                },
            )

        if path == "/drive/v3/about":
            return httpx.Response(
                200,
                json={
                    "user": {"emailAddress": "studio-owner@gmail.com", "displayName": "Owner"},
                    "storageQuota": {"limit": "16106127360", "usage": "1048576"},
                },
            )

        if path == "/drive/v3/files" and request.method == "GET":
            q = request.url.params.get("q", "")
            # 解析 parent_id 与可选 name
            parent_id = q.split("'")[1]
            is_folder_only = "mimeType = 'application/vnd.google-apps.folder'" in q
            is_file_only = "mimeType != 'application/vnd.google-apps.folder'" in q
            name_filter = None
            if "name = '" in q:
                name_filter = q.split("name = '", 1)[1].split("'", 1)[0]

            results = []
            if not is_file_only:
                for f in folders.values():
                    if parent_id in f.get("parents", []):
                        if name_filter is None or f["name"] == name_filter:
                            results.append(
                                {
                                    "id": f["id"],
                                    "name": f["name"],
                                    "mimeType": "application/vnd.google-apps.folder",
                                }
                            )
            if not is_folder_only:
                for f in files.values():
                    if parent_id in f.get("parents", []):
                        if name_filter is None or f["name"] == name_filter:
                            results.append(
                                {
                                    "id": f["id"],
                                    "name": f["name"],
                                    "mimeType": f["mimeType"],
                                    "size": str(len(f["content"])),
                                    "modifiedTime": "2026-12-01T12:00:00Z",
                                }
                            )
            return httpx.Response(200, json={"files": results})

        if path == "/drive/v3/files" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            fid = next_id("dir")
            folders[fid] = {
                "id": fid,
                "name": body["name"],
                "parents": body.get("parents") or ["root"],
            }
            return httpx.Response(200, json={"id": fid})

        if path == "/upload/drive/v3/files" and request.method == "POST":
            # 解析 multipart/related 中的元数据与二进制负载
            ctype = request.headers.get("content-type", "")
            boundary = ctype.split("boundary=")[-1].encode("utf-8")
            parts = request.content.split(b"--" + boundary)
            meta_raw = parts[1].split(b"\r\n\r\n", 1)[1].rstrip(b"\r\n")
            data_raw = parts[2].split(b"\r\n\r\n", 1)[1].rstrip(b"\r\n")
            meta = json.loads(meta_raw.decode("utf-8"))
            fid = next_id("file")
            files[fid] = {
                "id": fid,
                "name": meta["name"],
                "parents": meta["parents"],
                "mimeType": "application/octet-stream",
                "content": data_raw,
            }
            return httpx.Response(200, json={"id": fid, "size": str(len(data_raw))})

        if path.startswith("/upload/drive/v3/files/") and request.method == "PATCH":
            fid = path.rsplit("/", 1)[-1]
            files[fid]["content"] = request.content
            return httpx.Response(200, json={"id": fid, "size": str(len(request.content))})

        if path.startswith("/drive/v3/files/") and request.method == "GET":
            fid = path.rsplit("/", 1)[-1]
            return httpx.Response(200, content=files[fid]["content"])

        if path.startswith("/drive/v3/files/") and request.method == "DELETE":
            fid = path.rsplit("/", 1)[-1]
            files.pop(fid, None)
            return httpx.Response(204)

        return httpx.Response(404, json={"error": f"unhandled {request.method} {url}"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    oauth = DriveOAuthManager(tmp_path / "private", http_client=client)

    # 1. 启动 PKCE 授权流并交换 Token
    flow = oauth.start_pkce_flow(client_id="123456.apps.googleusercontent.com", client_secret="sec-xyz")
    assert "code_challenge_method=S256" in flow["auth_url"]
    parsed_qs = parse_qs(urlparse(flow["auth_url"]).query)
    state = parsed_qs["state"][0]

    status = oauth.exchange_pkce_code(
        code_or_url=f"http://127.0.0.1:8795/api/oauth/drive/callback?code=auth-code-99&state={state}"
    )
    assert status["connected"] is True
    assert status["account_email"] == "studio-owner@gmail.com"
    assert stat.S_IMODE(os.stat(oauth.cred_path).st_mode) == 0o600

    # 2. 通过 GoogleDriveStorageBackend 读写音频与扫描模型
    gd = GoogleDriveStorageBackend(oauth, root_folder_name="GPTSoVITSStudio", http_client=client)
    assert gd.test_connection()["ok"] is True

    gd.put_bytes("models/anime/char.ckpt", b"gpt-weights-v2")
    gd.put_bytes("models/anime/char.pth", b"sovits-weights-v2")
    gd.put_bytes("outputs/2026-12/t1.wav", b"wav-1")
    gd.put_bytes("outputs/2026-12/t1.wav", b"wav-2-updated")
    assert gd.get_bytes("outputs/2026-12/t1.wav") == b"wav-2-updated"

    model_objs = gd.list_prefix("models")
    assert len(model_objs) == 2
    assert {m.key for m in model_objs} == {"models/anime/char.ckpt", "models/anime/char.pth"}
    assert gd.delete("outputs/2026-12/t1.wav") is True
    assert gd.exists("outputs/2026-12/t1.wav") is False
