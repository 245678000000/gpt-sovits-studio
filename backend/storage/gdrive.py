"""Google Drive OAuth2 PKCE 授权管理与 Drive API v3 存储驱动。

设计借鉴 Drawing Studio：
- 凭据严格以 0600 权限落盘于 config/private/drive.json，绝不下发至云端 GPU Worker。
- 支持 PKCE 手动授权码、Web 同源回调与直接导入已有 JSON 凭据。
- 在用户 Google Drive 自动维护根目录（默认 GPTSoVITSStudio/）及其子目录 voices/models/outputs/datasets。
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx

from backend.config import atomic_write_private_json, mask_secret, read_private_json
from backend.storage.base import StorageBackend, StorageObject, normalize_storage_key

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_DRIVE_API = "https://www.googleapis.com/drive/v3"
GOOGLE_DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"
DRIVE_SCOPES = "https://www.googleapis.com/auth/drive"
DEFAULT_LOOPBACK_REDIRECT = "http://127.0.0.1:8795/api/oauth/drive/callback"


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _escape_drive_query(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "\\'")


class DriveOAuthManager:
    """负责 Google Drive OAuth2 PKCE 授权流、Token 刷新与状态脱敏展示。"""

    def __init__(self, private_dir: Path, http_client: httpx.Client | None = None) -> None:
        self._cred_path = (private_dir / "drive.json").resolve()
        self._http = http_client
        self._lock = threading.RLock()
        self._pending_flows: dict[str, dict[str, Any]] = {}

    @property
    def cred_path(self) -> Path:
        return self._cred_path

    def _client(self) -> httpx.Client:
        if self._http is not None:
            return self._http
        return httpx.Client(timeout=30.0)

    def _close_if_owned(self, client: httpx.Client) -> None:
        if self._http is None:
            client.close()

    def load_credentials(self) -> dict[str, Any]:
        return read_private_json(self._cred_path)

    def save_credentials(self, payload: dict[str, Any]) -> None:
        with self._lock:
            atomic_write_private_json(self._cred_path, payload)

    def clear_credentials(self) -> None:
        with self._lock:
            if self._cred_path.exists():
                self._cred_path.unlink()

    def get_public_status(self) -> dict[str, Any]:
        """返回前端安全展示用的脱敏授权状态，绝不包含 token 或 secret。"""
        cred = self.load_credentials()
        connected = bool(cred.get("refresh_token") or cred.get("access_token"))
        return {
            "connected": connected,
            "account_email": cred.get("account_email", ""),
            "client_id_preview": mask_secret(cred.get("client_id", ""), 8, 6),
            "has_client_secret": bool(cred.get("client_secret")),
            "expires_at": cred.get("expires_at", 0),
        }

    def start_pkce_flow(
        self,
        *,
        client_id: str,
        client_secret: str = "",
        redirect_uri: str = DEFAULT_LOOPBACK_REDIRECT,
    ) -> dict[str, Any]:
        """生成带 S256 PKCE 校验的 Google 授权链接。"""
        cid = client_id.strip()
        if not cid:
            raise ValueError("Google OAuth Client ID 不能为空")
        state = secrets.token_urlsafe(24)
        code_verifier = secrets.token_urlsafe(48)
        code_challenge = _b64url(hashlib.sha256(code_verifier.encode("ascii")).digest())

        with self._lock:
            # 清理超过 20 分钟的过期授权状态
            cutoff = time.time() - 1200
            self._pending_flows = {k: v for k, v in self._pending_flows.items() if v["created_at"] >= cutoff}
            self._pending_flows[state] = {
                "client_id": cid,
                "client_secret": client_secret.strip(),
                "redirect_uri": redirect_uri.strip() or DEFAULT_LOOPBACK_REDIRECT,
                "code_verifier": code_verifier,
                "created_at": time.time(),
            }

        params = {
            "client_id": cid,
            "redirect_uri": redirect_uri.strip() or DEFAULT_LOOPBACK_REDIRECT,
            "response_type": "code",
            "scope": DRIVE_SCOPES,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return {
            "auth_url": f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}",
            "state": state,
            "redirect_uri": params["redirect_uri"],
        }

    @staticmethod
    def parse_code_input(raw_input: str) -> tuple[str, str]:
        """兼容粘贴完整回调 URL（含 ?code=...&state=...）或纯授权码字符串。"""
        text = (raw_input or "").strip()
        if not text:
            raise ValueError("请输入授权码或完整回调 URL")
        if text.startswith("http://") or text.startswith("https://"):
            parsed = urllib.parse.urlparse(text)
            qs = urllib.parse.parse_qs(parsed.query)
            code = (qs.get("code") or [""])[0].strip()
            state = (qs.get("state") or [""])[0].strip()
            if not code:
                raise ValueError("回调地址中未找到 code 参数")
            return code, state
        return text, ""

    def exchange_pkce_code(self, *, code_or_url: str, state: str = "") -> dict[str, Any]:
        """用 PKCE 授权码换取 refresh_token 并以 0600 落盘。"""
        code, parsed_state = self.parse_code_input(code_or_url)
        flow_state = (state or parsed_state).strip()
        with self._lock:
            flow = self._pending_flows.pop(flow_state, None) if flow_state else None
            if flow is None and len(self._pending_flows) == 1:
                _, flow = self._pending_flows.popitem()
        if not flow:
            raise ValueError("授权会话已过期或 state 不匹配，请重新生成授权链接")

        form = {
            "client_id": flow["client_id"],
            "code": code,
            "code_verifier": flow["code_verifier"],
            "grant_type": "authorization_code",
            "redirect_uri": flow["redirect_uri"],
        }
        if flow["client_secret"]:
            form["client_secret"] = flow["client_secret"]

        client = self._client()
        try:
            resp = client.post(GOOGLE_TOKEN_URL, data=form)
            if resp.status_code >= 400:
                raise RuntimeError(f"换取 Google Token 失败 ({resp.status_code}): {resp.text[:300]}")
            token_data = resp.json()
            cred = {
                "client_id": flow["client_id"],
                "client_secret": flow["client_secret"],
                "access_token": token_data.get("access_token", ""),
                "refresh_token": token_data.get("refresh_token", ""),
                "expires_at": int(time.time()) + int(token_data.get("expires_in", 3500)),
                "token_uri": GOOGLE_TOKEN_URL,
                "account_email": "",
            }
            if not cred["refresh_token"] and not cred["access_token"]:
                raise RuntimeError("Google 未返回有效 Token，请确认已勾选 Drive 授权")
            # 顺带读取账号邮箱用于前端显示
            about = self._fetch_about(client, cred["access_token"])
            cred["account_email"] = about.get("email", "")
            self.save_credentials(cred)
            return self.get_public_status()
        finally:
            self._close_if_owned(client)

    def import_credentials_json(self, raw_payload: dict[str, Any], verify_live: bool = True) -> dict[str, Any]:
        """直接导入已有的 drive.json 凭据并可选实时验活。"""
        # 兼容 Google installed/web 客户端结构或扁平凭据 JSON
        nested = raw_payload.get("installed") or raw_payload.get("web") or {}
        client_id = str(raw_payload.get("client_id") or nested.get("client_id") or "").strip()
        client_secret = str(raw_payload.get("client_secret") or nested.get("client_secret") or "").strip()
        refresh_token = str(raw_payload.get("refresh_token") or "").strip()
        access_token = str(raw_payload.get("access_token") or "").strip()
        if not refresh_token and not access_token:
            raise ValueError("凭据 JSON 中缺少 refresh_token 或 access_token")

        cred = {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "access_token": access_token,
            "expires_at": int(raw_payload.get("expires_at") or 0),
            "token_uri": str(raw_payload.get("token_uri") or GOOGLE_TOKEN_URL),
            "account_email": str(raw_payload.get("account_email") or ""),
        }
        self.save_credentials(cred)
        if verify_live:
            result = self.test_connection()
            if not result.get("ok"):
                raise RuntimeError(result.get("detail", "凭据验活失败"))
        return self.get_public_status()

    def get_valid_access_token(self) -> str:
        """获取有效 access_token，过期前 120 秒自动通过 refresh_token 刷新并写回磁盘。"""
        with self._lock:
            cred = self.load_credentials()
            if not cred:
                raise RuntimeError("尚未完成 Google Drive 授权，请前往设置页绑定")
            now = int(time.time())
            if cred.get("access_token") and int(cred.get("expires_at") or 0) > now + 120:
                return str(cred["access_token"])
            refresh_token = cred.get("refresh_token", "")
            if not refresh_token:
                if cred.get("access_token"):
                    return str(cred["access_token"])
                raise RuntimeError("Google Drive 缺少 refresh_token，请重新授权")

            form = {
                "client_id": cred.get("client_id", ""),
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            }
            if cred.get("client_secret"):
                form["client_secret"] = cred["client_secret"]

            client = self._client()
            try:
                resp = client.post(cred.get("token_uri") or GOOGLE_TOKEN_URL, data=form)
                if resp.status_code >= 400:
                    raise RuntimeError(f"刷新 Google Drive Token 失败 ({resp.status_code}): {resp.text[:200]}")
                token_data = resp.json()
                cred["access_token"] = token_data["access_token"]
                cred["expires_at"] = now + int(token_data.get("expires_in", 3500))
                self.save_credentials(cred)
                return str(cred["access_token"])
            finally:
                self._close_if_owned(client)

    def _fetch_about(self, client: httpx.Client, access_token: str) -> dict[str, Any]:
        resp = client.get(
            f"{GOOGLE_DRIVE_API}/about",
            params={"fields": "user(emailAddress,displayName),storageQuota(limit,usage)"},
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if resp.status_code >= 400:
            return {}
        data = resp.json()
        return {
            "email": data.get("user", {}).get("emailAddress", ""),
            "display_name": data.get("user", {}).get("displayName", ""),
            "quota": data.get("storageQuota", {}),
        }

    def test_connection(self) -> dict[str, Any]:
        try:
            token = self.get_valid_access_token()
            client = self._client()
            try:
                about = self._fetch_about(client, token)
            finally:
                self._close_if_owned(client)
            if about.get("email"):
                cred = self.load_credentials()
                cred["account_email"] = about["email"]
                self.save_credentials(cred)
            return {
                "ok": True,
                "backend": "gdrive",
                "account_email": about.get("email", ""),
                "detail": f"Google Drive 连接正常（{about.get('email') or '已授权账号'}）",
                "quota": about.get("quota", {}),
            }
        except Exception as exc:
            return {
                "ok": False,
                "backend": "gdrive",
                "detail": f"Google Drive 连接失败: {exc}",
            }


class GoogleDriveStorageBackend(StorageBackend):
    """基于 Google Drive API v3 的持久化存储后端，按根目录层级映射对象 Key。"""

    backend_name = "gdrive"

    def __init__(
        self,
        oauth: DriveOAuthManager,
        *,
        root_folder_name: str = "GPTSoVITSStudio",
        root_folder_id: str = "",
        http_client: httpx.Client | None = None,
    ) -> None:
        self._oauth = oauth
        self._root_folder_name = root_folder_name.strip() or "GPTSoVITSStudio"
        self._root_folder_id = root_folder_id.strip()
        self._http = http_client
        self._folder_cache: dict[str, str] = {}
        self._lock = threading.RLock()

    def _client(self) -> httpx.Client:
        if self._http is not None:
            return self._http
        return httpx.Client(timeout=60.0)

    def _close_if_owned(self, client: httpx.Client) -> None:
        if self._http is None:
            client.close()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._oauth.get_valid_access_token()}"}

    def _find_child(
        self,
        client: httpx.Client,
        parent_id: str,
        name: str,
        is_folder: bool | None = None,
    ) -> dict[str, Any] | None:
        q_parts = [
            f"'{_escape_drive_query(parent_id)}' in parents",
            f"name = '{_escape_drive_query(name)}'",
            "trashed = false",
        ]
        if is_folder is True:
            q_parts.append("mimeType = 'application/vnd.google-apps.folder'")
        elif is_folder is False:
            q_parts.append("mimeType != 'application/vnd.google-apps.folder'")
        resp = client.get(
            f"{GOOGLE_DRIVE_API}/files",
            params={
                "q": " and ".join(q_parts),
                "fields": "files(id,name,mimeType,size,modifiedTime,md5Checksum)",
                "pageSize": 1,
            },
            headers=self._headers(),
        )
        resp.raise_for_status()
        files = resp.json().get("files", [])
        return files[0] if files else None

    def _ensure_root_folder(self, client: httpx.Client) -> str:
        with self._lock:
            if self._root_folder_id:
                return self._root_folder_id
            found = self._find_child(client, "root", self._root_folder_name, is_folder=True)
            if found:
                self._root_folder_id = found["id"]
                return self._root_folder_id
            resp = client.post(
                f"{GOOGLE_DRIVE_API}/files",
                params={"fields": "id"},
                headers={**self._headers(), "Content-Type": "application/json"},
                json={
                    "name": self._root_folder_name,
                    "mimeType": "application/vnd.google-apps.folder",
                },
            )
            resp.raise_for_status()
            self._root_folder_id = resp.json()["id"]
            return self._root_folder_id

    def _ensure_folder_path(self, client: httpx.Client, segments: list[str], create: bool = True) -> str | None:
        parent_id = self._ensure_root_folder(client)
        cur_path = ""
        for seg in segments:
            cur_path = f"{cur_path}/{seg}" if cur_path else seg
            cached = self._folder_cache.get(cur_path)
            if cached:
                parent_id = cached
                continue
            found = self._find_child(client, parent_id, seg, is_folder=True)
            if found:
                self._folder_cache[cur_path] = found["id"]
                parent_id = found["id"]
                continue
            if not create:
                return None
            resp = client.post(
                f"{GOOGLE_DRIVE_API}/files",
                params={"fields": "id"},
                headers={**self._headers(), "Content-Type": "application/json"},
                json={
                    "name": seg,
                    "mimeType": "application/vnd.google-apps.folder",
                    "parents": [parent_id],
                },
            )
            resp.raise_for_status()
            folder_id = resp.json()["id"]
            self._folder_cache[cur_path] = folder_id
            parent_id = folder_id
        return parent_id

    def ensure_cache_folder(self) -> str:
        """确保 Google Drive 根目录下的 cache/ 目录存在并返回其 Folder ID。"""
        client = self._client()
        try:
            folder_id = self._ensure_folder_path(client, ["cache"], create=True)
            assert folder_id is not None
            return folder_id
        finally:
            self._close_if_owned(client)

    def ensure_models_folders(self) -> dict[str, str]:
        """确保 Google Drive 根目录下的 models/gpt 与 models/sovits 目录存在并返回 Folder ID。"""
        client = self._client()
        try:
            gpt_id = self._ensure_folder_path(client, ["models", "gpt"], create=True)
            sovits_id = self._ensure_folder_path(client, ["models", "sovits"], create=True)
            assert gpt_id is not None and sovits_id is not None
            return {"gpt_folder_id": gpt_id, "sovits_folder_id": sovits_id}
        finally:
            self._close_if_owned(client)

    def _locate_file(self, client: httpx.Client, key: str) -> dict[str, Any] | None:
        norm = normalize_storage_key(key)
        parts = norm.split("/")
        folder_id = self._ensure_folder_path(client, parts[:-1], create=False)
        if not folder_id:
            return None
        return self._find_child(client, folder_id, parts[-1], is_folder=False)

    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> StorageObject:
        norm = normalize_storage_key(key)
        parts = norm.split("/")
        client = self._client()
        try:
            folder_id = self._ensure_folder_path(client, parts[:-1], create=True)
            assert folder_id is not None
            filename = parts[-1]
            existing = self._find_child(client, folder_id, filename, is_folder=False)
            if existing:
                # 覆盖同名文件，避免 Drive 中堆积重复副本
                resp = client.patch(
                    f"{GOOGLE_DRIVE_UPLOAD_API}/files/{existing['id']}",
                    params={"uploadType": "media", "fields": "id,size,modifiedTime,md5Checksum"},
                    headers={**self._headers(), "Content-Type": content_type},
                    content=data,
                )
            else:
                boundary = f"gsv_boundary_{secrets.token_hex(8)}"
                metadata = json.dumps({"name": filename, "parents": [folder_id]}, ensure_ascii=False).encode("utf-8")
                body = (
                    f"--{boundary}\r\n"
                    f"Content-Type: application/json; charset=UTF-8\r\n\r\n"
                ).encode("utf-8") + metadata + (
                    f"\r\n--{boundary}\r\n"
                    f"Content-Type: {content_type}\r\n\r\n"
                ).encode("utf-8") + data + f"\r\n--{boundary}--\r\n".encode("utf-8")
                resp = client.post(
                    f"{GOOGLE_DRIVE_UPLOAD_API}/files",
                    params={"uploadType": "multipart", "fields": "id,size,modifiedTime,md5Checksum"},
                    headers={**self._headers(), "Content-Type": f"multipart/related; boundary={boundary}"},
                    content=body,
                )
            resp.raise_for_status()
            meta = resp.json()
            return StorageObject(
                key=norm,
                size=int(meta.get("size") or len(data)),
                modified_at=str(meta.get("modifiedTime") or ""),
                etag=str(meta.get("md5Checksum") or ""),
                content_type=content_type,
            )
        finally:
            self._close_if_owned(client)

    def get_bytes(self, key: str) -> bytes:
        client = self._client()
        try:
            meta = self._locate_file(client, key)
            if not meta:
                raise FileNotFoundError(f"Google Drive 文件不存在: {key}")
            resp = client.get(
                f"{GOOGLE_DRIVE_API}/files/{meta['id']}",
                params={"alt": "media"},
                headers=self._headers(),
            )
            resp.raise_for_status()
            return resp.content
        finally:
            self._close_if_owned(client)

    def delete(self, key: str) -> bool:
        client = self._client()
        try:
            meta = self._locate_file(client, key)
            if not meta:
                return False
            resp = client.delete(f"{GOOGLE_DRIVE_API}/files/{meta['id']}", headers=self._headers())
            resp.raise_for_status()
            return True
        finally:
            self._close_if_owned(client)

    def exists(self, key: str) -> bool:
        client = self._client()
        try:
            return self._locate_file(client, key) is not None
        finally:
            self._close_if_owned(client)

    def _walk_folder(self, client: httpx.Client, folder_id: str, rel_prefix: str) -> list[StorageObject]:
        items: list[StorageObject] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": f"'{_escape_drive_query(folder_id)}' in parents and trashed = false",
                "fields": "nextPageToken,files(id,name,mimeType,size,modifiedTime,md5Checksum)",
                "pageSize": 200,
            }
            if page_token:
                params["pageToken"] = page_token
            resp = client.get(f"{GOOGLE_DRIVE_API}/files", params=params, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
            for entry in data.get("files", []):
                entry_rel = f"{rel_prefix}/{entry['name']}" if rel_prefix else entry["name"]
                if entry.get("mimeType") == "application/vnd.google-apps.folder":
                    items.extend(self._walk_folder(client, entry["id"], entry_rel))
                else:
                    items.append(
                        StorageObject(
                            key=entry_rel,
                            size=int(entry.get("size") or 0),
                            modified_at=str(entry.get("modifiedTime") or ""),
                            etag=str(entry.get("md5Checksum") or ""),
                        )
                    )
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return items

    def list_prefix(self, prefix: str = "") -> list[StorageObject]:
        clean = prefix.strip().strip("/")
        client = self._client()
        try:
            if clean:
                segs = clean.split("/")
                folder_id = self._ensure_folder_path(client, segs, create=False)
                if not folder_id:
                    return []
                items = self._walk_folder(client, folder_id, clean)
            else:
                root_id = self._ensure_root_folder(client)
                items = self._walk_folder(client, root_id, "")
            items.sort(key=lambda x: x.key)
            return items
        finally:
            self._close_if_owned(client)

    def test_connection(self) -> dict[str, Any]:
        base = self._oauth.test_connection()
        if not base.get("ok"):
            return base
        client = self._client()
        try:
            root_id = self._ensure_root_folder(client)
            return {
                **base,
                "root_folder_name": self._root_folder_name,
                "root_folder_id": root_id,
                "detail": f"Google Drive 连接正常（目录 {self._root_folder_name} 已就绪）",
            }
        except Exception as exc:
            return {
                "ok": False,
                "backend": self.backend_name,
                "detail": f"Google Drive 目录初始化失败: {exc}",
            }
        finally:
            self._close_if_owned(client)
