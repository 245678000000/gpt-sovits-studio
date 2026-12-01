"""统一 Google OAuth2 授权管理器（同时支持多槽位 Google Colab 与 Google Drive）。

支持三种零门槛授权方式（与 Drawing Studio 一致）：
1. 零公网回调 PKCE 手动授权码（复制链接授权后粘贴回调地址即可）；
2. 同源 HTTPS Web 弹窗回调；
3. 直接粘贴/导入已有 colab.json / drive.json 凭据并联网验活。
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

from backend.colab_runtime import ColabRuntime, DEFAULT_COLAB_ACCOUNT_ID, normalize_colab_account_id
from backend.config import atomic_write_private_json, mask_secret, read_private_json
from backend.database import Database
from backend.storage.gdrive import DriveOAuthManager

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"
DEFAULT_MANUAL_REDIRECT_URI = "http://127.0.0.1:8765/callback"
FLOW_TTL_SECONDS = 900

DEFAULT_SCOPES = {
    "drive": [
        "https://www.googleapis.com/auth/drive",
        "https://www.googleapis.com/auth/userinfo.email",
        "openid",
    ],
    "colab": [
        "openid",
        "https://www.googleapis.com/auth/userinfo.email",
        "https://www.googleapis.com/auth/userinfo.profile",
        "https://www.googleapis.com/auth/cloud-platform",
        "https://www.googleapis.com/auth/colaboratory",
    ],
}


def _validate_purpose(purpose: str) -> str:
    p = str(purpose or "").strip().lower()
    if p not in ("colab", "drive"):
        raise ValueError(f"不支持的授权类型: {purpose}（仅支持 colab 或 drive）")
    return p


def _pkce_pair() -> tuple[str, str]:
    verifier = base64.urlsafe_b64encode(secrets.token_bytes(48)).decode("ascii").rstrip("=")
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    return verifier, challenge


def _parse_client_json(raw: Any) -> dict[str, Any]:
    if not raw:
        return {"client_id": "", "client_secret": "", "redirect_uris": []}
    data = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(data, dict):
        raise ValueError("客户端配置必须是 JSON 对象")
    sec = data.get("installed") or data.get("web") or data
    redirects = [str(u).strip() for u in (sec.get("redirect_uris") or []) if isinstance(u, str) and u.strip()]
    return {
        "client_id": str(sec.get("client_id") or "").strip(),
        "client_secret": str(sec.get("client_secret") or "").strip(),
        "redirect_uris": redirects,
    }


def _extract_code_and_state(code_or_url: str) -> tuple[str, str | None]:
    raw = str(code_or_url or "").strip()
    if not raw:
        raise ValueError("请粘贴授权码或包含 code= 的完整回调地址")
    if raw.startswith(("http://", "https://")) or "code=" in raw or "error=" in raw:
        query = urlsplit(raw).query if "://" in raw else raw.lstrip("?")
        if not query and "://" in raw:
            query = urlsplit(raw).fragment
        params = parse_qs(query, keep_blank_values=False)
        if params.get("error"):
            raise ValueError(f"Google 授权被取消或拒绝: {params['error'][0]}")
        codes = params.get("code") or []
        if not codes:
            raise ValueError("回调地址中未找到 code 参数，请确认复制了完整地址")
        states = params.get("state") or []
        return codes[0].strip(), (states[0].strip() if states else None)
    return raw, None


class UnifiedOAuthManager:
    """统一管理多槽位 Colab 算力账号与 Google Drive 存储账号授权。"""

    def __init__(
        self,
        db: Database,
        colab: ColabRuntime,
        drive_oauth: DriveOAuthManager,
        *,
        http_client_factory: Callable[..., httpx.AsyncClient] | None = None,
    ) -> None:
        self._db = db
        self._colab = colab
        self._drive_oauth = drive_oauth
        self._http_client_factory = http_client_factory or (lambda timeout=30: httpx.AsyncClient(timeout=timeout))
        self._flows: dict[str, dict[str, Any]] = {}
        self._state_index: dict[str, str] = {}

    def _cred_path(self, purpose: str, account_id: str | None = None):
        if purpose == "drive":
            return self._drive_oauth.cred_path
        aid = self._colab.creds.active_account_id if not account_id else normalize_colab_account_id(account_id)
        return self._colab.creds.path_for(aid)

    def _read_rec(self, purpose: str, account_id: str | None = None) -> dict[str, Any]:
        return read_private_json(self._cred_path(purpose, account_id))

    def _prune_flows(self) -> None:
        now = time.time()
        for fid in [k for k, v in self._flows.items() if v["expires_at"] < now]:
            flow = self._flows.pop(fid, None)
            if flow:
                self._state_index.pop(flow["state"], None)

    def status(self, purpose: str, *, account_id: str | None = None, callback_url: str = "") -> dict[str, Any]:
        purpose = _validate_purpose(purpose)
        aid = (
            None
            if purpose == "drive"
            else (self._colab.creds.active_account_id if not account_id else normalize_colab_account_id(account_id))
        )
        path = self._cred_path(purpose, aid)
        rec = read_private_json(path)
        client_id = str(rec.get("client_id") or "").strip()
        has_refresh = bool(str(rec.get("refresh_token") or "").strip())
        configured = bool(path.is_file() and (has_refresh or rec.get("access_token")))
        result: dict[str, Any] = {
            "purpose": purpose,
            "configured": configured,
            "connected": configured,
            "account_email": str(rec.get("account_email") or ""),
            "client_id_preview": mask_secret(client_id, 8, 12),
            "has_client_id": bool(client_id),
            "has_client_secret": bool(rec.get("client_secret")),
            "has_refresh_token": has_refresh,
            "path_hint": path.name,
            "callback_url": callback_url or f"/api/oauth/{purpose}/callback",
            "default_manual_redirect_uri": DEFAULT_MANUAL_REDIRECT_URI,
            "updated_at": rec.get("updated_at"),
        }
        if purpose == "colab" and aid is not None:
            result["id"] = aid
            result["account_id"] = aid
            result["label"] = self._colab.creds.account_label(aid)
            result["active"] = aid == self._colab.creds.active_account_id
        return result

    def list_colab_accounts(self, *, callback_url: str = "") -> list[dict[str, Any]]:
        return [
            self.status("colab", account_id=aid, callback_url=callback_url)
            for aid in self._colab.creds.list_account_ids()
        ]

    def all_status(self, *, base_url: str = "") -> dict[str, Any]:
        clean = base_url.rstrip("/")
        colab_cb = f"{clean}/api/oauth/colab/callback" if clean else "/api/oauth/colab/callback"
        drive_cb = f"{clean}/api/oauth/drive/callback" if clean else "/api/oauth/drive/callback"
        return {
            "colab": self.status("colab", callback_url=colab_cb),
            "drive": self.status("drive", callback_url=drive_cb),
            "active_colab_account": self._colab.creds.active_account_id,
            "colab_accounts": self.list_colab_accounts(callback_url=colab_cb),
        }

    def create_colab_account(self, *, account_id: str = "", label: str = "") -> dict[str, Any]:
        existing = set(self._colab.creds.list_account_ids())
        if account_id.strip():
            aid = normalize_colab_account_id(account_id)
        else:
            idx = 2
            while f"account{idx}" in existing:
                idx += 1
            aid = f"account{idx}"
        clean_label = label.strip() or aid
        meta = [
            dict(x)
            for x in (self._db.get_setting("colab_accounts", []) or [])
            if isinstance(x, dict) and x.get("id")
        ]
        found = next((x for x in meta if x["id"] == aid), None)
        if found:
            found["label"] = clean_label
        else:
            meta.append({"id": aid, "label": clean_label})
        self._db.set_setting("colab_accounts", meta)
        rec = self._colab.creds.read_record(aid)
        if rec:
            rec["label"] = clean_label
            self._colab.creds.write_record(rec, aid)
        return {
            "ok": True,
            "account": self.status("colab", account_id=aid),
            "colab_accounts": self.list_colab_accounts(),
        }

    def delete_colab_account(self, account_id: str) -> dict[str, Any]:
        aid = normalize_colab_account_id(account_id)
        if aid == DEFAULT_COLAB_ACCOUNT_ID:
            raise ValueError("主账号 (default) 不可删除，如需清除授权请点击「解绑」")
        self._colab.creds.delete_record(aid)
        meta = [
            dict(x)
            for x in (self._db.get_setting("colab_accounts", []) or [])
            if isinstance(x, dict) and x.get("id") and x.get("id") != aid
        ]
        self._db.set_setting("colab_accounts", meta)
        if self._colab.creds.active_account_id == aid:
            self._colab.creds.set_active_account_id(DEFAULT_COLAB_ACCOUNT_ID)
        self._colab.invalidate_quota()
        return {
            "ok": True,
            "active_colab_account": self._colab.creds.active_account_id,
            "colab_accounts": self.list_colab_accounts(),
        }

    def set_active_colab_account(self, account_id: str) -> dict[str, Any]:
        aid = self._colab.creds.set_active_account_id(account_id)
        self._colab.invalidate_quota()
        return {
            "ok": True,
            "active_colab_account": aid,
            "colab_accounts": self.list_colab_accounts(),
        }

    def start_pkce(self, purpose: str, payload: dict[str, Any], *, callback_url: str = "") -> dict[str, Any]:
        purpose = _validate_purpose(purpose)
        self._prune_flows()
        aid = (
            None
            if purpose == "drive"
            else (
                normalize_colab_account_id(payload.get("account_id"))
                if payload.get("account_id")
                else self._colab.creds.active_account_id
            )
        )
        existing = self._read_rec(purpose, aid)
        fallback_default = self._read_rec("colab", DEFAULT_COLAB_ACCOUNT_ID) if (purpose == "colab" and aid != DEFAULT_COLAB_ACCOUNT_ID) else {}
        parsed = _parse_client_json(payload.get("client_json")) if payload.get("client_json") else {"client_id": "", "client_secret": "", "redirect_uris": []}

        client_id = (
            parsed["client_id"]
            or str(payload.get("client_id") or "").strip()
            or str(existing.get("client_id") or "").strip()
            or str(fallback_default.get("client_id") or "").strip()
        )
        if not client_id:
            raise ValueError(f"请先填写或粘贴 {purpose.upper()} 的 Google OAuth Client ID")

        client_secret = (
            parsed["client_secret"]
            or str(payload.get("client_secret") or "").strip()
            or (str(existing.get("client_secret") or "").strip() if existing.get("client_id") == client_id else "")
            or (str(fallback_default.get("client_secret") or "").strip() if fallback_default.get("client_id") == client_id else "")
        )
        flow_mode = str(payload.get("flow_mode") or "manual").strip().lower()
        redirect_uri = str(payload.get("redirect_uri") or "").strip()
        if not redirect_uri:
            redirect_uri = (callback_url or f"/api/oauth/{purpose}/callback") if flow_mode == "web_callback" else DEFAULT_MANUAL_REDIRECT_URI

        verifier, challenge = _pkce_pair()
        state = secrets.token_urlsafe(24)
        flow_id = secrets.token_urlsafe(16)
        now = time.time()
        scopes = list(DEFAULT_SCOPES[purpose])

        self._flows[flow_id] = {
            "flow_id": flow_id,
            "purpose": purpose,
            "account_id": aid,
            "label": str(payload.get("label") or "").strip(),
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "scopes": scopes,
            "code_verifier": verifier,
            "state": state,
            "expires_at": now + FLOW_TTL_SECONDS,
        }
        self._state_index[state] = flow_id

        query = urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "scope": " ".join(scopes),
                "access_type": "offline",
                "prompt": "consent",
                "include_granted_scopes": "true",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "state": state,
            }
        )
        return {
            "flow_id": flow_id,
            "purpose": purpose,
            "account_id": aid,
            "auth_url": f"{GOOGLE_AUTH_URL}?{query}",
            "redirect_uri": redirect_uri,
            "state": state,
        }

    async def _fetch_email(self, access_token: str) -> str:
        try:
            async with self._http_client_factory(timeout=15) as client:
                r = await client.get(GOOGLE_USERINFO_URL, headers={"Authorization": f"Bearer {access_token}"})
            if r.status_code == 200:
                return str(r.json().get("email") or "").strip()
        except Exception:
            pass
        return ""

    async def exchange(
        self,
        purpose: str,
        *,
        code_or_url: str,
        flow_id: str = "",
        state: str = "",
    ) -> dict[str, Any]:
        purpose = _validate_purpose(purpose)
        self._prune_flows()
        code, extracted_state = _extract_code_and_state(code_or_url)
        lookup_state = (extracted_state or state or "").strip()
        fid = flow_id.strip() or (self._state_index.get(lookup_state, "") if lookup_state else "")
        flow = self._flows.pop(fid, None)
        if not flow and not fid and len(self._flows) == 1:
            _, only_flow = self._flows.popitem()
            if only_flow["purpose"] == purpose:
                flow = only_flow
        if not flow or flow["purpose"] != purpose:
            raise ValueError("授权会话已过期或不存在，请重新点击「生成授权链接」")
        self._state_index.pop(flow["state"], None)

        form = {
            "grant_type": "authorization_code",
            "code": code,
            "client_id": flow["client_id"],
            "redirect_uri": flow["redirect_uri"],
            "code_verifier": flow["code_verifier"],
        }
        if flow["client_secret"]:
            form["client_secret"] = flow["client_secret"]

        async with self._http_client_factory(timeout=30) as client:
            resp = await client.post(GOOGLE_TOKEN_URL, data=form)
        if resp.status_code != 200:
            raise ValueError(f"授权码换取令牌失败（HTTP {resp.status_code}）：{resp.text[:240]}")

        tok = resp.json()
        access_token = str(tok.get("access_token") or "").strip()
        aid = flow.get("account_id")
        existing = self._read_rec(purpose, aid)
        refresh_token = str(tok.get("refresh_token") or existing.get("refresh_token") or "").strip()
        if not refresh_token:
            raise ValueError("Google 未返回 refresh_token，请在账号权限中移除旧授权后重试")
        email = await self._fetch_email(access_token) or str(existing.get("account_email") or "")

        record = {
            "client_id": flow["client_id"],
            "client_secret": flow["client_secret"],
            "access_token": access_token,
            "refresh_token": refresh_token,
            "expires_at": time.time() + int(tok.get("expires_in") or 3600),
            "token_uri": GOOGLE_TOKEN_URL,
            "scopes": str(tok.get("scope") or "").split() or flow["scopes"],
            "account_email": email,
            "updated_at": time.time(),
        }
        if purpose == "colab":
            lbl = flow.get("label") or existing.get("label")
            if lbl:
                record["label"] = lbl
            self._colab.creds.write_record(record, aid)
            self._colab.invalidate_quota()
        else:
            atomic_write_private_json(self._drive_oauth.cred_path, record)

        return {"ok": True, "purpose": purpose, "account_email": email, "status": self.status(purpose, account_id=aid)}

    async def import_credentials(
        self,
        purpose: str,
        *,
        credentials: dict[str, Any] | str,
        account_id: str | None = None,
        label: str = "",
        verify: bool = True,
    ) -> dict[str, Any]:
        purpose = _validate_purpose(purpose)
        parsed = json.loads(credentials) if isinstance(credentials, str) else credentials
        if not isinstance(parsed, dict):
            raise ValueError("凭据内容必须是合法的 JSON 对象")
        client_id = str(parsed.get("client_id") or "").strip()
        client_secret = str(parsed.get("client_secret") or "").strip()
        refresh_token = str(parsed.get("refresh_token") or "").strip()
        if not client_id or not refresh_token:
            raise ValueError("凭据 JSON 必须包含 client_id 与 refresh_token")

        aid = None if purpose == "drive" else (normalize_colab_account_id(account_id) if account_id else self._colab.creds.active_account_id)
        record: dict[str, Any] = {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "token_uri": str(parsed.get("token_uri") or GOOGLE_TOKEN_URL),
            "scopes": parsed.get("scopes") or DEFAULT_SCOPES[purpose],
            "account_email": str(parsed.get("account_email") or "").strip(),
            "updated_at": time.time(),
        }
        if purpose == "colab":
            final_label = label.strip() or str(parsed.get("label") or "").strip()
            if final_label:
                record["label"] = final_label

        if verify:
            form = {"grant_type": "refresh_token", "client_id": client_id, "refresh_token": refresh_token}
            if client_secret:
                form["client_secret"] = client_secret
            async with self._http_client_factory(timeout=30) as client:
                resp = await client.post(record["token_uri"], data=form)
            if resp.status_code != 200:
                raise ValueError(f"凭据 refresh_token 联网验活失败（HTTP {resp.status_code}）")
            tok = resp.json()
            record["access_token"] = str(tok.get("access_token") or "")
            record["expires_at"] = time.time() + int(tok.get("expires_in") or 3600)
            if not record["account_email"]:
                record["account_email"] = await self._fetch_email(record["access_token"])
        else:
            if parsed.get("access_token"):
                record["access_token"] = parsed["access_token"]
            if parsed.get("expires_at"):
                record["expires_at"] = parsed["expires_at"]

        if purpose == "colab":
            self._colab.creds.write_record(record, aid)
            self._colab.invalidate_quota()
        else:
            atomic_write_private_json(self._drive_oauth.cred_path, record)

        return {
            "ok": True,
            "purpose": purpose,
            "account_id": aid,
            "account_email": record.get("account_email", ""),
            "status": self.status(purpose, account_id=aid),
        }

    async def test_connection(self, purpose: str, account_id: str | None = None) -> dict[str, Any]:
        purpose = _validate_purpose(purpose)
        if purpose == "drive":
            res = self._drive_oauth.test_connection()
            return {**res, "status": self.status("drive")}

        aid = self._colab.creds.active_account_id if not account_id else normalize_colab_account_id(account_id)
        token = await self._colab.creds.get_access_token(force=True, account_id=aid)
        info = await self._colab.gpus(account_id=aid)
        rec = self._colab.creds.read_record(aid)
        if rec and not rec.get("account_email"):
            email = await self._fetch_email(token)
            if email:
                rec["account_email"] = email
                self._colab.creds.write_record(rec, aid)
        gpu_names = [g["id"] for g in (info.get("gpus") or [])]
        bal = info.get("balance")
        return {
            "ok": True,
            "purpose": "colab",
            "account_id": aid,
            "account_email": rec.get("account_email", ""),
            "balance": bal,
            "consumption_rate": info.get("consumption_rate"),
            "gpus": gpu_names,
            "detail": f"Colab 连通正常（可用 GPU：{'、'.join(gpu_names) if gpu_names else 'CPU'} · 余额 {bal if bal is not None else '—'} CU）",
            "status": self.status("colab", account_id=aid),
        }

    def disconnect(self, purpose: str, account_id: str | None = None) -> dict[str, Any]:
        purpose = _validate_purpose(purpose)
        if purpose == "drive":
            self._drive_oauth.clear_credentials()
            return {"ok": True, "purpose": "drive", "status": self.status("drive")}
        aid = self._colab.creds.active_account_id if not account_id else normalize_colab_account_id(account_id)
        self._colab.creds.delete_record(aid)
        self._colab.invalidate_quota()
        return {"ok": True, "purpose": "colab", "account_id": aid, "status": self.status("colab", account_id=aid)}
