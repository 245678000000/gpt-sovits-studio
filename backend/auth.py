"""管理员密码（scrypt）、30 天 Session Cookie、API Key 与 Worker Token 鉴权模块。"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import uuid
from datetime import timedelta
from typing import Any

from backend.config import SecretStore, StudioPaths, atomic_write_private_text
from backend.database import Database, utc_now, utc_now_iso

SESSION_COOKIE_NAME = "gsv_session"
SESSION_TTL_DAYS = 30


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def hash_password(password: str, salt_hex: str | None = None) -> str:
    """使用 scrypt 生成带盐密码摘要，格式为 scrypt$<salt>$<derived_hex>。"""
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """恒定时间校验明文密码与 scrypt 摘要。"""
    parts = (stored_hash or "").split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    _, salt_hex, expected_hex = parts
    candidate = hash_password(password, salt_hex=salt_hex).split("$")[2]
    return hmac.compare_digest(candidate, expected_hex)


class AuthManager:
    """统一管理管理员登录态、可吊销 API Key 与独立 Worker Token。"""

    def __init__(self, db: Database, paths: StudioPaths, secrets_store: SecretStore) -> None:
        self._db = db
        self._paths = paths
        self._secrets = secrets_store
        self.initial_password_generated: str | None = None
        self._ensure_admin_password()
        self._ensure_worker_token()

    def _ensure_admin_password(self) -> None:
        """首次启动初始化管理员密码：优先环境变量 ADMIN_PASSWORD，否则生成强随机密码并 0600 落盘。"""
        existing = self._db.get_setting("admin_password_hash")
        env_password = os.environ.get("ADMIN_PASSWORD", "").strip()
        if existing:
            return
        if env_password:
            password = env_password
        else:
            password = secrets.token_urlsafe(15)
            atomic_write_private_text(self._paths.admin_password_file, password + "\n")
            self.initial_password_generated = password
        self._db.set_setting("admin_password_hash", hash_password(password))

    def _ensure_worker_token(self) -> None:
        """确保存在独立的 X-Worker-Token，支持环境变量覆写。"""
        env_token = os.environ.get("WORKER_TOKEN", "").strip()
        if env_token:
            if self._secrets.get("worker_token") != env_token:
                self._secrets.update({"worker_token": env_token})
            return
        if not self._secrets.get("worker_token"):
            self._secrets.update({"worker_token": f"gsvw-{secrets.token_urlsafe(24)}"})

    # ---------------- 管理员登录与会话 ----------------

    def verify_admin_password(self, password: str) -> bool:
        stored = self._db.get_setting("admin_password_hash")
        return bool(stored and verify_password(password, stored))

    def change_admin_password(self, current_password: str, new_password: str) -> bool:
        if len(new_password.strip()) < 6:
            raise ValueError("新密码长度不能少于 6 位")
        if not self.verify_admin_password(current_password):
            return False
        self._db.set_setting("admin_password_hash", hash_password(new_password))
        # 修改密码后删除首次随机密码文件并清理旧会话
        if self._paths.admin_password_file.exists():
            try:
                self._paths.admin_password_file.unlink()
            except OSError:
                pass
        with self._db.transaction(immediate=True) as conn:
            conn.execute("DELETE FROM admin_sessions")
        return True

    def create_session(self, user_agent: str = "") -> str:
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_token(raw_token)
        now = utc_now()
        expires_at = (now + timedelta(days=SESSION_TTL_DAYS)).isoformat()
        with self._db.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO admin_sessions(token_hash, created_at, expires_at, user_agent)
                VALUES (?, ?, ?, ?)
                """,
                (token_hash, now.isoformat(), expires_at, user_agent[:200]),
            )
        return raw_token

    def verify_session(self, raw_token: str | None) -> bool:
        if not raw_token:
            return False
        token_hash = _hash_token(raw_token)
        now_iso = utc_now_iso()
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT expires_at FROM admin_sessions WHERE token_hash = ?",
                (token_hash,),
            ).fetchone()
            if not row:
                return False
            if row["expires_at"] < now_iso:
                conn.execute("DELETE FROM admin_sessions WHERE token_hash = ?", (token_hash,))
                return False
            return True

    def revoke_session(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        with self._db.transaction(immediate=True) as conn:
            conn.execute("DELETE FROM admin_sessions WHERE token_hash = ?", (_hash_token(raw_token),))

    # ---------------- 外部 API Key（gsv-...） ----------------

    def create_api_key(self, name: str) -> dict[str, Any]:
        clean_name = name.strip() or "未命名密钥"
        key_id = f"key_{uuid.uuid4().hex[:10]}"
        raw_key = f"gsv-{secrets.token_urlsafe(24)}"
        prefix = f"{raw_key[:10]}...{raw_key[-4:]}"
        now = utc_now_iso()
        with self._db.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO api_keys(id, name, key_prefix, key_hash, revoked, call_count, created_at)
                VALUES (?, ?, ?, ?, 0, 0, ?)
                """,
                (key_id, clean_name, prefix, _hash_token(raw_key), now),
            )
        return {
            "id": key_id,
            "name": clean_name,
            "key": raw_key,
            "key_prefix": prefix,
            "revoked": False,
            "call_count": 0,
            "last_used_at": None,
            "created_at": now,
        }

    def list_api_keys(self) -> list[dict[str, Any]]:
        with self._db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT id, name, key_prefix, revoked, call_count, last_used_at, created_at
                FROM api_keys
                ORDER BY created_at DESC
                """
            ).fetchall()
            return [
                {
                    **dict(r),
                    "revoked": bool(r["revoked"]),
                }
                for r in rows
            ]

    def verify_api_key(self, raw_key: str | None) -> dict[str, Any] | None:
        if not raw_key or not raw_key.startswith("gsv-"):
            return None
        key_hash = _hash_token(raw_key)
        now = utc_now_iso()
        with self._db.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ? AND revoked = 0",
                (key_hash,),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                "UPDATE api_keys SET call_count = call_count + 1, last_used_at = ? WHERE id = ?",
                (now, row["id"]),
            )
            return {
                "id": row["id"],
                "name": row["name"],
                "key_prefix": row["key_prefix"],
            }

    def revoke_api_key(self, key_id: str) -> bool:
        with self._db.transaction(immediate=True) as conn:
            cur = conn.execute("UPDATE api_keys SET revoked = 1 WHERE id = ?", (key_id,))
            return cur.rowcount > 0

    # ---------------- Worker Token ----------------

    def get_worker_token(self) -> str:
        return str(self._secrets.get("worker_token", ""))

    def verify_worker_token(self, candidate: str | None) -> bool:
        expected = self.get_worker_token()
        if not expected or not candidate:
            return False
        return hmac.compare_digest(expected, candidate.strip())

    def rotate_worker_token(self) -> str:
        new_token = f"gsvw-{secrets.token_urlsafe(24)}"
        self._secrets.update({"worker_token": new_token})
        return new_token
