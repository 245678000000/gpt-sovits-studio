"""测试控制面基础层：配置私密文件权限、鉴权与 SQLite WAL 原子调度。"""

from __future__ import annotations

import os
import stat
from datetime import timedelta

from backend.auth import AuthManager
from backend.config import SecretStore, StudioPaths, mask_secret
from backend.database import Database, utc_now


def _build_env(tmp_path):
    paths = StudioPaths.from_env(root_override=tmp_path)
    db = Database(paths.db_path)
    secrets_store = SecretStore(paths.private_dir)
    auth = AuthManager(db, paths, secrets_store)
    return paths, db, secrets_store, auth


def test_initial_password_and_session_lifecycle(tmp_path, monkeypatch):
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    monkeypatch.delenv("WORKER_TOKEN", raising=False)
    paths, db, secrets_store, auth = _build_env(tmp_path)

    # 首次启动自动生成随机管理员密码并以 0600 权限落盘
    assert paths.admin_password_file.exists()
    mode = stat.S_IMODE(os.stat(paths.admin_password_file).st_mode)
    assert mode == 0o600
    initial_pwd = paths.admin_password_file.read_text(encoding="utf-8").strip()
    assert auth.verify_admin_password(initial_pwd) is True
    assert auth.verify_admin_password("wrong-password") is False

    # Session 创建、验证与吊销
    token = auth.create_session("pytest-agent")
    assert auth.verify_session(token) is True
    auth.revoke_session(token)
    assert auth.verify_session(token) is False

    # 修改密码会清除旧会话并删除初始密码明文文件
    token2 = auth.create_session("pytest-agent")
    assert auth.change_admin_password(initial_pwd, "new-strong-pass-123") is True
    assert auth.verify_admin_password("new-strong-pass-123") is True
    assert auth.verify_session(token2) is False
    assert not paths.admin_password_file.exists()


def test_api_key_and_worker_token_rotation(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "test-pass-123")
    monkeypatch.delenv("WORKER_TOKEN", raising=False)
    paths, db, secrets_store, auth = _build_env(tmp_path)

    created = auth.create_api_key("OpenClaw Agent")
    raw_key = created["key"]
    assert raw_key.startswith("gsv-")

    verified = auth.verify_api_key(raw_key)
    assert verified is not None
    assert verified["name"] == "OpenClaw Agent"

    keys = auth.list_api_keys()
    assert len(keys) == 1
    assert keys[0]["call_count"] == 1
    assert "key" not in keys[0]

    assert auth.revoke_api_key(created["id"]) is True
    assert auth.verify_api_key(raw_key) is None

    # Worker Token 权限检查与轮换
    t1 = auth.get_worker_token()
    assert t1.startswith("gsvw-")
    assert auth.verify_worker_token(t1) is True
    assert stat.S_IMODE(os.stat(secrets_store.path).st_mode) == 0o600

    t2 = auth.rotate_worker_token()
    assert t2 != t1
    assert auth.verify_worker_token(t1) is False
    assert auth.verify_worker_token(t2) is True
    assert mask_secret("sk-1234567890abcdef") == "sk-1...cdef"


def test_task_atomic_claim_and_lease_reclaim(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "test-pass-123")
    _, db, _, _ = _build_env(tmp_path)

    task = db.create_task(
        text="你好，这是一段语音测试",
        text_lang="zh",
        snapshot={"text": "你好，这是一段语音测试", "speed_factor": 1.0},
        max_retries=1,
    )
    assert task["status"] == "queued"

    # 两个 Worker 依次竞争领取，只有一个能拿到任务
    claimed_1 = db.claim_next_task(worker_id="w1", gpu_name="RTX 3070 8GB", lease_seconds=60)
    claimed_2 = db.claim_next_task(worker_id="w2", gpu_name="RTX 4060 8GB", lease_seconds=60)
    assert claimed_1 is not None
    assert claimed_1["id"] == task["id"]
    assert claimed_1["status"] == "running"
    assert claimed_2 is None

    # 模拟租约超期：第 1 次超期应自动退回 queued 并递增 retry_count
    future = utc_now() + timedelta(seconds=120)
    reclaimed = db.reclaim_expired_tasks(now=future)
    assert len(reclaimed) == 1
    assert reclaimed[0]["status"] == "queued"
    assert reclaimed[0]["retry_count"] == 1

    # 再次领取并再次超期：超出 max_retries=1 后应标记 failed
    claimed_again = db.claim_next_task(worker_id="w2", gpu_name="RTX 4060 8GB", lease_seconds=60)
    assert claimed_again is not None
    reclaimed_final = db.reclaim_expired_tasks(now=utc_now() + timedelta(seconds=120))
    assert len(reclaimed_final) == 1
    assert reclaimed_final[0]["status"] == "failed"

    # 手动恢复重试应重置状态回 queued
    retried = db.retry_task(task["id"])
    assert retried is not None
    assert retried["status"] == "queued"
    assert retried["retry_count"] == 0
