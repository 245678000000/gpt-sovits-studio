"""测试 Google Colab 多槽位 OAuth、CU 额度查询、抢卡策略、隧道推理与空闲看门狗。"""

from __future__ import annotations

import base64
import json
import time

import httpx
import pytest

from backend.audio_utils import synthesize_sine_wav
from backend.auth import AuthManager
from backend.colab_runtime import ColabRuntime
from backend.config import SecretStore, StudioPaths
from backend.database import Database
from backend.events import EventBus
from backend.oauth_manager import UnifiedOAuthManager
from backend.services import StudioService
from backend.storage.factory import StorageManager


def _make_mock_colab_client(assign_fail_times: int = 0):
    state = {"assign_attempts": 0, "unassigned": []}

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        path = req.url.path
        if url.startswith("https://oauth2.googleapis.com/token"):
            return httpx.Response(200, json={"access_token": "ya29.colab-ok", "expires_in": 3600})
        if url.startswith("https://www.googleapis.com/oauth2/v2/userinfo"):
            return httpx.Response(200, json={"email": "colab-user@example.com"})
        if path == "/tun/m/ccu-info":
            body = ")]}'\n" + json.dumps([120.5, 1.96, 0, ["T4", "L4", "A100", "G4"]])
            return httpx.Response(200, text=body)
        if path == "/tun/m/assignments":
            return httpx.Response(200, text=")]}'\n[]")
        if path == "/tun/m/assign":
            if req.method == "GET":
                state["assign_attempts"] += 1
                if state["assign_attempts"] <= assign_fail_times:
                    return httpx.Response(503, text=json.dumps({"outcome": "NO_RUNTIMES"}))
                return httpx.Response(200, text=")]}'\n" + json.dumps({"token": "tok-confirm"}))
            return httpx.Response(
                200,
                text=")]}'\n"
                + json.dumps(
                    {
                        "endpoint": "m-s-test123",
                        "runtimeProxyInfo": {
                            "url": "https://proxy.colab.test",
                            "token": "px-tok",
                            "tokenExpiresInSeconds": 3600,
                        },
                    }
                ),
            )
        if path.startswith("/tun/m/unassign/"):
            if req.method == "GET":
                return httpx.Response(200, text=")]}'\n" + json.dumps({"token": "unassign-tok"}))
            state["unassigned"].append(path)
            return httpx.Response(200, text=")]}'\n{}")
        return httpx.Response(404)

    def factory(timeout=30):
        return httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=timeout)

    return factory, state


@pytest.mark.asyncio
async def test_colab_multi_slots_quota_and_retry(tmp_path):
    paths = StudioPaths.from_env(root_override=tmp_path)
    db = Database(paths.db_path)
    secrets = SecretStore(paths.private_dir)
    storage = StorageManager(db, paths, secrets)
    factory, mock_state = _make_mock_colab_client(assign_fail_times=1)

    colab = ColabRuntime(paths, db, http_client_factory=factory)
    colab._min_retry_interval = 0.0
    colab._sleep = lambda _s: _noop_sleep()
    colab._jitter_fn = lambda _a, _b: 0.0
    oauth = UnifiedOAuthManager(db, colab, storage.drive_oauth, http_client_factory=factory)

    # 1. 创建自定义槽位并导入凭据（带实时验活）
    oauth.create_colab_account(account_id="main-gpu", label="主力算力")
    oauth.set_active_colab_account("main-gpu")
    imported = await oauth.import_credentials(
        "colab",
        account_id="main-gpu",
        label="主力算力",
        credentials={"client_id": "demo-client-id.apps.googleusercontent.com", "refresh_token": "1//rf-test"},
        verify=True,
    )
    assert imported["ok"] is True
    assert imported["account_email"] == "colab-user@example.com"

    # 2. 连通性探测返回 120.5 CU 余额与可用 GPU
    conn = await oauth.test_connection("colab", account_id="main-gpu")
    assert conn["ok"] is True
    assert conn["balance"] == 120.5
    assert "T4" in conn["gpus"] and "G4" in conn["gpus"]

    # 3. 模拟抢卡（第 1 次 503 无卡 -> 自动重试第 2 次抢到 T4 -> 模拟内核执行 bootstrap 成功）
    async def fake_execute(code: str, **_kwargs):
        return {
            "stdout": 'STUDIO_SOVITS_READY:{"ok": true, "gpu": "Tesla T4", "memory_used": 1073741824, "memory_total": 16106127360}\n',
            "stderr": "",
            "executionError": None,
        }

    colab.execute = fake_execute  # type: ignore[method-assign]
    snap = await colab.start(
        gpu="T4",
        mode="temporary",
        account_id="main-gpu",
        gpu_strategy="fallback",
        auto_retry=True,
        max_retries=2,
        retry_interval=0.0,
    )
    assert snap["state"] == "ready"
    assert snap["actual_gpu"] == "Tesla T4"
    assert mock_state["assign_attempts"] == 2


async def _noop_sleep():
    return None


@pytest.mark.asyncio
async def test_colab_task_execution_and_idle_watchdog(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "pwd123456")
    paths = StudioPaths.from_env(root_override=tmp_path)
    db = Database(paths.db_path)
    secrets = SecretStore(paths.private_dir)
    auth = AuthManager(db, paths, secrets)
    storage = StorageManager(db, paths, secrets)
    svc = StudioService(
        paths=paths,
        db=db,
        secrets_store=secrets,
        auth=auth,
        storage_manager=storage,
        event_bus=EventBus(),
    )
    svc.update_settings({"compute": {"auto_start_gpu": False, "idle_timeout_minutes": 10}})

    # 模拟 Colab 已经处于 ready 状态
    ready_ts = time.time() - 100
    svc.colab._save(
        state="ready",
        gpu="T4",
        actual_gpu="Tesla T4",
        mode="temporary",
        endpoint="m-s-ready",
        ready_at=ready_ts,
        last_activity=ready_ts,
    )
    out_wav = synthesize_sine_wav(1.1, frequency_hz=500.0)

    async def fake_execute(code: str, **_kwargs):
        return {
            "stdout": "GSV_WAV_B64:" + base64.b64encode(out_wav).decode("ascii") + "\n",
            "stderr": "",
            "executionError": None,
        }

    svc.colab.execute = fake_execute  # type: ignore[method-assign]

    # 创建声音、提交任务、让 Colab 隧道执行器消费任务
    voice = svc.create_voice(
        name="Colab克隆音色",
        prompt_text="你好，测试 Colab 隧道推理。",
        prompt_lang="zh",
        audio_bytes=synthesize_sine_wav(0.5),
        filename="ref.wav",
    )
    task = await svc.submit_tts_task(text="这条语音通过 Colab 隧道直接合成。", text_lang="zh", voice_id=voice["id"])
    worked = await svc.process_one_colab_task()
    assert worked is True

    done = db.get_task(task["id"])
    assert done["status"] == "succeeded"
    assert done["gpu_name"] == "Tesla T4"
    saved = storage.get_backend().get_bytes(done["output_audio_key"])
    assert saved[:4] == b"RIFF"

    # 验证空闲看门狗：刚跑完不关机，空闲超 10 分钟后自动触发释放
    stopped_flag = {"called": False}

    async def fake_stop(**_kwargs):
        stopped_flag["called"] = True
        svc.colab._save(state="off", endpoint="")
        return svc.colab.public_snapshot()

    svc.colab.stop = fake_stop  # type: ignore[method-assign]
    assert await svc.colab_idle_watchdog_tick(now_ts=time.time() + 60) is False
    assert await svc.colab_idle_watchdog_tick(now_ts=time.time() + 700) is True
    assert stopped_flag["called"] is True


@pytest.mark.asyncio
async def test_colab_post_503_with_empty_assignments_does_not_lock_unknown(tmp_path):
    """回归测试：POST /tun/m/assign 返回 503 且对账列表为空 [] 时，应落回 error 而非卡死在 allocation_unknown。"""
    paths = StudioPaths.from_env(root_override=tmp_path)
    db = Database(paths.db_path)

    def handler(req: httpx.Request) -> httpx.Response:
        if str(req.url).startswith("https://oauth2.googleapis.com/token"):
            return httpx.Response(200, json={"access_token": "ya29.ok", "expires_in": 3600})
        if req.url.path == "/tun/m/ccu-info":
            return httpx.Response(200, text=")]}'\n" + json.dumps([100.0, 0.0, 0, ["T4", "L4"]]))
        if req.url.path == "/tun/m/assignments":
            return httpx.Response(200, text=")]}'\n[]")
        if req.url.path == "/tun/m/assign" and req.method == "GET":
            return httpx.Response(200, text=")]}'\n" + json.dumps({"token": "tok-1"}))
        if req.url.path == "/tun/m/assign" and req.method == "POST":
            return httpx.Response(503, text=json.dumps({"outcome": "NO_RUNTIMES"}))
        return httpx.Response(404)

    colab = ColabRuntime(
        paths,
        db,
        http_client_factory=lambda timeout=30: httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=timeout),
    )
    colab.creds.write_record({"client_id": "cid", "refresh_token": "rt", "access_token": "at", "expires_at": time.time() + 3600})

    with pytest.raises(Exception):
        await colab.start(gpu="T4", mode="temporary", gpu_strategy="single", auto_retry=False)

    assert colab.handle["state"] == "error"
    # 确认无需手动复位，紧接着就可以重新发起申请
    snap = colab.reserve_start(gpu="L4", mode="temporary")
    assert snap["state"] == "allocating"


@pytest.mark.asyncio
async def test_colab_start_injects_drive_cache_without_leaking_token(tmp_path):
    """验证开机与重部署注入短期 Drive 加速包上下文，且令牌绝不泄露到日志或状态文件。"""
    import base64
    import re

    paths = StudioPaths.from_env(root_override=tmp_path)
    db = Database(paths.db_path)
    secret_tok = "ya29.super_secret_drive_short_token"

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/tun/m/ccu-info":
            return httpx.Response(200, text=")]}'\n" + json.dumps([120.0, 1.2, 1, ["T4"]]))
        if req.url.path == "/tun/m/assignments":
            return httpx.Response(200, text=")]}'\n[]")
        if req.url.path == "/tun/m/assign" and req.method == "GET":
            return httpx.Response(200, text=")]}'\n" + json.dumps({"token": "xsrf-ok"}))
        if req.url.path == "/tun/m/assign" and req.method == "POST":
            return httpx.Response(
                200,
                text=")]}'\n"
                + json.dumps(
                    {
                        "endpoint": "ep-cache-1",
                        "accelerator": "T4",
                        "runtimeProxyInfo": {"url": "https://proxy.example", "token": "ptok"},
                    }
                ),
            )
        return httpx.Response(404)

    captured_code: list[str] = []

    def provider(archive_name: str):
        return {
            "access_token": secret_tok,
            "cache_folder_id": "folder_cache_123",
            "archive_name": archive_name,
        }

    colab = ColabRuntime(
        paths,
        db,
        http_client_factory=lambda timeout=30: httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=timeout),
        drive_cache_provider=provider,
    )
    async def _fast_sleep(_sec: float) -> None:
        return None

    colab._sleep = _fast_sleep
    colab.creds.write_record({"client_id": "cid", "refresh_token": "rt", "access_token": "at", "expires_at": time.time() + 3600})

    async def fake_execute(code: str, **_kwargs):
        captured_code.append(code)
        return {
            "stdout": 'STUDIO_SOVITS_READY:{"ok": true, "port": 9880, "gpu": "Tesla T4", "memory_used": 1024, "memory_total": 16384}\n',
            "executionError": None,
        }

    colab.execute = fake_execute  # type: ignore[method-assign]
    snap = await colab.start(gpu="T4", mode="temporary")
    assert snap["state"] == "ready"
    assert len(captured_code) == 1
    # 校验 base64 载荷中包含正确的 drive_cache 且消费后会被清理
    m = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", captured_code[0])
    assert m is not None
    decoded = json.loads(base64.b64decode(m.group(1)).decode("utf-8"))
    assert decoded["drive_cache"]["cache_folder_id"] == "folder_cache_123"
    assert decoded["drive_cache"]["access_token"] == secret_tok
    assert decoded["drive_cache"]["archive_name"].endswith(".tar.zst")
    assert "_studio_cfg.clear()" in captured_code[0]

    # 严格确保令牌从未出现在公开快照、日志或持久化磁盘文件中
    assert secret_tok not in json.dumps(snap, ensure_ascii=False)
    assert secret_tok not in (paths.data_dir / "colab_runtime.json").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_colab_start_gracefully_degrades_when_drive_cache_fails(tmp_path):
    """验证 Drive 加速包获取失败时优雅降级为在线安装，不阻断开机流程。"""
    paths = StudioPaths.from_env(root_override=tmp_path)
    db = Database(paths.db_path)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/tun/m/ccu-info":
            return httpx.Response(200, text=")]}'\n" + json.dumps([120.0, 1.2, 1, ["T4"]]))
        if req.url.path == "/tun/m/assignments":
            return httpx.Response(200, text=")]}'\n[]")
        if req.url.path == "/tun/m/assign" and req.method == "GET":
            return httpx.Response(200, text=")]}'\n" + json.dumps({"token": "xsrf-ok"}))
        if req.url.path == "/tun/m/assign" and req.method == "POST":
            return httpx.Response(
                200,
                text=")]}'\n"
                + json.dumps(
                    {
                        "endpoint": "ep-cache-2",
                        "accelerator": "T4",
                        "runtimeProxyInfo": {"url": "https://proxy.example", "token": "ptok"},
                    }
                ),
            )
        return httpx.Response(404)

    def broken_provider(_archive_name: str):
        raise RuntimeError("Drive 网络临时波动")

    colab = ColabRuntime(
        paths,
        db,
        http_client_factory=lambda timeout=30: httpx.AsyncClient(transport=httpx.MockTransport(handler), timeout=timeout),
        drive_cache_provider=broken_provider,
    )
    async def _fast_sleep(_sec: float) -> None:
        return None

    colab._sleep = _fast_sleep
    colab.creds.write_record({"client_id": "cid", "refresh_token": "rt", "access_token": "at", "expires_at": time.time() + 3600})

    async def fake_execute(code: str, **_kwargs):
        return {
            "stdout": 'STUDIO_SOVITS_READY:{"ok": true, "port": 9880, "gpu": "Tesla T4", "memory_used": 1024, "memory_total": 16384}\n',
            "executionError": None,
        }

    colab.execute = fake_execute  # type: ignore[method-assign]
    snap = await colab.start(gpu="T4", mode="temporary")
    assert snap["state"] == "ready"


