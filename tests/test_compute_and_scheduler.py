"""测试算力 Provider（RunPod/AutoDL/Webhook）、按需开机与防误杀空闲看门狗。"""

from __future__ import annotations

from datetime import timedelta

import httpx
import pytest

from backend.audio_utils import synthesize_sine_wav
from backend.auth import AuthManager
from backend.config import SecretStore, StudioPaths
from backend.database import Database, utc_now
from backend.events import EventBus
from backend.providers.autodl import AutoDLProvider
from backend.providers.base import ComputeProvider, ComputeStatus
from backend.providers.manual import ManualWebhookProvider
from backend.providers.runpod import RunPodProvider
from backend.services import StudioService
from backend.storage.factory import StorageManager


def test_runpod_and_autodl_and_webhook_providers():
    # 1. RunPod GraphQL Mock
    def runpod_handler(req: httpx.Request) -> httpx.Response:
        body = req.content.decode("utf-8")
        if "podResume" in body:
            return httpx.Response(200, json={"data": {"podResume": {"id": "pod-1", "desiredStatus": "RUNNING", "costPerHr": 0.24}}})
        if "podStop" in body:
            return httpx.Response(200, json={"data": {"podStop": {"id": "pod-1", "desiredStatus": "EXITED"}}})
        return httpx.Response(
            200,
            json={
                "data": {
                    "pod": {
                        "id": "pod-1",
                        "name": "gsv-rtx3070",
                        "desiredStatus": "RUNNING",
                        "costPerHr": 0.24,
                        "machine": {"gpuDisplayName": "RTX 3070"},
                    }
                }
            },
        )

    rp = RunPodProvider(api_key="rp_key", pod_id="pod-1", http_client=httpx.Client(transport=httpx.MockTransport(runpod_handler)))
    assert rp.start().state == "starting"
    st = rp.status()
    assert st.state == "running"
    assert st.gpu_name == "RTX 3070"
    assert rp.stop().state == "stopped"

    # 2. AutoDL Mock
    def autodl_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/power_on") or req.url.path.endswith("/power_off"):
            return httpx.Response(200, json={"code": "Success", "data": {}})
        return httpx.Response(
            200,
            json={
                "code": "Success",
                "data": {"list": [{"uuid": "au-88", "status": "running", "gpu_name": "RTX 4060 Ti 8GB"}]},
            },
        )

    ad = AutoDLProvider(api_token="ad-tok", instance_uuid="au-88", http_client=httpx.Client(transport=httpx.MockTransport(autodl_handler)))
    assert ad.start().state == "starting"
    assert ad.status().gpu_name == "RTX 4060 Ti 8GB"
    assert ad.stop().state == "stopped"

    # 3. Webhook Mock
    calls = []

    def wh_handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, str(req.url), req.headers.get("X-Token")))
        return httpx.Response(200, json={"state": "starting" if "start" in str(req.url) else "stopped"})

    mw = ManualWebhookProvider(
        start_webhook_url="https://hooks.local/start",
        stop_webhook_url="https://hooks.local/stop",
        webhook_header_name="X-Token",
        webhook_secret="sec-1",
        http_client=httpx.Client(transport=httpx.MockTransport(wh_handler)),
    )
    assert mw.start().state == "starting"
    assert mw.stop().state == "stopped"
    assert len(calls) == 2 and calls[0][2] == "sec-1"


class _SpyProvider(ComputeProvider):
    provider_name = "spy"

    def __init__(self) -> None:
        self.start_calls = 0
        self.stop_calls = 0

    def start(self) -> ComputeStatus:
        self.start_calls += 1
        return ComputeStatus(provider="spy", state="starting", detail="spy starting")

    def stop(self) -> ComputeStatus:
        self.stop_calls += 1
        return ComputeStatus(provider="spy", state="stopped", detail="spy stopped")

    def status(self) -> ComputeStatus:
        return ComputeStatus(provider="spy", state="running", detail="spy running")


@pytest.mark.asyncio
async def test_auto_start_and_idle_watchdog_safeguards(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "pwd123456")
    paths = StudioPaths.from_env(root_override=tmp_path)
    db = Database(paths.db_path)
    secrets = SecretStore(paths.private_dir)
    auth = AuthManager(db, paths, secrets)
    storage = StorageManager(db, paths, secrets)
    bus = EventBus()
    spy = _SpyProvider()

    svc = StudioService(
        paths=paths,
        db=db,
        secrets_store=secrets,
        auth=auth,
        storage_manager=storage,
        event_bus=bus,
        provider_factory=lambda _s, _sec: spy,
    )
    svc.update_settings({"compute": {"runtime_mode": "temporary", "idle_timeout_minutes": 5, "auto_start_gpu": True}})

    # 创建声音并在无在线 Worker 时提交任务：应自动触发开机并将任务设为 starting_gpu
    voice = svc.create_voice(
        name="旁白女声",
        prompt_text="欢迎使用语音合成系统",
        prompt_lang="zh",
        audio_bytes=synthesize_sine_wav(0.5),
        filename="ref.wav",
    )
    task = await svc.submit_tts_task(text="你好世界", text_lang="zh", voice_id=voice["id"])
    assert spy.start_calls == 1
    assert task["status"] == "starting_gpu"

    # Worker 上线并领任务完成
    db.upsert_worker({"id": "w-8gb", "name": "8G卡", "gpu_name": "RTX 3070 8GB", "vram_total_mb": 8192})
    # 任务仍未完成时即使超时也不得触发自动关机
    assert await svc.idle_watchdog_tick(now=utc_now() + timedelta(minutes=20)) is False
    assert spy.stop_calls == 0

    polled = svc.poll_task_for_worker("w-8gb", "http://127.0.0.1:8795")
    assert polled is not None
    svc.finalize_worker_task_success(
        task_id=task["id"],
        worker_id="w-8gb",
        output_audio_key=polled["transfers"]["output_audio"]["key"],
        output_duration=1.2,
        output_size=32000,
    )

    # 仅空闲 2 分钟（小于 5 分钟阈值）不得关机
    assert await svc.idle_watchdog_tick(now=utc_now() + timedelta(minutes=2)) is False
    assert spy.stop_calls == 0

    # 切换为常驻模式（persistent）时，即便空闲 60 分钟也不得自动关机
    svc.update_settings({"compute": {"runtime_mode": "persistent"}})
    assert await svc.idle_watchdog_tick(now=utc_now() + timedelta(minutes=60)) is False
    assert spy.stop_calls == 0

    # 切回临时模式且空闲超过 5 分钟：精准触发自动释放并标记 Worker 离线
    svc.update_settings({"compute": {"runtime_mode": "temporary"}})
    assert await svc.idle_watchdog_tick(now=utc_now() + timedelta(minutes=6)) is True
    assert spy.stop_calls == 1
    assert len(db.list_online_workers()) == 0
