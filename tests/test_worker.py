"""测试 GPU Worker：显存分档策略、LRU 缓存淘汰、api_v2 权重去重与端到端 Mock 联调。"""

from __future__ import annotations

import os
import time

import httpx
from fastapi.testclient import TestClient

from backend.audio_utils import synthesize_sine_wav
from backend.main import create_app
from worker.agent import StudioWorkerAgent
from worker.cache import LocalArtifactCache
from worker.engine import GptSoVitsApiV2Engine
from worker.gpu_profile import compute_vram_policy


def test_gpu_vram_policy_tiers():
    # 4GB 超低显存档
    p4 = compute_vram_policy(gpu_name="GTX 1650", vram_total_mb=4096, vram_free_mb=3500)
    assert p4.tier == "ultra_low_vram"
    assert p4.fp16_enabled is True
    assert p4.max_concurrency == 1
    assert p4.split_bucket is False

    # 8GB 主力档（RTX 3070 / 4060 / 3060 Ti）
    p8 = compute_vram_policy(gpu_name="RTX 3070", vram_total_mb=8192, vram_free_mb=7600, env_max_concurrency=4)
    assert p8.tier == "low_vram_8gb"
    assert p8.fp16_enabled is True
    assert p8.max_concurrency == 1  # 8GB 档强制单并发防 OOM
    assert p8.recommended_batch_size == 1
    assert p8.force_gc_after_task is True

    # 24GB 高显存档
    p24 = compute_vram_policy(gpu_name="RTX 4090", vram_total_mb=24576, vram_free_mb=22000, env_max_concurrency=2)
    assert p24.tier == "standard"
    assert p24.max_concurrency == 2
    assert p24.recommended_batch_size == 2

    # CPU 兜底
    p0 = compute_vram_policy(gpu_name="CPU", vram_total_mb=0, vram_free_mb=0)
    assert p0.tier == "cpu_fallback"
    assert p0.fp16_enabled is False


def test_local_artifact_cache_lru(tmp_path):
    downloads = []

    def handler(req: httpx.Request) -> httpx.Response:
        downloads.append(str(req.url))
        # 每个测试文件 600KB
        return httpx.Response(200, content=b"A" * (600 * 1024))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cache = LocalArtifactCache(tmp_path / "cache", max_bytes=1024 * 1024)  # 上限 1MB

    p1 = cache.ensure_downloaded(key="models/a.ckpt", url="https://s3/a.ckpt", http_client=client)
    # 二次获取命中缓存，不重复下载
    p1_again = cache.ensure_downloaded(key="models/a.ckpt", url="https://s3/a.ckpt", http_client=client)
    assert p1 == p1_again
    assert len(downloads) == 1

    # 把 p1 的访问时间拨早一点，再下载第二个 600KB 文件，触发 LRU 淘汰 p1
    old = time.time() - 100
    os.utime(p1, (old, old))
    p2 = cache.ensure_downloaded(key="models/b.pth", url="https://s3/b.pth", http_client=client)
    assert p2.exists()
    assert not p1.exists()


def test_gpt_sovits_api_v2_weight_switch_dedup(tmp_path):
    calls = []
    valid_wav = synthesize_sine_wav(0.5)

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.url.path, dict(req.url.params)))
        if req.url.path in ("/set_gpt_weights", "/set_sovits_weights"):
            return httpx.Response(200, text="success")
        if req.url.path == "/tts":
            return httpx.Response(200, content=valid_wav)
        return httpx.Response(404)

    engine = GptSoVitsApiV2Engine(
        base_url="http://127.0.0.1:9880",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    profile = compute_vram_policy(gpu_name="RTX 4060", vram_total_mb=8192, vram_free_mb=7200)
    ref_file = tmp_path / "ref.wav"
    ref_file.write_bytes(valid_wav)
    gpt_file = tmp_path / "m.ckpt"
    gpt_file.write_bytes(b"ckpt")
    sovits_file = tmp_path / "m.pth"
    sovits_file.write_bytes(b"pth")

    snap = {"text": "测试一", "text_lang": "zh", "prompt_text": "参考", "prompt_lang": "zh", "batch_size": 8}
    wav1, dur1 = engine.synthesize(
        ref_audio_path=ref_file,
        snapshot=snap,
        profile=profile,
        gpt_weights_path=gpt_file,
        sovits_weights_path=sovits_file,
    )
    assert wav1[:4] == b"RIFF" and dur1 > 0.3
    # 相同权重第二次推理不应重复调用 set_gpt_weights / set_sovits_weights
    engine.synthesize(
        ref_audio_path=ref_file,
        snapshot=snap,
        profile=profile,
        gpt_weights_path=gpt_file,
        sovits_weights_path=sovits_file,
    )
    paths = [c[0] for c in calls]
    assert paths == ["/set_gpt_weights", "/set_sovits_weights", "/tts", "/tts"]


def test_worker_agent_end_to_end_with_control_plane(tmp_path, monkeypatch):
    """直接让 StudioWorkerAgent (--mock-engine) 对接真实控制面 ASGI 应用跑通完整合成流程。"""
    monkeypatch.setenv("ADMIN_PASSWORD", "admin-pass-777")
    monkeypatch.setenv("WORKER_TOKEN", "gsvw-e2e-tok")
    app = create_app(root_override=tmp_path / "studio")

    with TestClient(app) as client:
        client.post("/api/auth/login", json={"password": "admin-pass-777"})
        client.patch("/api/settings", json={"compute": {"auto_start_gpu": False}})

        # 上传参考音频建声音并提交合成任务
        voice = client.post(
            "/api/voices",
            data={"name": "客服小甜", "prompt_text": "您好，请问有什么可以帮您？", "prompt_lang": "zh"},
            files={"ref_audio": ("ref.wav", synthesize_sine_wav(0.5), "audio/wav")},
        ).json()
        task = client.post(
            "/api/tasks",
            data={"voice_id": voice["id"], "text": "您的订单已经发货，请注意查收。", "text_lang": "zh"},
        ).json()

        # Worker Agent 复用 TestClient 作为底层 HTTP 客户端完成注册、领单、合成与上传
        agent = StudioWorkerAgent(
            control_plane_url="http://testserver",
            worker_token="gsvw-e2e-tok",
            worker_id="w-mock-8gb",
            cache_dir=tmp_path / "worker-cache",
            mock_engine=True,
            http_client=client,
        )
        agent.register()
        assert agent.poll_and_execute_once() is True
        assert agent.poll_and_execute_once() is False

        # 验证任务状态已变为 succeeded 且音频可完整下载
        done_task = client.get(f"/api/tasks/{task['id']}").json()
        assert done_task["status"] == "succeeded"
        assert done_task["output_duration"] >= 0.8
        wav_resp = client.get(f"/api/tasks/{task['id']}/audio")
        assert wav_resp.status_code == 200
        assert wav_resp.content[:4] == b"RIFF"
