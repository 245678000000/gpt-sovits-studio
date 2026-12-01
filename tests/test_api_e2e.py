"""控制面全量 API 端到端集成测试（登录、脱敏、声音库、Worker 拉取、原生与 OpenAI API）。"""

from __future__ import annotations

import asyncio
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.audio_utils import synthesize_sine_wav
from backend.main import create_app


def test_full_studio_lifecycle_via_http(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "studio-pass-2026")
    monkeypatch.setenv("WORKER_TOKEN", "gsvw-test-token")
    app = create_app(root_override=tmp_path)

    with TestClient(app) as client:
        # 1. 健康检查与未登录拦截
        assert client.get("/api/health").json()["ok"] is True
        assert client.get("/api/voices").status_code == 401

        # 2. 管理员登录 + 设置敏感凭据脱敏验证
        assert client.post("/api/auth/login", json={"password": "wrong"}).status_code == 401
        assert client.post("/api/auth/login", json={"password": "studio-pass-2026"}).status_code == 200

        patch_resp = client.patch(
            "/api/settings",
            json={
                "compute": {"provider": "manual", "auto_start_gpu": False, "idle_timeout_minutes": 15},
                "secrets": {"s3_secret_access_key": "super-secret-s3-key-999"},
            },
        )
        assert patch_resp.status_code == 200
        settings_data = patch_resp.json()
        assert "super-secret-s3-key-999" not in str(settings_data)
        assert settings_data["secrets_status"]["has_s3_secret_key"] is True

        # 3. 上传参考音频并创建个人声音配置
        ref_wav = synthesize_sine_wav(0.6, frequency_hz=330.0)
        voice_resp = client.post(
            "/api/voices",
            data={
                "name": "播音男声",
                "prompt_text": "大家好，这是一段测试参考音频。",
                "prompt_lang": "zh",
                "tags": "旁白, 磁性",
                "default_speed": "1.05",
            },
            files={"ref_audio": ("sample.wav", ref_wav, "audio/wav")},
        )
        assert voice_resp.status_code == 200
        voice = voice_resp.json()
        assert voice["name"] == "播音男声"
        assert voice["tags"] == ["旁白", "磁性"]
        assert voice["ref_audio_duration"] > 0.4

        # 在线试听参考音频
        audio_get = client.get(f"/api/voices/{voice['id']}/ref-audio")
        assert audio_get.status_code == 200
        assert audio_get.content[:4] == b"RIFF"

        # 4. 提交语音合成任务（表单方式）
        task_resp = client.post(
            "/api/tasks",
            data={
                "voice_id": voice["id"],
                "text": "欢迎来到个人私有语音克隆工作台。",
                "text_lang": "zh",
                "speed_factor": "1.1",
            },
        )
        assert task_resp.status_code == 200
        task = task_resp.json()
        assert task["status"] == "queued"

        # 5. Worker 注册、心跳、领任务、通过一次性 Artifact Token 读写并完成回调
        w_headers = {"X-Worker-Token": "gsvw-test-token"}
        assert (
            client.post(
                "/api/worker/register",
                headers=w_headers,
                json={
                    "id": "worker-rtx3070",
                    "name": "Home-3070",
                    "gpu_name": "NVIDIA GeForce RTX 3070",
                    "vram_total_mb": 8192,
                    "vram_free_mb": 7400,
                    "fp16_enabled": True,
                    "max_concurrency": 1,
                    "tier": "low_vram_8gb",
                },
            ).status_code
            == 200
        )

        poll_resp = client.post(
            "/api/worker/poll",
            headers=w_headers,
            json={"worker_id": "worker-rtx3070"},
        )
        assert poll_resp.status_code == 200
        job = poll_resp.json()["job"]
        assert job["task_id"] == task["id"]

        # 下载参考音频（走一次性令牌）
        ref_url = job["transfers"]["ref_audio"]["url"].replace("http://testserver", "")
        dl_ref = client.get(ref_url)
        assert dl_ref.status_code == 200
        assert dl_ref.content[:4] == b"RIFF"

        # 上传合成结果 WAV 并上报完成
        out_wav = synthesize_sine_wav(1.2, frequency_hz=520.0)
        put_url = job["transfers"]["output_audio"]["url"].replace("http://testserver", "")
        ul_out = client.put(put_url, content=out_wav, headers={"Content-Type": "audio/wav"})
        assert ul_out.status_code == 200
        ul_meta = ul_out.json()
        assert ul_meta["duration"] > 1.0

        comp_resp = client.post(
            f"/api/worker/tasks/{task['id']}/complete",
            headers=w_headers,
            json={
                "worker_id": "worker-rtx3070",
                "output_audio_key": job["transfers"]["output_audio"]["key"],
                "output_duration": ul_meta["duration"],
                "output_size": ul_meta["size"],
            },
        )
        assert comp_resp.status_code == 200
        assert comp_resp.json()["task"]["status"] == "succeeded"

        # 6. 前端在线试听与 WAV 下载
        out_get = client.get(f"/api/tasks/{task['id']}/audio?download=true")
        assert out_get.status_code == 200
        assert out_get.content[:4] == b"RIFF"
        assert "attachment" in out_get.headers["content-disposition"]

        # 7. 创建外部 API Key 并调用 /api/v1/* 与 OpenAI /v1/audio/speech
        key_resp = client.post("/api/api-keys", json={"name": "Bot Integration"})
        assert key_resp.status_code == 200
        raw_api_key = key_resp.json()["key"]
        api_headers = {"Authorization": f"Bearer {raw_api_key}"}

        # 异步原生 API
        ext_resp = client.post(
            "/api/v1/tts",
            headers=api_headers,
            json={"voice_id": voice["id"], "text": "外部机器人异步调用测试", "wait": False},
        )
        assert ext_resp.status_code == 200
        ext_task_id = ext_resp.json()["task_id"]
        assert client.get(f"/api/v1/tasks/{ext_task_id}", headers=api_headers).status_code == 200

        # 清掉刚才的异步任务，准备测同步 OpenAI /v1/audio/speech
        client.post(f"/api/tasks/{ext_task_id}/cancel")

        # 启动后台线程模拟 Worker 接单完成 OpenAI 同步请求
        def background_worker_once():
            for _ in range(40):
                p = client.post("/api/worker/poll", headers=w_headers, json={"worker_id": "worker-rtx3070"})
                j = p.json().get("job")
                if j:
                    out_bytes = synthesize_sine_wav(0.8, frequency_hz=660.0)
                    u = j["transfers"]["output_audio"]["url"].replace("http://testserver", "")
                    r = client.put(u, content=out_bytes, headers={"Content-Type": "audio/wav"}).json()
                    client.post(
                        f"/api/worker/tasks/{j['task_id']}/complete",
                        headers=w_headers,
                        json={
                            "worker_id": "worker-rtx3070",
                            "output_audio_key": j["transfers"]["output_audio"]["key"],
                            "output_duration": r["duration"],
                            "output_size": r["size"],
                        },
                    )
                    return
                threading.Event().wait(0.05)

        t = threading.Thread(target=background_worker_once, daemon=True)
        t.start()

        oai_resp = client.post(
            "/v1/audio/speech",
            headers=api_headers,
            json={
                "model": "gpt-sovits",
                "input": "这是通过 OpenAI 兼容接口生成的语音。",
                "voice": "播音男声",
                "speed": 1.0,
            },
        )
        t.join(timeout=5)
        assert oai_resp.status_code == 200
        assert oai_resp.headers["content-type"].startswith("audio/wav")
        assert oai_resp.content[:4] == b"RIFF"

        # 确认审计日志记录了外部调用
        logs = client.get("/api/request-logs").json()["items"]
        assert any(item["path"] == "/v1/audio/speech" and item["status_code"] == 200 for item in logs)
