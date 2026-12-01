"""测试进阶工作台能力：项目归档、收藏、批量台词、ZIP 打包、参数预设与 Drive URL 解析。"""

from __future__ import annotations

import io
import zipfile

from fastapi.testclient import TestClient

from backend.audio_utils import synthesize_sine_wav
from backend.colab_runtime import ColabRuntime
from backend.main import create_app


def test_projects_favorites_presets_batch_and_zip(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "pro-pass-2026")
    monkeypatch.setenv("WORKER_TOKEN", "gsvw-pro-tok")
    app = create_app(root_override=tmp_path)

    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"password": "pro-pass-2026"}).status_code == 200
        client.patch(
            "/api/settings",
            json={
                "compute": {"auto_start_gpu": False},
                "storage": {
                    "gdrive": {
                        "root_folder_url": "https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz",
                    }
                },
            },
        )
        # 验证自动从 Google Drive URL 提取 Folder ID
        st = client.get("/api/settings").json()
        assert st["storage"]["gdrive"]["root_folder_id"] == "1AbCdEfGhIjKlMnOpQrStUvWxYz"

        # 1. 新建项目与参数预设
        prj = client.post("/api/projects", json={"name": "有声书第1章"}).json()
        assert prj["name"] == "有声书第1章"

        pre = client.post(
            "/api/presets",
            json={"name": "沉稳旁白", "params": {"speed_factor": 0.9, "temperature": 0.85}},
        ).json()
        assert pre["name"] == "沉稳旁白"
        assert len(client.get("/api/presets").json()["items"]) == 1

        # 2. 创建声音 + 批量提交 2 条台词入队（归属到「有声书第1章」）
        voice = client.post(
            "/api/voices",
            data={"name": "旁白声", "prompt_text": "参考文本。", "prompt_lang": "zh"},
            files={"ref_audio": ("ref.wav", synthesize_sine_wav(0.5), "audio/wav")},
        ).json()
        batch = client.post(
            "/api/tasks/batch",
            json={
                "voice_id": voice["id"],
                "lines": ["第一句台词。", "第二句台词。"],
                "project_name": "有声书第1章",
                "speed_factor": 0.95,
            },
        ).json()
        assert batch["count"] == 2
        ids = [t["id"] for t in batch["items"]]

        # 3. 模拟 Worker 依次完成 2 条任务，确认输出落入 outputs/projects/有声书第1章/
        w_headers = {"X-Worker-Token": "gsvw-pro-tok"}
        client.post("/api/worker/register", headers=w_headers, json={"id": "w1", "gpu_name": "T4"})
        for _ in range(2):
            job = client.post("/api/worker/poll", headers=w_headers, json={"worker_id": "w1"}).json()["job"]
            assert "outputs/projects/有声书第1章/" in job["transfers"]["output_audio"]["key"]
            put_url = job["transfers"]["output_audio"]["url"].replace("http://testserver", "")
            meta = client.put(put_url, content=synthesize_sine_wav(0.6), headers={"Content-Type": "audio/wav"}).json()
            client.post(
                f"/api/worker/tasks/{job['task_id']}/complete",
                headers=w_headers,
                json={
                    "worker_id": "w1",
                    "output_audio_key": job["transfers"]["output_audio"]["key"],
                    "output_duration": meta["duration"],
                    "output_size": meta["size"],
                },
            )

        # 4. 收藏第 1 条任务并验证项目计数与筛选
        fav = client.patch(f"/api/tasks/{ids[0]}", json={"is_favorite": True}).json()
        assert fav["is_favorite"] is True
        proj_summary = client.get("/api/projects").json()
        assert proj_summary["favorites"] == 1
        assert proj_summary["items"][0]["count"] == 2

        fav_tasks = client.get("/api/tasks?favorite=true").json()["items"]
        assert len(fav_tasks) == 1 and fav_tasks[0]["id"] == ids[0]

        # 5. 验证历史文本接口
        hist = client.get("/api/texts/history").json()["items"]
        assert len(hist) == 2

        # 6. 验证多选批量打包下载 ZIP
        zip_resp = client.post("/api/tasks/batch-zip", json={"task_ids": ids})
        assert zip_resp.status_code == 200
        assert zip_resp.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
            names = zf.namelist()
            assert len(names) == 2
            assert all(n.startswith("有声书第1章/") and n.endswith(".wav") for n in names)


def test_colab_4_boot_steps_progression():
    steps_off = ColabRuntime._compute_boot_steps("off")
    assert [s["status"] for s in steps_off] == ["waiting", "waiting", "waiting", "waiting"]

    steps_alloc = ColabRuntime._compute_boot_steps("allocating")
    assert [s["status"] for s in steps_alloc] == ["active", "waiting", "waiting", "waiting"]

    steps_eng = ColabRuntime._compute_boot_steps("bootstrapping", "engine")
    assert [s["status"] for s in steps_eng] == ["done", "done", "active", "waiting"]

    steps_ready = ColabRuntime._compute_boot_steps("ready")
    assert [s["status"] for s in steps_ready] == ["done", "done", "done", "done"]
