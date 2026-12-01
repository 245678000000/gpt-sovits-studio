"""验证音质升级核心能力：文本清洗、超 10 秒智能静音切片多参考提取、底模切换与微调任务接口。"""

from __future__ import annotations

import array
import io
import math
import wave

from fastapi.testclient import TestClient

from backend.audio_utils import prepare_voice_reference_audio
from backend.main import create_app
from backend.text_utils import clean_prompt_text, clean_tts_text


def _build_speech_with_pauses_wav(segment_secs: list[float], pause_sec: float = 0.4, rate: int = 32000) -> bytes:
    """合成带清晰静音停顿的长测试 WAV，验证智能静音切片与多参考提取逻辑。"""
    samples = array.array("h")
    for idx, dur in enumerate(segment_secs):
        n = int(rate * dur)
        for i in range(n):
            val = int(14000 * math.sin(2.0 * math.pi * (280 + idx * 35) * i / rate))
            samples.append(val)
        samples.extend([0] * int(rate * pause_sec))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def test_text_and_prompt_cleaning():
    raw_md = "### 标题\n\n**人活着，不一定是为了完成什么。**\n\n1. **体验世界。** 看看风景\n- 第二条"
    cleaned = clean_tts_text(raw_md)
    assert "**" not in cleaned
    assert "###" not in cleaned
    assert "人活着，不一定是为了完成什么。" in cleaned
    assert "1，体验世界。 看看风景。" in cleaned

    raw_prompt = "祝大家好年吧\r\n現在找份班上又沒有年假\r\n過年還不放假"
    cleaned_prompt = clean_prompt_text(raw_prompt, "zh")
    assert "\r" not in cleaned_prompt
    assert "\n" not in cleaned_prompt
    assert "现在" in cleaned_prompt
    assert "没有" in cleaned_prompt


def test_long_audio_over_10s_auto_slices_into_primary_and_aux():
    """验证上传 24 秒长音频自动切片：主参考落在 3.5~9.5s，且提取多段辅助参考并保留原始完整音频。"""
    long_wav = _build_speech_with_pauses_wav([6.0, 5.5, 6.2, 5.8], pause_sec=0.45)
    prepared = prepare_voice_reference_audio(long_wav, "long_recording.wav", denoise=False)

    assert prepared.was_sliced is True
    assert 3.5 <= prepared.primary_duration <= 9.5
    assert len(prepared.aux_clips) >= 2
    assert prepared.source_bytes is not None
    assert prepared.source_duration >= 22.0


def test_voice_long_upload_model_version_and_training_jobs_api(tmp_path, monkeypatch):
    """端到端 HTTP 验证：上传 20 秒长音频创建多参考音色、切换底模版本与训练任务列表。"""
    monkeypatch.setenv("ADMIN_PASSWORD", "pw123")
    monkeypatch.setenv("WORKER_TOKEN", "wtok")
    app = create_app(root_override=tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"password": "pw123"}).status_code == 200

        long_wav = _build_speech_with_pauses_wav([5.8, 6.1, 5.6], pause_sec=0.4)
        resp = client.post(
            "/api/voices",
            data={"name": "长音频测试声", "prompt_text": "", "prompt_lang": "zh", "denoise": "false"},
            files={"ref_audio": ("long.wav", long_wav, "audio/wav")},
        )
        assert resp.status_code == 200, resp.text
        voice = resp.json()
        assert 3.5 <= voice["ref_audio_duration"] <= 9.5
        assert len(voice["aux_ref_audio_keys"]) >= 1
        assert voice["source_audio_key"].endswith("source.wav")
        assert voice["source_audio_duration"] >= 17.0

        # 切换底模版本（离线态保存配置）
        sw = client.post("/api/colab/model-version", json={"model_version": "v4", "reload_if_running": False})
        assert sw.status_code == 200
        assert sw.json()["model_version"] == "v4"
        assert client.get("/api/settings").json()["inference"]["model_version"] == "v4"

        # 提交含 Markdown 符号任务，校验快照已清洗且使用官方默认 top_k=15 与 repetition_penalty=1.35
        t_resp = client.post(
            "/api/tasks",
            data={"voice_id": voice["id"], "text": "**这是重点**，请你自然地读出来。"},
        )
        assert t_resp.status_code == 200
        task = t_resp.json()
        assert "**" not in task["snapshot"]["text"]
        assert task["snapshot"]["top_k"] == 15
        assert task["snapshot"]["repetition_penalty"] == 1.35
        assert len(task["snapshot"]["aux_ref_audio_keys"]) >= 1

        # 查询训练任务接口可访问
        tj = client.get("/api/training-jobs")
        assert tj.status_code == 200
        assert tj.json()["items"] == []
