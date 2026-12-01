"""底层语音合成引擎封装：支持官方 GPT-SoVITS api_v2.py 与无卡联调用 Mock 引擎。"""

from __future__ import annotations

import io
import math
import struct
import wave
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx

from worker.gpu_profile import GpuProfile


def _wav_duration(data: bytes) -> float:
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            rate = wf.getframerate()
            return round(wf.getnframes() / float(rate), 2) if rate > 0 else 0.0
    except Exception:
        return 0.0


class BaseTtsEngine(ABC):
    """Worker 侧 TTS 推理引擎统一抽象。"""

    def __init__(self) -> None:
        self.loaded_gpt: str = ""
        self.loaded_sovits: str = ""

    @abstractmethod
    def synthesize(
        self,
        *,
        ref_audio_path: Path,
        snapshot: dict[str, Any],
        profile: GpuProfile,
        gpt_weights_path: Path | None = None,
        sovits_weights_path: Path | None = None,
    ) -> tuple[bytes, float]:
        """执行语音合成，返回 (wav_bytes, duration_seconds)。"""


class GptSoVitsApiV2Engine(BaseTtsEngine):
    """对接官方 bilibili/GPT-SoVITS api_v2.py 的本地推理客户端。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:9880",
        http_client: httpx.Client | None = None,
    ) -> None:
        super().__init__()
        self._base_url = base_url.rstrip("/")
        self._http = http_client

    def _client(self) -> httpx.Client:
        return self._http or httpx.Client(timeout=300.0)

    def _close_if_owned(self, client: httpx.Client) -> None:
        if self._http is None:
            client.close()

    def _ensure_weights(
        self,
        client: httpx.Client,
        gpt_path: Path | None,
        sovits_path: Path | None,
    ) -> None:
        """按需调用 /set_gpt_weights 与 /set_sovits_weights，相同路径去重避免显存反复重载。"""
        if gpt_path is not None:
            gpt_str = str(gpt_path.resolve())
            if gpt_str != self.loaded_gpt:
                resp = client.get(
                    f"{self._base_url}/set_gpt_weights",
                    params={"weights_path": gpt_str},
                )
                if resp.status_code >= 400:
                    raise RuntimeError(f"切换 GPT 模型权重失败 ({resp.status_code}): {resp.text[:300]}")
                self.loaded_gpt = gpt_str

        if sovits_path is not None:
            sovits_str = str(sovits_path.resolve())
            if sovits_str != self.loaded_sovits:
                resp = client.get(
                    f"{self._base_url}/set_sovits_weights",
                    params={"weights_path": sovits_str},
                )
                if resp.status_code >= 400:
                    raise RuntimeError(f"切换 SoVITS 模型权重失败 ({resp.status_code}): {resp.text[:300]}")
                self.loaded_sovits = sovits_str

    def synthesize(
        self,
        *,
        ref_audio_path: Path,
        snapshot: dict[str, Any],
        profile: GpuProfile,
        gpt_weights_path: Path | None = None,
        sovits_weights_path: Path | None = None,
    ) -> tuple[bytes, float]:
        client = self._client()
        try:
            self._ensure_weights(client, gpt_weights_path, sovits_weights_path)

            # 按 8GB 显存保护档位自动收敛 batch_size，防止外部参数过大引发 OOM
            req_batch = int(snapshot.get("batch_size", 1))
            safe_batch = min(max(1, req_batch), profile.recommended_batch_size)

            payload: dict[str, Any] = {
                "text": snapshot["text"],
                "text_lang": snapshot.get("text_lang", "zh"),
                "ref_audio_path": str(ref_audio_path.resolve()),
                "prompt_text": snapshot.get("prompt_text", ""),
                "prompt_lang": snapshot.get("prompt_lang", "zh"),
                "top_k": int(snapshot.get("top_k", 5)),
                "top_p": float(snapshot.get("top_p", 1.0)),
                "temperature": float(snapshot.get("temperature", 1.0)),
                "text_split_method": snapshot.get("text_split_method", "cut5"),
                "batch_size": safe_batch,
                "batch_threshold": 0.75,
                "split_bucket": profile.split_bucket,
                "speed_factor": float(snapshot.get("speed_factor", 1.0)),
                "fragment_interval": 0.3,
                "seed": int(snapshot.get("seed", -1)),
                "media_type": "wav",
                "streaming_mode": False,
                "parallel_infer": profile.tier == "standard",
            }

            resp = client.post(f"{self._base_url}/tts", json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"GPT-SoVITS 推理接口错误 ({resp.status_code}): {resp.text[:400]}")

            wav_bytes = resp.content
            if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF":
                raise RuntimeError("GPT-SoVITS 未返回有效的 WAV 音频数据")
            return wav_bytes, _wav_duration(wav_bytes)
        finally:
            self._close_if_owned(client)


class MockTtsEngine(BaseTtsEngine):
    """无 GPU 本地开发与 CI 全链路联调用的模拟合成器，输出与文本长度成比例的合法 WAV。"""

    def synthesize(
        self,
        *,
        ref_audio_path: Path,
        snapshot: dict[str, Any],
        profile: GpuProfile,
        gpt_weights_path: Path | None = None,
        sovits_weights_path: Path | None = None,
    ) -> tuple[bytes, float]:
        if gpt_weights_path:
            self.loaded_gpt = str(gpt_weights_path.name)
        if sovits_weights_path:
            self.loaded_sovits = str(sovits_weights_path.name)

        text = str(snapshot.get("text") or "test")
        speed = max(0.5, min(float(snapshot.get("speed_factor", 1.0)), 2.0))
        # 按文本字数与语速估算时长（限制在 0.8s ~ 6.0s 便于快速联调）
        duration = round(max(0.8, min(6.0, len(text) * 0.14 / speed)), 2)
        sample_rate = 32000
        num_samples = int(duration * sample_rate)
        # 根据参考音频大小微调基频，体现不同音色听感差异
        ref_size = ref_audio_path.stat().st_size if ref_audio_path.exists() else 1000
        base_freq = 280.0 + (ref_size % 180)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            frames = bytearray()
            for i in range(num_samples):
                t = i / sample_rate
                env = min(1.0, i / 500.0, (num_samples - 1 - i) / 500.0)
                # 轻柔双音和弦包络模拟语音节奏起伏
                mod = 0.65 + 0.35 * math.sin(2.0 * math.pi * 3.5 * speed * t)
                val = 11000 * env * mod * (
                    0.7 * math.sin(2.0 * math.pi * base_freq * t)
                    + 0.3 * math.sin(2.0 * math.pi * base_freq * 1.5 * t)
                )
                frames.extend(struct.pack("<h", int(val)))
            wf.writeframes(bytes(frames))
        data = buf.getvalue()
        return data, _wav_duration(data)
