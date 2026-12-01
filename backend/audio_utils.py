"""音频校验、WAV 元数据解析、人声降噪标准化、长音频静音智能切片与多参考提取。"""

from __future__ import annotations

import array
import io
import math
import shutil
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path

MAX_REF_AUDIO_BYTES = 120 * 1024 * 1024  # 放宽至 120MB，支持上传最长 ~15 分钟人声素材用于多参考融合与微调
ALLOWED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm", ".aac"}
TARGET_SAMPLE_RATE = 32000


@dataclass
class PreparedVoiceAudio:
    """长短音频预处理后的标准化产物：主参考(3-9.5s) + 多段辅助参考 + 完整原始长音频。"""

    primary_bytes: bytes
    primary_ext: str
    primary_content_type: str
    primary_duration: float
    aux_clips: list[bytes] = field(default_factory=list)
    source_bytes: bytes | None = None
    source_duration: float = 0.0
    was_sliced: bool = False
    denoise_applied: bool = False


def parse_wav_duration(data: bytes) -> float:
    """从标准 WAV 字节流读取时长（秒），解析失败返回 0.0。"""
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            return round(frames / float(rate), 2) if rate > 0 else 0.0
    except Exception:
        return 0.0


def _encode_pcm16_wav(samples: array.array, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """将单声道 16-bit PCM 数组编码为标准 WAV 字节流，并在首尾施加极短淡入淡出防爆音。"""
    n = len(samples)
    out = array.array("h", samples)
    fade = min(int(sample_rate * 0.02), n // 6)
    if fade > 1:
        for i in range(fade):
            gain = i / float(fade)
            out[i] = int(out[i] * gain)
            out[n - 1 - i] = int(out[n - 1 - i] * gain)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(out.tobytes())
    return buf.getvalue()


def _decode_mono_pcm16_wav(wav_bytes: bytes) -> tuple[array.array, int] | None:
    """读取单声道 16-bit PCM WAV 样本数组与采样率；若不匹配返回 None。"""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                return None
            rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            samples = array.array("h")
            samples.frombytes(raw)
            return samples, rate
    except Exception:
        return None


def _transcode_with_ffmpeg(
    data: bytes,
    ext: str,
    *,
    denoise: bool = False,
) -> tuple[bytes | None, bool]:
    """调用 ffmpeg 将任意音频转为 32kHz 单声道 16-bit WAV，可选人声高通/降噪/响度均衡。"""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None, False

    with tempfile.TemporaryDirectory(prefix="gsv-audio-") as tmpdir:
        src = Path(tmpdir) / f"input{ext or '.wav'}"
        dst = Path(tmpdir) / "output.wav"
        src.write_bytes(data)

        def _run_ff(af_filter: str | None) -> bool:
            cmd = [ffmpeg_bin, "-y", "-i", str(src)]
            if af_filter:
                cmd.extend(["-af", af_filter])
            cmd.extend(["-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "-acodec", "pcm_s16le", str(dst)])
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=90, check=False)
            return proc.returncode == 0 and dst.exists() and dst.stat().st_size > 44

        if denoise:
            # 高通去低频嗡嗡声 + FFT 自适应祛底噪 + 广播级人声响度均衡
            if _run_ff("highpass=f=80,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11"):
                return dst.read_bytes(), True
            # 若个别 ffmpeg 构建不含 afftdn，降级为高通 + 响度均衡
            if _run_ff("highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"):
                return dst.read_bytes(), True

        if _run_ff(None):
            return dst.read_bytes(), False
    return None, False


def _pad_short_wav(samples: array.array, rate: int, min_sec: float = 3.2) -> tuple[bytes, float]:
    """当参考音频略短于 3 秒时，首尾补极轻静音至 3.2 秒以通过官方内核 3 秒下限检查。"""
    target_n = int(rate * min_sec)
    if len(samples) >= target_n:
        return _encode_pcm16_wav(samples, rate), round(len(samples) / float(rate), 2)
    pad = target_n - len(samples)
    left = pad // 2
    right = pad - left
    padded = array.array("h", [0] * left) + samples + array.array("h", [0] * right)
    return _encode_pcm16_wav(padded, rate), round(len(padded) / float(rate), 2)


def slice_long_audio_for_reference(
    wav_bytes: bytes,
    *,
    max_clip_sec: float = 9.0,
    min_clip_sec: float = 3.5,
    max_aux_clips: int = 4,
) -> tuple[bytes, float, list[bytes], bool]:
    """对超过 9.5 秒的长 WAV 按静音停顿智能切分，选出最优主参考 + 多段辅助参考音频。

    返回：(primary_wav_bytes, primary_duration_sec, aux_wav_clips, was_sliced)
    """
    decoded = _decode_mono_pcm16_wav(wav_bytes)
    if decoded is None:
        return wav_bytes, parse_wav_duration(wav_bytes), [], False

    samples, rate = decoded
    total_n = len(samples)
    total_sec = total_n / float(rate) if rate > 0 else 0.0
    if total_sec <= 9.5:
        if 0.4 < total_sec < 3.05:
            padded_bytes, padded_dur = _pad_short_wav(samples, rate, min_sec=3.2)
            return padded_bytes, padded_dur, [], False
        return wav_bytes, round(total_sec, 2), [], False

    # 按 50ms 帧计算 RMS 能量，定位自然说话停顿点
    frame_len = max(1, int(rate * 0.05))
    frame_rms: list[float] = []
    for pos in range(0, total_n, frame_len):
        chunk = samples[pos : pos + frame_len]
        if not chunk:
            break
        sq = sum(s * s for s in chunk)
        frame_rms.append(math.sqrt(sq / len(chunk)))

    if not frame_rms:
        return wav_bytes, round(total_sec, 2), [], False

    sorted_rms = sorted(frame_rms)
    noise_floor = sorted_rms[max(0, int(len(sorted_rms) * 0.2))]
    peak_rms = sorted_rms[min(len(sorted_rms) - 1, int(len(sorted_rms) * 0.92))]
    silence_thresh = max(120.0, min(peak_rms * 0.22, noise_floor * 2.4 + 80.0))

    # 识别所有连续静音停顿中点（持续 >= 150ms 即 3 帧）
    split_points: list[int] = [0]
    in_sil = False
    sil_start = 0
    for idx, val in enumerate(frame_rms):
        if val <= silence_thresh:
            if not in_sil:
                in_sil = True
                sil_start = idx
        else:
            if in_sil:
                if idx - sil_start >= 3:
                    mid = ((sil_start + idx) // 2) * frame_len
                    if mid - split_points[-1] >= int(rate * 1.2):
                        split_points.append(mid)
                in_sil = False
    if total_n - split_points[-1] >= int(rate * 1.0):
        split_points.append(total_n)
    else:
        split_points[-1] = total_n

    # 合并过短碎句、细分过长连续句，生成落在 [min_clip_sec, max_clip_sec] 的候选句段
    candidates: list[tuple[int, int]] = []
    cur_start = split_points[0]
    for nxt in split_points[1:]:
        dur = (nxt - cur_start) / float(rate)
        if dur < min_clip_sec:
            continue
        if dur <= max_clip_sec:
            candidates.append((cur_start, nxt))
            cur_start = nxt
        else:
            # 超过 9 秒无停顿：在 [5.5s, 8.5s] 窗口内找能量最低的波谷点平滑切分
            pos = cur_start
            while (nxt - pos) / float(rate) > max_clip_sec:
                win_l = int((pos + rate * 5.2) // frame_len)
                win_r = min(len(frame_rms) - 1, int((pos + rate * 8.4) // frame_len))
                if win_r > win_l:
                    best_f = min(range(win_l, win_r + 1), key=lambda f: frame_rms[f])
                    cut = best_f * frame_len
                else:
                    cut = pos + int(rate * 7.2)
                candidates.append((pos, cut))
                pos = cut
            if (nxt - pos) / float(rate) >= min_clip_sec:
                candidates.append((pos, nxt))
            cur_start = nxt

    if not candidates:
        # 极端兜底：直接从开头按 7.5 秒切出若干段
        step = int(rate * 7.5)
        for pos in range(0, total_n, step):
            end = min(total_n, pos + step)
            if (end - pos) / float(rate) >= min_clip_sec:
                candidates.append((pos, end))

    # 对每个候选片段按「清晰人声饱满度 + 时长接近 6.8 秒黄金区间」打分
    scored: list[tuple[float, int, int]] = []
    for s, e in candidates:
        f_s = s // frame_len
        f_e = max(f_s + 1, e // frame_len)
        seg_rms = frame_rms[f_s:f_e]
        if not seg_rms:
            continue
        active_ratio = sum(1 for v in seg_rms if v > silence_thresh) / float(len(seg_rms))
        avg_rms = sum(seg_rms) / float(len(seg_rms))
        dur = (e - s) / float(rate)
        # 黄金时长 6.8s，人声活跃度高、能量适中不削波得分最高
        dur_score = max(0.0, 1.0 - abs(dur - 6.8) / 4.5)
        clip_penalty = 0.7 if max(seg_rms) > 29000 else 1.0
        score = (active_ratio * 0.55 + dur_score * 0.35 + min(1.0, avg_rms / max(1.0, peak_rms)) * 0.10) * clip_penalty
        scored.append((score, s, e))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_s, best_e = scored[0][1], scored[0][2]
    primary_bytes = _encode_pcm16_wav(samples[best_s:best_e], rate)
    primary_dur = round((best_e - best_s) / float(rate), 2)

    # 额外挑选最多 max_aux_clips 段不同位置的优质片段用于多参考声纹融合
    aux_clips: list[bytes] = []
    for _, s, e in scored[1 : 1 + max_aux_clips]:
        aux_clips.append(_encode_pcm16_wav(samples[s:e], rate))

    return primary_bytes, primary_dur, aux_clips, True


def prepare_voice_reference_audio(
    data: bytes,
    filename: str,
    *,
    denoise: bool = False,
) -> PreparedVoiceAudio:
    """校验、转码、可选降噪并智能切片：彻底解除 10 秒上传限制并提取多参考融合音频。"""
    if not data:
        raise ValueError("参考音频文件不能为空")
    if len(data) > MAX_REF_AUDIO_BYTES:
        raise ValueError("参考音频体积超过 120MB 上限")

    ext = Path(filename or "ref.wav").suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        raise ValueError(f"不支持的音频格式 '{ext or '未知'}'，支持 wav/mp3/flac/ogg/m4a/webm")

    # 统一转为 32kHz 单声道 16-bit WAV（当非 WAV、需要降噪、或者原 WAV 非 32kHz 单声道时都用 ffmpeg 标准化）
    need_transcode = denoise or ext != ".wav" or data[:4] != b"RIFF"
    if not need_transcode:
        decoded = _decode_mono_pcm16_wav(data)
        if decoded is None or decoded[1] != TARGET_SAMPLE_RATE:
            need_transcode = True

    wav_bytes: bytes | None = None
    denoise_ok = False
    if need_transcode:
        wav_bytes, denoise_ok = _transcode_with_ffmpeg(data, ext, denoise=denoise)

    if wav_bytes is None:
        if ext == ".wav" and data[:4] == b"RIFF":
            wav_bytes = data
        else:
            content_types = {
                ".wav": "audio/wav",
                ".mp3": "audio/mpeg",
                ".flac": "audio/flac",
                ".ogg": "audio/ogg",
                ".m4a": "audio/mp4",
                ".webm": "audio/webm",
                ".aac": "audio/aac",
            }
            return PreparedVoiceAudio(
                primary_bytes=data,
                primary_ext=ext,
                primary_content_type=content_types.get(ext, "application/octet-stream"),
                primary_duration=0.0,
            )

    source_dur = parse_wav_duration(wav_bytes)
    primary_bytes, primary_dur, aux_clips, was_sliced = slice_long_audio_for_reference(wav_bytes)
    return PreparedVoiceAudio(
        primary_bytes=primary_bytes,
        primary_ext=".wav",
        primary_content_type="audio/wav",
        primary_duration=primary_dur,
        aux_clips=aux_clips,
        source_bytes=wav_bytes if was_sliced else None,
        source_duration=source_dur,
        was_sliced=was_sliced,
        denoise_applied=denoise_ok,
    )


def normalize_reference_audio(data: bytes, filename: str) -> tuple[bytes, str, str, float]:
    """向后兼容的单音频标准化入口，返回 (audio_bytes, extension, content_type, duration_seconds)。"""
    prepared = prepare_voice_reference_audio(data, filename, denoise=False)
    return (
        prepared.primary_bytes,
        prepared.primary_ext,
        prepared.primary_content_type,
        prepared.primary_duration,
    )


def synthesize_sine_wav(
    duration_seconds: float = 1.0,
    sample_rate: int = 32000,
    frequency_hz: float = 440.0,
) -> bytes:
    """生成合法 PCM16 WAV 音频，用于自动化测试与 --mock-engine 联调模式。"""
    num_samples = max(1, int(duration_seconds * sample_rate))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(num_samples):
            env = min(1.0, i / 400.0, (num_samples - 1 - i) / 400.0)
            sample = int(12000 * env * math.sin(2.0 * math.pi * frequency_hz * i / sample_rate))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return buf.getvalue()
