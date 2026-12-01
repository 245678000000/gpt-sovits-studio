"""在 Google Colab GPU 内核中执行的 GPT-SoVITS 一键微调训练与自动打标流水线。

支持：
1. 自动人声降噪（ffmpeg highpass + afftdn + loudnorm）与静音停顿智能切片；
2. 基于已安装 transformers 的 Whisper-small (CUDA FP16) 自动语音转文字打标（零手动听写）；
3. 官方 1a (BERT) → 1b (HuBERT + ERes2NetV2 声纹) → 1c (Semantic) 全套特征提取；
4. 官方 s2_train.py (SoVITS) 与 s1_train.py (GPT) 双阶段专属模型微调；
5. 训练产物 (.ckpt / .pth) 自动保留在 Colab 缓存，并优先直传 Google Drive 或交由控制面归档。
"""

from __future__ import annotations

import array
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

BASE_DIR = Path("/content/GPTSoVITSStudio")
REPO_DIR = BASE_DIR / "GPT-SoVITS"
VENV_DIR = BASE_DIR / ".venv"
VENV_PY = VENV_DIR / "bin" / "python"
NLTK_DIR = BASE_DIR / "nltk_data"
TRAIN_ROOT = BASE_DIR / "training"
TRAIN_WEIGHTS_CACHE = BASE_DIR / "cache" / "trained"
GOOGLE_DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"

_LANG_MAP = {
    "zh": ("ZH", "chinese"),
    "all_zh": ("ZH", "chinese"),
    "yue": ("YUE", "cantonese"),
    "all_yue": ("YUE", "cantonese"),
    "en": ("EN", "english"),
    "ja": ("JA", "japanese"),
    "all_ja": ("JA", "japanese"),
    "ko": ("KO", "korean"),
    "all_ko": ("KO", "korean"),
    "auto": ("ZH", None),
}


def _tlog(stage: str, progress: int, msg: str) -> None:
    print(f"STUDIO_TRAIN_LOG:{json.dumps({'stage': stage, 'progress': progress, 'message': msg}, ensure_ascii=False)}", flush=True)


def _child_env(extra: dict[str, str] | None = None, shim_dir: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["PYTHONUNBUFFERED"] = "1"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    py_paths = [str(REPO_DIR), str(REPO_DIR / "GPT_SoVITS")]
    if shim_dir is not None:
        py_paths.append(str(shim_dir))
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(py_paths)
    if NLTK_DIR.exists():
        env["NLTK_DATA"] = str(NLTK_DIR)
    if VENV_DIR.exists():
        env["VIRTUAL_ENV"] = str(VENV_DIR)
        env["PATH"] = f"{VENV_DIR / 'bin'}:{env.get('PATH', '')}"
    if extra:
        env.update(extra)
    return env


def _ensure_gradio_shim(work_dir: Path) -> Path:
    """为官方 tools/my_utils.py 提供极轻 gradio 占位模块，避免无谓安装 gradio 全家桶引发依赖冲突。"""
    shim_dir = work_dir / "_shims"
    shim_dir.mkdir(parents=True, exist_ok=True)
    (shim_dir / "gradio.py").write_text(
        "def Warning(msg=''): print('[WARN]', msg, flush=True)\n"
        "def Info(msg=''): print('[INFO]', msg, flush=True)\n"
        "def Error(msg=''): raise RuntimeError(str(msg))\n",
        encoding="utf-8",
    )
    return shim_dir


def _run_step(argv: list[str], *, cwd: Path, env: dict[str, str], desc: str) -> None:
    proc = subprocess.run(
        argv,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-2000:]
        print(tail, flush=True)
        raise RuntimeError(f"{desc} 失败 (exit={proc.returncode}): {tail[-500:]}")


def _gpu_vram_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip()) / 1024.0
    except Exception:
        return 16.0


def _ensure_train_deps() -> None:
    """按需补齐训练期所需的轻量依赖（tensorboard / PyYAML / pandas），锁住 numpy<2.0 不破坏推理环境。"""
    check = subprocess.run(
        [str(VENV_PY), "-c", "import tensorboard, yaml, pandas"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode == 0:
        return
    pkgs = ["tensorboard", "PyYAML", "pandas<2.3", "numpy<2.0"]
    uv = shutil.which("uv")
    if uv:
        _run_step(
            [uv, "pip", "install", "--python", str(VENV_PY), "-q", *pkgs],
            cwd=BASE_DIR,
            env=_child_env(),
            desc="安装训练依赖 tensorboard/pandas",
        )
    else:
        _run_step(
            [str(VENV_PY), "-m", "pip", "install", "-q", *pkgs],
            cwd=BASE_DIR,
            env=_child_env(),
            desc="安装训练依赖 tensorboard/pandas",
        )


def _ensure_train_weights(version: str) -> tuple[Path, Path, Path, Path]:
    """确保训练所需的底模 G / D / S1 / SV 权重齐全，缺失时秒级从 HuggingFace 补齐。"""
    pretrained = REPO_DIR / "GPT_SoVITS" / "pretrained_models"
    if version == "v2Pro":
        s2g = pretrained / "v2Pro" / "s2Gv2Pro.pth"
        s2d = pretrained / "v2Pro" / "s2Dv2Pro.pth"
        s1 = pretrained / "s1v3.ckpt"
        patterns = ["s1v3.ckpt", "v2Pro/s2Gv2Pro.pth", "v2Pro/s2Dv2Pro.pth", "sv/*"]
    elif version == "v2":
        s2g = pretrained / "gsv-v2final-pretrained" / "s2G2333k.pth"
        s2d = pretrained / "gsv-v2final-pretrained" / "s2D2333k.pth"
        s1 = pretrained / "gsv-v2final-pretrained" / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
        patterns = ["gsv-v2final-pretrained/*"]
    else:
        # 默认旗舰 v2ProPlus
        s2g = pretrained / "v2Pro" / "s2Gv2ProPlus.pth"
        s2d = pretrained / "v2Pro" / "s2Dv2ProPlus.pth"
        s1 = pretrained / "s1v3.ckpt"
        patterns = ["s1v3.ckpt", "v2Pro/s2Gv2ProPlus.pth", "v2Pro/s2Dv2ProPlus.pth", "sv/*"]
    sv = pretrained / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"

    need = not (s2g.exists() and s2d.exists() and s1.exists() and ("Pro" not in version or sv.exists()))
    if need:
        dl_code = (
            "from huggingface_hub import snapshot_download\n"
            f"snapshot_download(repo_id='lj1995/GPT-SoVITS', local_dir={str(pretrained)!r}, "
            f"allow_patterns={patterns!r})\n"
        )
        _run_step([str(VENV_PY), "-c", dl_code], cwd=REPO_DIR, env=_child_env(), desc="拉取微调预训练权重")
    return s1, s2g, s2d, sv


def _slice_wav_for_training(src_wav: Path, slices_dir: Path, *, denoise: bool = True) -> list[Path]:
    """标准化人声为 32kHz 单声道 WAV，可选降噪，并按静音停顿切分为 2.5~9.2 秒短句训练样本。"""
    slices_dir.mkdir(parents=True, exist_ok=True)
    clean_wav = slices_dir.parent / "cleaned_32k.wav"

    ff = shutil.which("ffmpeg")
    if ff:
        af = "highpass=f=80,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11" if denoise else None
        cmd = [ff, "-y", "-i", str(src_wav)]
        if af:
            cmd.extend(["-af", af])
        cmd.extend(["-ac", "1", "-ar", "32000", "-acodec", "pcm_s16le", str(clean_wav)])
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if proc.returncode != 0 or not clean_wav.exists():
            subprocess.run(
                [ff, "-y", "-i", str(src_wav), "-ac", "1", "-ar", "32000", "-acodec", "pcm_s16le", str(clean_wav)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    else:
        shutil.copy2(src_wav, clean_wav)

    with wave.open(str(clean_wav), "rb") as wf:
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    total_n = len(samples)
    total_sec = total_n / float(rate)
    if total_sec < 2.0:
        raise RuntimeError("训练音频时长不足 2 秒，请提供至少 15 秒以上的清晰人声素材")

    def _write_seg(seg: array.array, idx: int) -> Path:
        out_path = slices_dir / f"seg_{idx:04d}.wav"
        n = len(seg)
        arr = array.array("h", seg)
        fade = min(int(rate * 0.015), n // 6)
        for i in range(fade):
            g = i / float(fade)
            arr[i] = int(arr[i] * g)
            arr[n - 1 - i] = int(arr[n - 1 - i] * g)
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(arr.tobytes())
        return out_path

    if total_sec <= 9.5:
        return [_write_seg(samples, 1)]

    frame_len = max(1, int(rate * 0.05))
    rms: list[float] = []
    for p in range(0, total_n, frame_len):
        c = samples[p : p + frame_len]
        if c:
            rms.append(math.sqrt(sum(x * x for x in c) / len(c)))
    sr = sorted(rms)
    floor = sr[max(0, int(len(sr) * 0.2))]
    peak = sr[min(len(sr) - 1, int(len(sr) * 0.92))]
    thresh = max(120.0, min(peak * 0.22, floor * 2.4 + 80.0))

    splits = [0]
    in_sil = False
    sil_s = 0
    for i, v in enumerate(rms):
        if v <= thresh:
            if not in_sil:
                in_sil = True
                sil_s = i
        else:
            if in_sil:
                if i - sil_s >= 3:
                    mid = ((sil_s + i) // 2) * frame_len
                    if mid - splits[-1] >= int(rate * 1.2):
                        splits.append(mid)
                in_sil = False
    if total_n - splits[-1] >= int(rate * 1.0):
        splits.append(total_n)
    else:
        splits[-1] = total_n

    out_files: list[Path] = []
    cur = splits[0]
    for nxt in splits[1:]:
        dur = (nxt - cur) / float(rate)
        if dur < 2.2:
            continue
        if dur <= 9.2:
            out_files.append(_write_seg(samples[cur:nxt], len(out_files) + 1))
            cur = nxt
        else:
            pos = cur
            while (nxt - pos) / float(rate) > 9.2:
                wl = int((pos + rate * 4.5) // frame_len)
                wr = min(len(rms) - 1, int((pos + rate * 8.5) // frame_len))
                best = min(range(wl, wr + 1), key=lambda f: rms[f]) if wr > wl else int((pos + rate * 6.8) // frame_len)
                cut = best * frame_len
                out_files.append(_write_seg(samples[pos:cut], len(out_files) + 1))
                pos = cut
            if (nxt - pos) / float(rate) >= 2.0:
                out_files.append(_write_seg(samples[pos:nxt], len(out_files) + 1))
            cur = nxt

    if not out_files:
        step = int(rate * 7.0)
        for p in range(0, total_n, step):
            end = min(total_n, p + step)
            if (end - p) / float(rate) >= 2.0:
                out_files.append(_write_seg(samples[p:end], len(out_files) + 1))
    return out_files


def transcribe_wav_files(wav_paths: list[str], lang: str = "zh") -> dict[str, str]:
    """使用独立 Python 3.10 环境中的 Whisper-small (CUDA FP16) 批量精准转写音频文字。"""
    _, whisper_lang = _LANG_MAP.get(lang, ("ZH", "chinese"))
    script = (
        "import json, sys, torch, librosa\n"
        "from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline\n"
        "paths = json.loads(sys.argv[1])\n"
        "lang = sys.argv[2] or None\n"
        "device = 'cuda:0' if torch.cuda.is_available() else 'cpu'\n"
        "dtype = torch.float16 if torch.cuda.is_available() else torch.float32\n"
        "model_id = 'openai/whisper-small'\n"
        "model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True).to(device)\n"
        "proc = AutoProcessor.from_pretrained(model_id)\n"
        "pipe = pipeline('automatic-speech-recognition', model=model, tokenizer=proc.tokenizer, "
        "feature_extractor=proc.feature_extractor, torch_dtype=dtype, device=device)\n"
        "gen_kwargs = {'task': 'transcribe'}\n"
        "if lang:\n"
        "    gen_kwargs['language'] = lang\n"
        "cc = None\n"
        "if lang == 'chinese':\n"
        "    try:\n"
        "        import opencc\n"
        "        cc = opencc.OpenCC('t2s')\n"
        "    except Exception:\n"
        "        cc = None\n"
        "out = {}\n"
        "for p in paths:\n"
        "    wav, _ = librosa.load(p, sr=16000, mono=True)\n"
        "    res = pipe(wav, generate_kwargs=gen_kwargs)\n"
        "    txt = (res.get('text') or '').strip()\n"
        "    if cc and txt:\n"
        "        txt = cc.convert(txt)\n"
        "    out[p] = txt\n"
        "print('ASR_JSON:' + json.dumps(out, ensure_ascii=False))\n"
    )
    proc = subprocess.run(
        [str(VENV_PY), "-c", script, json.dumps(wav_paths, ensure_ascii=False), whisper_lang or ""],
        cwd=str(REPO_DIR),
        env=_child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Whisper 自动语音打标失败: {(proc.stdout or '')[-600:]}")
    for line in (proc.stdout or "").splitlines():
        if line.startswith("ASR_JSON:"):
            return json.loads(line[len("ASR_JSON:") :])
    raise RuntimeError("Whisper 未返回有效转写结果")


def _drive_upload_file(token: str, folder_id: str, file_path: Path, remote_name: str) -> dict:
    """将训练产出的专属权重文件（.ckpt / .pth）通过 Resumable Upload 存入 Google Drive。"""
    import requests

    size = file_path.stat().st_size
    init_resp = requests.post(
        f"{GOOGLE_DRIVE_UPLOAD_API}/files",
        params={"uploadType": "resumable", "fields": "id,name,size", "supportsAllDrives": "true"},
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "application/octet-stream",
            "X-Upload-Content-Length": str(size),
        },
        json={"name": remote_name, "parents": [folder_id]},
        timeout=60,
    )
    if init_resp.status_code >= 400:
        raise RuntimeError(f"Drive 上传初始化失败（HTTP {init_resp.status_code}）")
    upload_url = init_resp.headers.get("Location") or init_resp.headers.get("location")
    if not upload_url:
        raise RuntimeError("Drive 未返回上传地址")

    chunk_size = 16 * 1024 * 1024
    offset = 0
    result = None
    with file_path.open("rb") as fh:
        while offset < size:
            fh.seek(offset)
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            end_byte = offset + len(chunk) - 1
            r = requests.put(
                upload_url,
                data=chunk,
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Range": f"bytes {offset}-{end_byte}/{size}",
                },
                timeout=(30, 180),
            )
            if r.status_code in (200, 201):
                result = r.json()
                break
            if r.status_code != 308:
                raise RuntimeError(f"Drive 分片上传失败（HTTP {r.status_code}）")
            rng = r.headers.get("Range") or r.headers.get("range") or ""
            m = re.match(r"bytes=0-(\d+)", rng)
            offset = int(m.group(1)) + 1 if m else end_byte + 1
    if not result:
        raise RuntimeError("Drive 上传未确认完成")
    return result


def run_voice_training(config: dict) -> dict:
    """在 Colab GPU 上端到端执行专属声音微调训练并返回权重产物信息。"""
    exp_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(config.get("exp_name") or "voice_custom")).strip("_") or "voice_custom"
    version = str(config.get("model_version") or "v2ProPlus").strip()
    if version not in ("v2ProPlus", "v2Pro", "v2"):
        version = "v2ProPlus"
    lang = str(config.get("lang") or "zh").strip()
    lang_tag, _ = _LANG_MAP.get(lang, ("ZH", "chinese"))
    sovits_epochs = max(2, min(int(config.get("sovits_epochs") or 8), 25))
    gpt_epochs = max(3, min(int(config.get("gpt_epochs") or 15), 30))
    denoise = bool(config.get("denoise", True))
    audio_path = Path(str(config["audio_path"]))
    drive_models = config.get("drive_models") if isinstance(config.get("drive_models"), dict) else None

    work_dir = TRAIN_ROOT / exp_name
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    slices_dir = work_dir / "slices"
    opt_dir = work_dir / "exp"
    opt_dir.mkdir(parents=True, exist_ok=True)
    out_sovits_dir = work_dir / "out_sovits"
    out_gpt_dir = work_dir / "out_gpt"
    out_sovits_dir.mkdir(parents=True, exist_ok=True)
    out_gpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    shim_dir = _ensure_gradio_shim(work_dir)
    try:
        _tlog("prepare", 5, f"准备微调训练环境（底模 {version}，SoVITS {sovits_epochs} 轮 / GPT {gpt_epochs} 轮）...")
        _ensure_train_deps()
        s1_pre, s2g_pre, s2d_pre, sv_pre = _ensure_train_weights(version)

        _tlog("slice", 14, "正在对人声素材执行降噪均衡与静音停顿智能切片...")
        slice_paths = _slice_wav_for_training(audio_path, slices_dir, denoise=denoise)
        _tlog("slice", 20, f"切片完成，共切出 {len(slice_paths)} 条高质量人声训练句段")

        _tlog("asr", 24, "正在使用 GPU Whisper 自动语音识别逐句打标（零人工听写）...")
        manual_text = str(config.get("manual_prompt_text") or "").strip()
        if len(slice_paths) == 1 and manual_text:
            transcripts = {str(slice_paths[0]): manual_text}
        else:
            transcripts = transcribe_wav_files([str(p) for p in slice_paths], lang=lang)

        list_file = work_dir / "dataset.list"
        valid_rows: list[str] = []
        best_ref_text = ""
        for p in slice_paths:
            txt = (transcripts.get(str(p)) or "").replace("|", " ").replace("\n", " ").strip()
            if not txt:
                continue
            if not best_ref_text:
                best_ref_text = txt
            valid_rows.append(f"{p}|{exp_name}|{lang_tag}|{txt}")
        if not valid_rows:
            raise RuntimeError("自动语音识别未检测到清晰语音内容，请确认上传音频包含清晰人声")

        # 样本过少时轻微复制补足至少 4 条以保证 BatchNorm 与 DataLoader 稳定收敛
        if len(valid_rows) < 4:
            orig_rows = list(valid_rows)
            while len(valid_rows) < 4:
                src_p = Path(orig_rows[len(valid_rows) % len(orig_rows)].split("|")[0])
                dup_p = slices_dir / f"dup_{len(valid_rows):04d}.wav"
                shutil.copy2(src_p, dup_p)
                parts = orig_rows[len(valid_rows) % len(orig_rows)].split("|")
                valid_rows.append(f"{dup_p}|{parts[1]}|{parts[2]}|{parts[3]}")

        list_file.write_text("\n".join(valid_rows) + "\n", encoding="utf-8")
        _tlog("asr", 34, f"自动打标完成，共生成 {len(valid_rows)} 条精准对齐训练样本")

        pretrained = REPO_DIR / "GPT_SoVITS" / "pretrained_models"
        base_env = {
            "inp_text": str(list_file),
            "inp_wav_dir": str(slices_dir),
            "exp_name": exp_name,
            "opt_dir": str(opt_dir),
            "i_part": "0",
            "all_parts": "1",
            "_CUDA_VISIBLE_DEVICES": "0",
            "is_half": "True",
            "version": version,
            "bert_pretrained_dir": str(pretrained / "chinese-roberta-wwm-ext-large"),
            "cnhubert_base_dir": str(pretrained / "chinese-hubert-base"),
            "sv_path": str(sv_pre),
        }

        _tlog("feature", 40, "阶段 1/3：提取文本音素与 RoBERTa 语义特征 (1-get-text)...")
        _run_step(
            [str(VENV_PY), "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"],
            cwd=REPO_DIR,
            env=_child_env(base_env, shim_dir=shim_dir),
            desc="特征提取 1-get-text",
        )
        t0_txt = opt_dir / "2-name2text-0.txt"
        if t0_txt.exists():
            (opt_dir / "2-name2text.txt").write_text(t0_txt.read_text(encoding="utf-8"), encoding="utf-8")
            t0_txt.unlink(missing_ok=True)

        _tlog("feature", 47, "阶段 2/3：提取 32kHz 声学波形、HuBERT 与 ERes2NetV2 声纹特征...")
        _run_step(
            [str(VENV_PY), "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"],
            cwd=REPO_DIR,
            env=_child_env(base_env, shim_dir=shim_dir),
            desc="特征提取 2-get-hubert-wav32k",
        )
        if "Pro" in version:
            _run_step(
                [str(VENV_PY), "-s", "GPT_SoVITS/prepare_datasets/2-get-sv.py"],
                cwd=REPO_DIR,
                env=_child_env(base_env, shim_dir=shim_dir),
                desc="声纹特征提取 2-get-sv",
            )

        s2_cfg_file = (
            REPO_DIR / "GPT_SoVITS" / "configs" / f"s2{version}.json"
            if version in ("v2Pro", "v2ProPlus")
            else REPO_DIR / "GPT_SoVITS" / "configs" / "s2.json"
        )
        _tlog("feature", 54, "阶段 3/3：提取语义 Token 序列 (3-get-semantic)...")
        _run_step(
            [str(VENV_PY), "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"],
            cwd=REPO_DIR,
            env=_child_env({**base_env, "pretrained_s2G": str(s2g_pre), "s2config_path": str(s2_cfg_file)}, shim_dir=shim_dir),
            desc="语义提取 3-get-semantic",
        )
        s0_tsv = opt_dir / "6-name2semantic-0.tsv"
        if s0_tsv.exists():
            body = s0_tsv.read_text(encoding="utf-8").strip("\n")
            (opt_dir / "6-name2semantic.tsv").write_text("item_name\tsemantic_audio\n" + body + "\n", encoding="utf-8")
            s0_tsv.unlink(missing_ok=True)

        # 按显存与样本量自适应计算安全 batch_size
        vram = _gpu_vram_gb()
        auto_bs = 4 if vram < 20 else (8 if vram < 36 else 12)
        n_samples = len(valid_rows)
        s2_bs = max(1, min(auto_bs, n_samples // 2 if n_samples >= 4 else 1))
        s1_bs = max(1, min(auto_bs, n_samples))

        # 阶段 4：SoVITS 声学微调
        _tlog("train_sovits", 60, f"开始 SoVITS 声学模型微调（{sovits_epochs} 轮，batch={s2_bs}，GPU={vram:.0f}GB）...")
        s2_data = json.loads(s2_cfg_file.read_text(encoding="utf-8"))
        (opt_dir / f"logs_s2_{version}").mkdir(parents=True, exist_ok=True)
        s2_data["train"]["batch_size"] = s2_bs
        s2_data["train"]["epochs"] = sovits_epochs
        s2_data["train"]["text_low_lr_rate"] = 0.4
        s2_data["train"]["pretrained_s2G"] = str(s2g_pre)
        s2_data["train"]["pretrained_s2D"] = str(s2d_pre)
        s2_data["train"]["if_save_latest"] = True
        s2_data["train"]["if_save_every_weights"] = True
        s2_data["train"]["save_every_epoch"] = sovits_epochs
        s2_data["train"]["gpu_numbers"] = "0"
        s2_data["train"]["grad_ckpt"] = vram < 18
        s2_data["train"]["fp16_run"] = True
        s2_data["model"]["version"] = version
        s2_data["data"]["exp_dir"] = str(opt_dir)
        s2_data["s2_ckpt_dir"] = str(opt_dir)
        s2_data["save_weight_dir"] = str(out_sovits_dir)
        s2_data["name"] = exp_name
        s2_data["version"] = version
        tmp_s2 = work_dir / "tmp_s2.json"
        tmp_s2.write_text(json.dumps(s2_data, ensure_ascii=False, indent=2), encoding="utf-8")

        _run_step(
            [str(VENV_PY), "-s", "GPT_SoVITS/s2_train.py", "--config", str(tmp_s2)],
            cwd=REPO_DIR,
            env=_child_env({"_CUDA_VISIBLE_DEVICES": "0"}, shim_dir=shim_dir),
            desc="SoVITS 声学微调训练",
        )
        _tlog("train_sovits", 78, "SoVITS 声学微调训练完成！")

        # 阶段 5：GPT 韵律微调
        _tlog("train_gpt", 80, f"开始 GPT 韵律模型微调（{gpt_epochs} 轮，batch={s1_bs}）...")
        s1_yaml_cmd = (
            "import yaml, json, sys\n"
            "cfg = yaml.load(open(sys.argv[1], 'r', encoding='utf-8'), Loader=yaml.FullLoader)\n"
            "patch = json.loads(sys.argv[2])\n"
            "cfg['train']['batch_size'] = patch['batch_size']\n"
            "cfg['train']['epochs'] = patch['epochs']\n"
            "cfg['train']['save_every_n_epoch'] = patch['epochs']\n"
            "cfg['train']['if_save_every_weights'] = True\n"
            "cfg['train']['if_save_latest'] = True\n"
            "cfg['train']['if_dpo'] = False\n"
            "cfg['train']['half_weights_save_dir'] = patch['save_dir']\n"
            "cfg['train']['exp_name'] = patch['exp_name']\n"
            "cfg['train']['precision'] = '16-mixed'\n"
            "cfg['pretrained_s1'] = patch['pretrained_s1']\n"
            "cfg['train_semantic_path'] = patch['semantic_path']\n"
            "cfg['train_phoneme_path'] = patch['phoneme_path']\n"
            "cfg['output_dir'] = patch['output_dir']\n"
            "yaml.dump(cfg, open(sys.argv[3], 'w', encoding='utf-8'), default_flow_style=False)\n"
        )
        s1_out_dir = opt_dir / f"logs_s1_{version}"
        s1_out_dir.mkdir(parents=True, exist_ok=True)
        tmp_s1 = work_dir / "tmp_s1.yaml"
        _run_step(
            [
                str(VENV_PY),
                "-c",
                s1_yaml_cmd,
                str(REPO_DIR / "GPT_SoVITS" / "configs" / "s1longer-v2.yaml"),
                json.dumps(
                    {
                        "batch_size": s1_bs,
                        "epochs": gpt_epochs,
                        "save_dir": str(out_gpt_dir),
                        "exp_name": exp_name,
                        "pretrained_s1": str(s1_pre),
                        "semantic_path": str(opt_dir / "6-name2semantic.tsv"),
                        "phoneme_path": str(opt_dir / "2-name2text.txt"),
                        "output_dir": str(s1_out_dir),
                    }
                ),
                str(tmp_s1),
            ],
            cwd=REPO_DIR,
            env=_child_env(),
            desc="生成 GPT 微调配置",
        )
        _run_step(
            [str(VENV_PY), "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(tmp_s1)],
            cwd=REPO_DIR,
            env=_child_env({"_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"}, shim_dir=shim_dir),
            desc="GPT 韵律微调训练",
        )
        _tlog("export", 93, "GPT 韵律微调完成，正在整理专属权重产物...")

        # 查找最终导出的权重文件
        pth_files = sorted(out_sovits_dir.glob("*.pth"), key=lambda p: p.stat().st_mtime, reverse=True)
        ckpt_files = sorted(out_gpt_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not pth_files or not ckpt_files:
            raise RuntimeError(f"训练结束但未找到导出的权重文件（pth={len(pth_files)}, ckpt={len(ckpt_files)}）")

        final_pth = pth_files[0]
        final_ckpt = ckpt_files[0]
        TRAIN_WEIGHTS_CACHE.mkdir(parents=True, exist_ok=True)
        stamp = int(time.time())
        sovits_filename = f"{exp_name}_{version}_{stamp}_sovits.pth"
        gpt_filename = f"{exp_name}_{version}_{stamp}_gpt.ckpt"
        cached_pth = TRAIN_WEIGHTS_CACHE / sovits_filename
        cached_ckpt = TRAIN_WEIGHTS_CACHE / gpt_filename
        shutil.copy2(final_pth, cached_pth)
        shutil.copy2(final_ckpt, cached_ckpt)

        uploaded_drive = False
        if drive_models and drive_models.get("access_token") and drive_models.get("gpt_folder_id") and drive_models.get("sovits_folder_id"):
            _tlog("export", 96, "正在将专属微调模型权重高速归档至 Google Drive models/ 目录...")
            _drive_upload_file(drive_models["access_token"], drive_models["sovits_folder_id"], cached_pth, sovits_filename)
            _drive_upload_file(drive_models["access_token"], drive_models["gpt_folder_id"], cached_ckpt, gpt_filename)
            uploaded_drive = True

        elapsed = round(time.monotonic() - t0, 1)
        _tlog("done", 100, f"专属声音模型微调全部完成（共耗时 {elapsed} 秒，{len(valid_rows)} 条训练样本）！")
        result = {
            "ok": True,
            "model_version": version,
            "sovits_path": str(cached_pth),
            "gpt_path": str(cached_ckpt),
            "sovits_filename": sovits_filename,
            "gpt_filename": gpt_filename,
            "sovits_size": cached_pth.stat().st_size,
            "gpt_size": cached_ckpt.stat().st_size,
            "uploaded_drive": uploaded_drive,
            "slices_count": len(valid_rows),
            "best_ref_text": best_ref_text,
            "elapsed_sec": elapsed,
        }
        print("STUDIO_TRAIN_DONE:" + json.dumps(result, ensure_ascii=False), flush=True)
        return result
    finally:
        if isinstance(drive_models, dict):
            drive_models.clear()
        shutil.rmtree(work_dir, ignore_errors=True)
