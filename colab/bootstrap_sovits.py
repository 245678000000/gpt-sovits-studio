"""在 Google Colab Jupyter 内核中执行的官方 GPT-SoVITS 引导脚本（仅监听 127.0.0.1:9880）。

设计要点：
- Colab 宿主机已升级 Python 3.13，直接装 GPT-SoVITS 依赖会与 numpy<2.0 / pyopenjtalk 冲突；
- 使用 Colab 预装的 uv 在 /content/GPTSoVITSStudio/.py310 与 .venv 下创建完全自包含的 Python 3.10 虚拟环境；
- 支持 Google Drive 环境冷启动加速包（zstd 极速打包 + Resumable Upload + 流式管道边下边解压），
  首次开机自动备份环境到云盘，后续每次新开机跳过 2 分钟依赖安装，秒速还原就绪；
- 显存自适应开启 FP16（is_half: true），优先保障 T4(16G) / 8G+ GPU 稳定推理。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path("/content/GPTSoVITSStudio")
REPO_DIR = BASE_DIR / "GPT-SoVITS"
PY310_DIR = BASE_DIR / ".py310"
VENV_DIR = BASE_DIR / ".venv"
VENV_PY = VENV_DIR / "bin" / "python"
NLTK_DIR = BASE_DIR / "nltk_data"
CACHE_DIR = BASE_DIR / "cache"
STATE_FILE = BASE_DIR / "process.json"
LOG_FILE = BASE_DIR / "gpt_sovits_api.log"
DEPS_MARKER = BASE_DIR / ".deps_v5_ready"
API_PORT = 9880

GOOGLE_DRIVE_API = "https://www.googleapis.com/drive/v3"
GOOGLE_DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"
MIN_VALID_ARCHIVE_BYTES = 100 * 1024 * 1024  # 有效环境加速包至少 100MB

# 支持的官方预训练底模版本清单（默认 v2ProPlus：ERes2NetV2 声纹编码器旗舰，零样本与微调双优）
DEFAULT_MODEL_VERSION = "v2ProPlus"
MODEL_VERSION_SPECS: dict[str, dict] = {
    "v2ProPlus": {
        "version": "v2ProPlus",
        "t2s_rel": "s1v3.ckpt",
        "vits_rel": "v2Pro/s2Gv2ProPlus.pth",
        "patterns": [
            "chinese-roberta-wwm-ext-large/*",
            "chinese-hubert-base/*",
            "fast_langdetect/*",
            "s1v3.ckpt",
            "v2Pro/s2Gv2ProPlus.pth",
            "v2Pro/s2Dv2ProPlus.pth",
            "sv/*",
        ],
    },
    "v2Pro": {
        "version": "v2Pro",
        "t2s_rel": "s1v3.ckpt",
        "vits_rel": "v2Pro/s2Gv2Pro.pth",
        "patterns": [
            "chinese-roberta-wwm-ext-large/*",
            "chinese-hubert-base/*",
            "fast_langdetect/*",
            "s1v3.ckpt",
            "v2Pro/s2Gv2Pro.pth",
            "v2Pro/s2Dv2Pro.pth",
            "sv/*",
        ],
    },
    "v4": {
        "version": "v4",
        "t2s_rel": "s1v3.ckpt",
        "vits_rel": "gsv-v4-pretrained/s2Gv4.pth",
        "patterns": [
            "chinese-roberta-wwm-ext-large/*",
            "chinese-hubert-base/*",
            "fast_langdetect/*",
            "s1v3.ckpt",
            "gsv-v4-pretrained/*",
        ],
    },
    "v2": {
        "version": "v2",
        "t2s_rel": "gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt",
        "vits_rel": "gsv-v2final-pretrained/s2G2333k.pth",
        "patterns": [
            "chinese-roberta-wwm-ext-large/*",
            "chinese-hubert-base/*",
            "fast_langdetect/*",
            "gsv-v2final-pretrained/*",
        ],
    },
}


def _normalize_model_version(version: str | None) -> str:
    v = str(version or DEFAULT_MODEL_VERSION).strip()
    return v if v in MODEL_VERSION_SPECS else DEFAULT_MODEL_VERSION


def _log(msg: str) -> None:
    print(f"GPT-SoVITS Studio: {msg}", flush=True)


def _run(argv: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    _log("执行: " + " ".join(argv))
    proc = subprocess.run(
        argv,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode != 0:
        tail = (proc.stdout or "")[-3000:]
        print(tail, flush=True)
        raise RuntimeError(f"命令失败 (exit={proc.returncode}): {' '.join(argv[:4])}\n{tail[-800:]}")


def _gpu_info() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if out:
            name, used, total = [x.strip() for x in out.splitlines()[0].split(",")]
            return {
                "gpu": name,
                "memory_used": int(float(used)) * 1024 * 1024,
                "memory_total": int(float(total)) * 1024 * 1024,
                "vram_gb": round(float(total) / 1024.0, 1),
            }
    except Exception:
        pass
    return {"gpu": "CPU", "memory_used": 0, "memory_total": 0, "vram_gb": 0.0}


def _port_healthy(timeout: float = 2.0) -> bool:
    import urllib.error
    import urllib.request

    for path in ("/", "/tts"):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{API_PORT}{path}", method="GET")
            with urllib.request.urlopen(req, timeout=timeout):
                return True
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404, 405, 422):
                return True
        except Exception:
            continue
    return False


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def stop_sovits() -> None:
    if not STATE_FILE.exists():
        return
    try:
        state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return
    pid = state.get("pid")
    if isinstance(pid, int) and _alive(pid):
        try:
            os.killpg(pid, signal.SIGTERM)
            for _ in range(30):
                if not _alive(pid):
                    break
                time.sleep(0.25)
            if _alive(pid):
                os.killpg(pid, signal.SIGKILL)
        except Exception:
            pass


def _ensure_uv() -> str:
    uv_bin = shutil.which("uv")
    if uv_bin:
        return uv_bin
    _log("安装 uv 加速依赖部署...")
    _run([sys.executable, "-m", "pip", "install", "-q", "uv"])
    return shutil.which("uv") or "uv"


def _ensure_zstd() -> bool:
    """确保系统已安装 zstd 多核极速压缩工具（约 2 秒装完）。"""
    if shutil.which("zstd"):
        return True
    try:
        subprocess.run(["apt-get", "update", "-qq"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", "zstd"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except Exception:
        return False
    return bool(shutil.which("zstd"))


def _venv_has_cuda_torch() -> bool:
    if not VENV_PY.exists():
        return False
    proc = subprocess.run(
        [str(VENV_PY), "-c", "import torch, torchaudio; assert torch.__version__.startswith('2.6.0')"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def _verify_venv_healthy() -> bool:
    """校验虚拟环境全部核心推理包可正常导入，防止损坏缓存生效。"""
    if not VENV_PY.exists():
        return False
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["NLTK_DATA"] = str(NLTK_DIR)
    proc = subprocess.run(
        [
            str(VENV_PY),
            "-c",
            "import torch, torchaudio, librosa, resampy, matplotlib, transformers, torchmetrics, fast_langdetect; "
            "assert torch.__version__.startswith('2.6.0')",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def _ensure_self_contained_env() -> bool:
    """将 Python 3.10 解释器与 NLTK 数据统一收口到 BASE_DIR 下，确保跨机器解压零死链。"""
    if not VENV_PY.exists():
        return False
    PY310_DIR.mkdir(parents=True, exist_ok=True)
    real_py = Path(os.path.realpath(str(VENV_PY)))
    if not str(real_py).startswith(str(PY310_DIR)):
        src_root = real_py.parent.parent
        dst_root = PY310_DIR / src_root.name
        if not dst_root.exists():
            _log(f"收口 Python 3.10 解释器至自包含目录（{src_root.name}）...")
            shutil.copytree(src_root, dst_root, symlinks=True)
        dst_py = dst_root / "bin" / real_py.name
        # 重写 .venv/bin/python* 软链指向 BASE_DIR/.py310 下
        for name in ("python", "python3", "python3.10"):
            link_path = VENV_DIR / "bin" / name
            if link_path.is_symlink() or link_path.exists():
                link_path.unlink()
            link_path.symlink_to(dst_py)
        # 同步重写 pyvenv.cfg 中的 home 路径
        cfg_path = VENV_DIR / "pyvenv.cfg"
        if cfg_path.exists():
            lines = cfg_path.read_text(encoding="utf-8").splitlines()
            new_lines = []
            for ln in lines:
                if ln.strip().lower().startswith("home"):
                    new_lines.append(f"home = {dst_root / 'bin'}")
                else:
                    new_lines.append(ln)
            cfg_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    # 同步 NLTK 词典到 BASE_DIR/nltk_data
    sys_nltk = Path("/root/nltk_data")
    if not NLTK_DIR.exists() and sys_nltk.exists():
        shutil.copytree(sys_nltk, NLTK_DIR, dirs_exist_ok=True)
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    return _verify_venv_healthy()


# ---------------- Google Drive 环境加速包（流式还原 + 自动打包备份） ----------------


def _escape_drive_q(text: str) -> str:
    return text.replace("\\", "\\\\").replace("'", "\\'")


def _drive_find_archive(token: str, folder_id: str, archive_name: str) -> dict | None:
    import requests

    query = (
        f"'{_escape_drive_q(folder_id)}' in parents and "
        f"name = '{_escape_drive_q(archive_name)}' and trashed = false"
    )
    resp = requests.get(
        f"{GOOGLE_DRIVE_API}/files",
        params={
            "q": query,
            "fields": "files(id,name,size,modifiedTime)",
            "pageSize": 5,
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        },
        headers={"Authorization": f"Bearer {token}"},
        timeout=30,
    )
    if resp.status_code != 200:
        return None
    files = resp.json().get("files") or []
    for item in files:
        if int(item.get("size") or 0) >= MIN_VALID_ARCHIVE_BYTES:
            return item
    return None


def _restore_env_from_drive(drive_cache: dict) -> bool:
    """命中 Google Drive 环境加速包时，通过 zstd + tar 流式管道边下边解压，跳过全部 pip 安装。"""
    token = str(drive_cache.get("access_token") or "").strip()
    folder_id = str(drive_cache.get("cache_folder_id") or "").strip()
    archive_name = str(drive_cache.get("archive_name") or "").strip()
    if not (token and folder_id and archive_name):
        return False

    try:
        import requests

        meta = _drive_find_archive(token, folder_id, archive_name)
        if not meta:
            _log("Google Drive 暂未发现环境加速包，本次将正常安装并在完成后自动备份至云盘")
            return False

        if not _ensure_zstd():
            _log("未能安装 zstd 工具，回退至在线依赖安装")
            return False

        file_id = meta["id"]
        total_bytes = int(meta.get("size") or 0)
        total_gb = total_bytes / (1024**3)
        _log(f"命中 Google Drive 环境加速包（{total_gb:.2f} GB），正在内网高速流式还原...")

        # 先停止可能仍在运行的旧进程，再清理残余目录
        stop_sovits()
        for p in (PY310_DIR, VENV_DIR, NLTK_DIR):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        DEPS_MARKER.unlink(missing_ok=True)
        BASE_DIR.mkdir(parents=True, exist_ok=True)

        t0 = time.monotonic()
        tar_proc = subprocess.Popen(
            ["tar", "--use-compress-program=zstd -d -q -T0", "--overwrite", "-xf", "-", "-C", str(BASE_DIR)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert tar_proc.stdin is not None
        downloaded = 0
        next_pct = 25
        media_url = f"{GOOGLE_DRIVE_API}/files/{file_id}"
        auth_headers = {"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}
        try:
            if total_bytes >= 64 * 1024 * 1024:
                # 6 线程滑动窗口 Range 并发拉取，按分片序号实时喂给 zstd+tar 管道（最多同时缓存 8 个 32MB 分片）
                from concurrent.futures import ThreadPoolExecutor

                part_size = 32 * 1024 * 1024
                num_parts = (total_bytes + part_size - 1) // part_size
                window_size = 8

                def _fetch_part(part_idx: int) -> bytes:
                    start = part_idx * part_size
                    end = min(total_bytes - 1, start + part_size - 1)
                    expected = end - start + 1
                    for attempt in range(4):
                        try:
                            r = requests.get(
                                media_url,
                                params={"alt": "media", "supportsAllDrives": "true"},
                                headers={**auth_headers, "Range": f"bytes={start}-{end}"},
                                timeout=(20, 120),
                            )
                            if r.status_code == 206 and len(r.content) == expected:
                                return r.content
                            if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                                time.sleep(1.5 * (attempt + 1))
                                continue
                            raise RuntimeError(f"Range 分片 {part_idx} 返回 HTTP {r.status_code} (len={len(r.content)})")
                        except requests.RequestException as exc:
                            if attempt == 3:
                                raise RuntimeError(f"Range 分片 {part_idx} 网络异常: {exc}") from exc
                            time.sleep(1.5 * (attempt + 1))
                    raise RuntimeError(f"Range 分片 {part_idx} 下载失败")

                with ThreadPoolExecutor(max_workers=6) as pool:
                    futures: dict[int, object] = {}
                    next_submit = 0
                    for idx in range(num_parts):
                        while next_submit < num_parts and len(futures) < window_size:
                            futures[next_submit] = pool.submit(_fetch_part, next_submit)
                            next_submit += 1
                        fut = futures.pop(idx)
                        data = fut.result()  # type: ignore[attr-defined]
                        tar_proc.stdin.write(data)
                        downloaded += len(data)
                        del data
                        pct = int(downloaded * 100 / total_bytes)
                        if pct >= next_pct and next_pct < 100:
                            _log(
                                f"正在并发流式还原云盘环境包：{pct}% "
                                f"({downloaded / (1024**3):.2f} / {total_gb:.2f} GB)..."
                            )
                            next_pct += 25
            else:
                with requests.get(
                    media_url,
                    params={"alt": "media", "supportsAllDrives": "true"},
                    headers=auth_headers,
                    stream=True,
                    timeout=(30, 300),
                ) as resp:
                    if resp.status_code != 200:
                        raise RuntimeError(f"Drive 下载返回 HTTP {resp.status_code}")
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        tar_proc.stdin.write(chunk)
                        downloaded += len(chunk)
                        if total_bytes > 0:
                            pct = int(downloaded * 100 / total_bytes)
                            if pct >= next_pct and next_pct < 100:
                                _log(
                                    f"正在流式还原云盘环境包：{pct}% "
                                    f"({downloaded / (1024**3):.2f} / {total_gb:.2f} GB)..."
                                )
                                next_pct += 25
            tar_proc.stdin.close()
            stderr_out = (tar_proc.stderr.read() if tar_proc.stderr else b"").decode("utf-8", errors="replace")
            rc = tar_proc.wait(timeout=180)
            if rc != 0:
                err_tail = " | ".join(line.strip() for line in stderr_out.splitlines()[-4:] if line.strip())
                raise RuntimeError(f"流式解压失败 (exit={rc}): {err_tail[-300:]}")
        except Exception:
            try:
                tar_proc.kill()
            except Exception:
                pass
            raise

        if not _verify_venv_healthy():
            raise RuntimeError("解压后的虚拟环境健康校验未通过")
        DEPS_MARKER.write_text("ok", encoding="utf-8")
        elapsed = time.monotonic() - t0
        _log(f"云盘环境加速包还原完成（耗时 {elapsed:.1f} 秒，已跳过全部依赖安装）")
        return True
    except Exception as exc:
        _log(f"云盘环境加速包还原失败（将自动回退在线安装）：{exc}")
        for p in (PY310_DIR, VENV_DIR, NLTK_DIR):
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        DEPS_MARKER.unlink(missing_ok=True)
        return False


def _upload_env_to_drive(drive_cache: dict, *, force: bool = False) -> bool:
    """将已验证可用的自包含 Python 3.10 环境打包为 zstd 归档并断点上传至 Google Drive。"""
    token = str(drive_cache.get("access_token") or "").strip()
    folder_id = str(drive_cache.get("cache_folder_id") or "").strip()
    archive_name = str(drive_cache.get("archive_name") or "").strip()
    if not (token and folder_id and archive_name):
        return False

    tmp_archive = Path("/tmp") / f"{archive_name}.{os.getpid()}.part"
    try:
        import requests

        existing = _drive_find_archive(token, folder_id, archive_name)
        if existing and not force:
            size_gb = int(existing.get("size") or 0) / (1024**3)
            _log(f"Google Drive 已存在环境加速包（{size_gb:.2f} GB），下次新开机自动秒速还原")
            return True

        if not _ensure_self_contained_env():
            _log("环境自包含校验未通过，暂跳过上传云盘加速包")
            return False

        if not _ensure_zstd():
            _log("未能安装 zstd 工具，暂跳过上传云盘加速包")
            return False

        t0 = time.monotonic()
        _log("首次备份：正在多核极速打包 Python 3.10 推理环境（约 15-25 秒）...")
        entries = [name for name in (".py310", ".venv", "nltk_data", DEPS_MARKER.name) if (BASE_DIR / name).exists()]
        pack_cmd = [
            "tar",
            "--warning=no-file-changed",
            "--exclude=*/__pycache__",
            "--exclude=*.pyc",
            "--exclude=*.pyo",
            "--use-compress-program=zstd -T0 -1",
            "-cf",
            str(tmp_archive),
            "-C",
            str(BASE_DIR),
            *entries,
        ]
        proc = subprocess.run(pack_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"打包失败 (exit={proc.returncode}): {(proc.stdout or '')[-300:]}")

        file_size = tmp_archive.stat().st_size
        size_gb = file_size / (1024**3)
        pack_sec = time.monotonic() - t0
        _log(f"打包完成（{size_gb:.2f} GB，耗时 {pack_sec:.1f} 秒），正在内网高速上传至 Google Drive...")

        # 发起 Google Drive Resumable Upload（若覆盖已存在同名包则用 PATCH）
        if existing and existing.get("id"):
            init_url = f"{GOOGLE_DRIVE_UPLOAD_API}/files/{existing['id']}"
            init_method = "PATCH"
            init_meta = {"name": archive_name}
        else:
            init_url = f"{GOOGLE_DRIVE_UPLOAD_API}/files"
            init_method = "POST"
            init_meta = {"name": archive_name, "parents": [folder_id]}

        init_resp = requests.request(
            init_method,
            init_url,
            params={"uploadType": "resumable", "fields": "id,name,size", "supportsAllDrives": "true"},
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": "application/zstd",
                "X-Upload-Content-Length": str(file_size),
            },
            json=init_meta,
            timeout=60,
        )
        if init_resp.status_code >= 400:
            raise RuntimeError(f"初始化云盘上传会话失败（HTTP {init_resp.status_code}）")
        upload_url = init_resp.headers.get("Location") or init_resp.headers.get("location")
        if not upload_url:
            raise RuntimeError("Google Drive 未返回上传会话地址")

        chunk_size = 16 * 1024 * 1024  # 16MB 分片
        offset = 0
        next_pct = 25
        result_meta = None
        with tmp_archive.open("rb") as fh:
            while offset < file_size:
                fh.seek(offset)
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                end_byte = offset + len(chunk) - 1
                resp = None
                for attempt in range(4):
                    try:
                        resp = requests.put(
                            upload_url,
                            data=chunk,
                            headers={
                                "Content-Type": "application/zstd",
                                "Content-Range": f"bytes {offset}-{end_byte}/{file_size}",
                            },
                            timeout=(30, 180),
                        )
                        if resp.status_code in (200, 201, 308):
                            break
                        if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                            time.sleep(2**attempt)
                            continue
                        raise RuntimeError(f"分片上传失败（HTTP {resp.status_code}）")
                    except requests.RequestException as net_exc:
                        if attempt == 3:
                            raise RuntimeError(f"分片上传网络中断：{net_exc}") from net_exc
                        time.sleep(2**attempt)
                assert resp is not None
                if resp.status_code in (200, 201):
                    result_meta = resp.json()
                    offset = file_size
                    break
                rng = resp.headers.get("Range") or resp.headers.get("range") or ""
                m = re.match(r"bytes=0-(\d+)", rng)
                offset = int(m.group(1)) + 1 if m else end_byte + 1
                pct = int(offset * 100 / file_size)
                if pct >= next_pct and next_pct < 100:
                    _log(f"正在上传环境加速包至 Google Drive：{pct}% ({offset / (1024**3):.2f} / {size_gb:.2f} GB)...")
                    next_pct += 25

        if not result_meta or int(result_meta.get("size") or 0) != file_size:
            raise RuntimeError("云盘上传完成后文件大小校验不符")

        total_sec = time.monotonic() - t0
        _log(
            f"环境加速包已存入 Google Drive（{size_gb:.2f} GB，总耗时 {total_sec:.1f} 秒），"
            "下次新开机将自动秒速还原！"
        )
        return True
    except Exception as exc:
        _log(f"备份环境加速包至 Google Drive 时跳过（不影响正常使用）：{exc}")
        return False
    finally:
        tmp_archive.unlink(missing_ok=True)


def _ensure_venv_and_deps(drive_cache: dict | None = None) -> None:
    if DEPS_MARKER.exists() and VENV_PY.exists():
        _log("复用已安装的 Python 3.10 独立推理环境")
        if drive_cache:
            _upload_env_to_drive(drive_cache)
        return

    # 优先尝试从 Google Drive 流式秒速还原环境加速包
    if drive_cache and _restore_env_from_drive(drive_cache):
        return

    uv = _ensure_uv()
    PY310_DIR.mkdir(parents=True, exist_ok=True)
    uv_env = os.environ.copy()
    uv_env["UV_PYTHON_INSTALL_DIR"] = str(PY310_DIR)

    if not VENV_PY.exists():
        _log("使用 uv 创建独立 Python 3.10 虚拟环境（兼容全部预编译音视频轮子）...")
        _run([uv, "venv", "--python", "3.10", str(VENV_DIR)], env=uv_env)

    # 先装兼容 T4/L4/A100/G4 且满足 transformers>=4.51 要求的 PyTorch 2.6.0 CUDA 12.4
    if _venv_has_cuda_torch():
        _log("复用已安装的 PyTorch 2.6.0 (CUDA 12.4)")
    else:
        _log("安装 PyTorch 2.6.0 (CUDA 12.4) 与 torchaudio...")
        _run(
            [
                uv,
                "pip",
                "install",
                "--python",
                str(VENV_PY),
                "torch==2.6.0",
                "torchaudio==2.6.0",
                "--index-url",
                "https://download.pytorch.org/whl/cu124",
            ],
            env=uv_env,
        )

    # 精确按包名过滤官方 requirements.txt：保留 torchmetrics，去掉纯训练/ASR/界面依赖
    req_src = REPO_DIR / "requirements.txt"
    clean_req = BASE_DIR / "requirements_studio.txt"
    skip_pkgs = {
        "gradio",
        "tensorboard",
        "funasr",
        "modelscope",
        "ctranslate2",
        "python_mecab_ko",
        "torch",
        "torchaudio",
    }
    lines: list[str] = []
    present_pkgs: set[str] = set()
    if req_src.exists():
        for raw in req_src.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("#") or s.startswith("--"):
                continue
            pkg_name = re.split(r"[<>=!~;\s\[]", s.lower())[0].replace("-", "_")
            if pkg_name in skip_pkgs:
                continue
            lines.append(s)
            present_pkgs.add(pkg_name)
    # 补充推理与 HuggingFace 权重拉取所需的核心依赖（补齐跳过 gradio 缺失的 matplotlib/resampy 等）
    extra = [
        "matplotlib",
        "pillow",
        "resampy",
        "soxr",
        "torchmetrics<=1.5",
        "huggingface_hub>=0.24",
        "soundfile",
        "nltk",
        "requests",
        "uvicorn",
        "fastapi>=0.115.2",
        "langsegment",
    ]
    for pkg in extra:
        pkg_name = re.split(r"[<>=!~;\s\[]", pkg.lower())[0].replace("-", "_")
        if pkg_name not in present_pkgs:
            lines.append(pkg)
            present_pkgs.add(pkg_name)
    clean_req.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 锁定 torch/torchaudio 版本防止被二级依赖覆盖为 CPU 或不兼容版本
    constraints_file = BASE_DIR / "constraints_studio.txt"
    constraints_file.write_text("torch==2.6.0\ntorchaudio==2.6.0\n", encoding="utf-8")

    # 确保系统有 cmake 以防个别包需轻量编译
    if not shutil.which("cmake"):
        subprocess.run(["apt-get", "update", "-qq"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            ["apt-get", "install", "-y", "-qq", "cmake", "ffmpeg"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    _log("正在高速安装/补齐官方 GPT-SoVITS 推理依赖...")
    _run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(VENV_PY),
            "--extra-index-url",
            "https://download.pytorch.org/whl/cu124",
            "-c",
            str(constraints_file),
            "-r",
            str(clean_req),
        ],
        env=uv_env,
    )

    # 预下载英文分词所需 nltk 词库至自包含目录（避免首次中英混合推理卡住）
    _log("准备 NLTK 语音词典数据...")
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(VENV_PY),
            "-c",
            f"import nltk; [nltk.download(p, download_dir={str(NLTK_DIR)!r}, quiet=True) "
            "for p in ('averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'cmudict')]",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    DEPS_MARKER.write_text("ok", encoding="utf-8")
    _log("Python 3.10 推理依赖安装完成")

    if drive_cache:
        _upload_env_to_drive(drive_cache)


def _ensure_pretrained_models(model_version: str = DEFAULT_MODEL_VERSION) -> None:
    ver = _normalize_model_version(model_version)
    spec = MODEL_VERSION_SPECS[ver]
    pretrained_dir = REPO_DIR / "GPT_SoVITS" / "pretrained_models"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    # fast_langdetect 强制要求缓存目录预先存在
    (pretrained_dir / "fast_langdetect").mkdir(parents=True, exist_ok=True)
    marker = pretrained_dir / f".studio_{ver}_ready"
    t2s_ok = (pretrained_dir / spec["t2s_rel"]).exists()
    vits_ok = (pretrained_dir / spec["vits_rel"]).exists()
    sv_ok = (ver not in ("v2Pro", "v2ProPlus")) or (
        pretrained_dir / "sv" / "pretrained_eres2netv2w24s4ep4.ckpt"
    ).exists()
    if marker.exists() and t2s_ok and vits_ok and sv_ok:
        _log(f"复用已下载的官方 GPT-SoVITS {ver} 预训练权重")
        return

    _log(f"正在从 HuggingFace 拉取官方 GPT-SoVITS {ver} 预训练模型与声纹权重（约 10-25 秒）...")
    dl_code = (
        "from huggingface_hub import snapshot_download\n"
        f"snapshot_download(repo_id='lj1995/GPT-SoVITS', local_dir={str(pretrained_dir)!r}, "
        f"allow_patterns={spec['patterns']!r})\n"
    )
    _run([str(VENV_PY), "-c", dl_code])
    marker.write_text("ok", encoding="utf-8")
    _log(f"官方 {ver} 预训练权重下载完成")


def _write_infer_config(cpu: bool = False, model_version: str = DEFAULT_MODEL_VERSION) -> Path:
    ver = _normalize_model_version(model_version)
    spec = MODEL_VERSION_SPECS[ver]
    info = _gpu_info()
    use_cpu = cpu or info["vram_gb"] <= 0
    is_half = "false" if use_cpu else "true"
    device = "cpu" if use_cpu else "cuda"
    pretrained = REPO_DIR / "GPT_SoVITS" / "pretrained_models"

    t2s_path = pretrained / spec["t2s_rel"]
    vits_path = pretrained / spec["vits_rel"]

    cfg_path = REPO_DIR / "GPT_SoVITS" / "configs" / "tts_infer_studio.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        f"""custom:
  bert_base_path: {pretrained / 'chinese-roberta-wwm-ext-large'}
  cnhuhbert_base_path: {pretrained / 'chinese-hubert-base'}
  device: {device}
  is_half: {is_half}
  t2s_weights_path: {t2s_path}
  version: {spec['version']}
  vits_weights_path: {vits_path}
""",
        encoding="utf-8",
    )
    _log(f"推理配置已写入 (version={ver}, device={device}, is_half={is_half}, gpu={info['gpu']})")
    return cfg_path


def start_sovits(cpu: bool = False, model_version: str = DEFAULT_MODEL_VERSION) -> dict:
    ver = _normalize_model_version(model_version)
    stop_sovits()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (REPO_DIR / "GPT_SoVITS" / "pretrained_models" / "fast_langdetect").mkdir(parents=True, exist_ok=True)
    cfg_path = _write_infer_config(cpu=cpu, model_version=ver)

    py_exe = str(VENV_PY) if VENV_PY.exists() else sys.executable
    log_fh = open(LOG_FILE, "wb")
    argv = [
        py_exe,
        str(REPO_DIR / "api_v2.py"),
        "-a",
        "127.0.0.1",
        "-p",
        str(API_PORT),
        "-c",
        str(cfg_path),
    ]
    child_env = os.environ.copy()
    # 屏蔽 Colab Jupyter 注入的 matplotlib_inline 后端，防止独立虚拟环境导入 matplotlib 报错
    child_env["MPLBACKEND"] = "Agg"
    child_env["PYTHONUNBUFFERED"] = "1"
    # 兼容 PyTorch 2.6 默认 weights_only=True 与 GPT-SoVITS 官方 .pth/.ckpt 权重
    child_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    if NLTK_DIR.exists():
        child_env["NLTK_DATA"] = str(NLTK_DIR)
    if VENV_DIR.exists():
        child_env["VIRTUAL_ENV"] = str(VENV_DIR)
        child_env["PATH"] = f"{VENV_DIR / 'bin'}:{child_env.get('PATH', '')}"

    _log(f"正在拉起官方 GPT-SoVITS {ver} 引擎 api_v2.py (127.0.0.1:{API_PORT})...")
    proc = subprocess.Popen(
        argv,
        cwd=str(REPO_DIR),
        env=child_env,
        stdout=log_fh,
        stderr=log_fh,
        start_new_session=True,
    )
    log_fh.close()

    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = LOG_FILE.read_text(errors="replace")[-3000:] if LOG_FILE.exists() else ""
            print(tail, flush=True)
            raise RuntimeError(f"GPT-SoVITS api_v2.py 启动退出:\n{tail[-600:]}")
        if _port_healthy():
            info = _gpu_info()
            STATE_FILE.write_text(
                json.dumps({"pid": proc.pid, "cpu": cpu, "port": API_PORT, "model_version": ver}),
                encoding="utf-8",
            )
            print(
                "STUDIO_SOVITS_READY:"
                + json.dumps({"ok": True, "port": API_PORT, "model_version": ver, **info}),
                flush=True,
            )
            return info
        time.sleep(1.5)
    tail = LOG_FILE.read_text(errors="replace")[-1500:] if LOG_FILE.exists() else ""
    raise RuntimeError(f"GPT-SoVITS api_v2.py 健康检查超时:\n{tail[-500:]}")


def bootstrap(config: dict | None = None) -> dict:
    config = dict(config or {})
    drive_cache = config.get("drive_cache") if isinstance(config.get("drive_cache"), dict) else None
    model_version = _normalize_model_version(config.get("model_version"))
    try:
        BASE_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if not (REPO_DIR / ".git").exists():
            _log("正在克隆官方 bilibili/GPT-SoVITS 仓库...")
            _run(["git", "clone", "--depth", "1", "https://github.com/bilibili/GPT-SoVITS.git", str(REPO_DIR)])
        _ensure_venv_and_deps(drive_cache=drive_cache)
        _ensure_pretrained_models(model_version=model_version)
        return start_sovits(cpu=bool(config.get("cpu", False)), model_version=model_version)
    finally:
        # 立即擦除内存中的短期 Google Drive 令牌
        if isinstance(drive_cache, dict):
            drive_cache.clear()


def restart_sovits(config: dict | None = None) -> dict:
    """幂等补齐环境与权重（并自动触发云盘加速包同步），在当前 GPU 上重新拉起服务。"""
    merged = dict(config or {})
    state = json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.exists() else {}
    merged.setdefault("cpu", bool(state.get("cpu", False)))
    if not merged.get("model_version"):
        merged["model_version"] = state.get("model_version") or DEFAULT_MODEL_VERSION
    return bootstrap(merged)
