"""GPU Worker Pull Agent 主循环：注册、心跳续租、拉取任务、缓存同步与推理上报。"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import signal
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from worker.cache import LocalArtifactCache
from worker.engine import BaseTtsEngine, GptSoVitsApiV2Engine, MockTtsEngine
from worker.gpu_profile import GpuProfile, detect_gpu_profile

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("gsv-worker")


class StudioWorkerAgent:
    """主动连接 VPS 控制面的算力代理，无需公网入站端口。"""

    def __init__(
        self,
        *,
        control_plane_url: str,
        worker_token: str,
        worker_id: str | None = None,
        worker_name: str | None = None,
        provider: str = "manual",
        instance_id: str = "",
        cache_dir: Path | None = None,
        cache_max_bytes: int = 8 * 1024 * 1024 * 1024,
        poll_interval_seconds: float = 2.0,
        heartbeat_interval_seconds: float = 15.0,
        mock_engine: bool = False,
        gpt_sovits_url: str = "http://127.0.0.1:9880",
        engine: BaseTtsEngine | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._base_url = control_plane_url.rstrip("/")
        self._token = worker_token.strip()
        self.worker_id = worker_id or f"w_{socket.gethostname()[:16]}_{uuid.uuid4().hex[:6]}"
        self.worker_name = worker_name or socket.gethostname()
        self._provider = provider
        self._instance_id = instance_id
        self._poll_interval = max(0.2, float(poll_interval_seconds))
        self._heartbeat_interval = max(1.0, float(heartbeat_interval_seconds))
        self._mock_engine = mock_engine
        self.profile: GpuProfile = detect_gpu_profile(mock_mode=mock_engine)

        self._cache = LocalArtifactCache(
            cache_dir or Path(os.environ.get("WORKER_CACHE_DIR", "/tmp/gsv-worker-cache")),
            max_bytes=cache_max_bytes,
        )
        self._engine: BaseTtsEngine = engine or (
            MockTtsEngine() if mock_engine else GptSoVitsApiV2Engine(base_url=gpt_sovits_url)
        )
        self._http = http_client or httpx.Client(timeout=120.0)
        self._owns_http = http_client is None

        self._stop_event = threading.Event()
        self._active_lock = threading.Lock()
        self._active_task_ids: set[str] = set()

    def _headers(self) -> dict[str, str]:
        return {"X-Worker-Token": self._token}

    def request_stop(self) -> None:
        """仅置位停止事件（信号安全），供信号处理器调用。"""
        self._stop_event.set()

    def close(self) -> None:
        self._stop_event.set()
        if self._owns_http:
            try:
                self._http.close()
            except Exception:
                pass

    def register(self) -> dict[str, Any]:
        self.profile = detect_gpu_profile(mock_mode=self._mock_engine)
        payload = {
            "id": self.worker_id,
            "name": self.worker_name,
            "provider": self._provider,
            "instance_id": self._instance_id,
            "gpu_name": self.profile.gpu_name,
            "vram_total_mb": self.profile.vram_total_mb,
            "vram_free_mb": self.profile.vram_free_mb,
            "fp16_enabled": self.profile.fp16_enabled,
            "max_concurrency": self.profile.max_concurrency,
            "tier": self.profile.tier,
        }
        resp = self._http.post(
            f"{self._base_url}/api/worker/register",
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        logger.info(
            "Worker 注册成功: id=%s gpu=%s vram=%dMB fp16=%s max_conc=%d tier=%s",
            self.worker_id,
            self.profile.gpu_name,
            self.profile.vram_total_mb,
            self.profile.fp16_enabled,
            self.profile.max_concurrency,
            self.profile.tier,
        )
        return resp.json()

    def send_heartbeat(self) -> dict[str, Any]:
        live_profile = detect_gpu_profile(mock_mode=self._mock_engine)
        with self._active_lock:
            active_ids = list(self._active_task_ids)
        payload = {
            "worker_id": self.worker_id,
            "status": "busy" if active_ids else "online",
            "gpu_name": live_profile.gpu_name,
            "vram_total_mb": live_profile.vram_total_mb,
            "vram_free_mb": live_profile.vram_free_mb,
            "active_tasks": len(active_ids),
            "active_task_ids": active_ids,
            "loaded_gpt": self._engine.loaded_gpt,
            "loaded_sovits": self._engine.loaded_sovits,
        }
        resp = self._http.post(
            f"{self._base_url}/api/worker/heartbeat",
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(self._heartbeat_interval):
            try:
                self.send_heartbeat()
            except Exception as exc:
                logger.warning("心跳上报失败: %s", exc)

    def _maybe_release_vram(self) -> None:
        """在 8GB 及以下显存环境完成任务后主动触发 Python/CUDA 缓存清理。"""
        if not self.profile.force_gc_after_task:
            return
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def poll_and_execute_once(self) -> bool:
        """拉取一条待执行任务并完整执行，若执行了任务返回 True，队列为空返回 False。"""
        resp = self._http.post(
            f"{self._base_url}/api/worker/poll",
            headers=self._headers(),
            json={"worker_id": self.worker_id},
        )
        resp.raise_for_status()
        job = resp.json().get("job")
        if not job:
            return False

        task_id = job["task_id"]
        logger.info("领取任务 %s (type=%s)", task_id, job.get("task_type"))
        with self._active_lock:
            self._active_task_ids.add(task_id)

        try:
            transfers = job.get("transfers") or {}
            ref_info = transfers.get("ref_audio") or {}
            if not ref_info.get("url"):
                raise RuntimeError("任务缺少参考音频下载地址")
            ref_path = self._cache.ensure_downloaded(
                key=ref_info["key"],
                url=ref_info["url"],
                http_client=self._http,
            )

            gpt_path: Path | None = None
            gpt_info = transfers.get("gpt_weights") or {}
            if gpt_info.get("url"):
                gpt_path = self._cache.ensure_downloaded(
                    key=gpt_info["key"],
                    url=gpt_info["url"],
                    http_client=self._http,
                )

            sovits_path: Path | None = None
            sovits_info = transfers.get("sovits_weights") or {}
            if sovits_info.get("url"):
                sovits_path = self._cache.ensure_downloaded(
                    key=sovits_info["key"],
                    url=sovits_info["url"],
                    http_client=self._http,
                )

            wav_bytes, duration = self._engine.synthesize(
                ref_audio_path=ref_path,
                snapshot=job["snapshot"],
                profile=self.profile,
                gpt_weights_path=gpt_path,
                sovits_weights_path=sovits_path,
            )

            out_info = transfers.get("output_audio") or {}
            put_resp = self._http.put(
                out_info["url"],
                content=wav_bytes,
                headers={"Content-Type": out_info.get("content_type", "audio/wav")},
            )
            put_resp.raise_for_status()

            comp_resp = self._http.post(
                f"{self._base_url}/api/worker/tasks/{task_id}/complete",
                headers=self._headers(),
                json={
                    "worker_id": self.worker_id,
                    "output_audio_key": out_info["key"],
                    "output_duration": duration,
                    "output_size": len(wav_bytes),
                },
            )
            comp_resp.raise_for_status()
            logger.info("任务 %s 合成完成（时长 %.2fs，大小 %d 字节）", task_id, duration, len(wav_bytes))
        except Exception as exc:
            logger.exception("任务 %s 执行失败: %s", task_id, exc)
            try:
                self._http.post(
                    f"{self._base_url}/api/worker/tasks/{task_id}/fail",
                    headers=self._headers(),
                    json={
                        "worker_id": self.worker_id,
                        "error_message": str(exc),
                        "retryable": isinstance(exc, (httpx.TransportError, TimeoutError)),
                    },
                )
            except Exception as report_exc:
                logger.error("上报任务失败状态出错: %s", report_exc)
        finally:
            with self._active_lock:
                self._active_task_ids.discard(task_id)
            self._maybe_release_vram()
        return True

    def run_forever(self) -> None:
        """启动注册、心跳守护线程与主轮询循环。"""
        # 启动时等待控制面可用并完成首次注册
        while not self._stop_event.is_set():
            try:
                self.register()
                break
            except Exception as exc:
                logger.warning("注册控制面失败，3 秒后重试: %s", exc)
                self._stop_event.wait(3.0)

        hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True, name="worker-heartbeat")
        hb_thread.start()

        while not self._stop_event.is_set():
            try:
                worked = self.poll_and_execute_once()
                if not worked:
                    self._stop_event.wait(self._poll_interval)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    # 控制面可能重启或清除了 Worker 记录，重新注册
                    try:
                        self.register()
                    except Exception:
                        pass
                else:
                    logger.warning("轮询异常 (%s): %s", exc.response.status_code, exc)
                self._stop_event.wait(self._poll_interval)
            except Exception as exc:
                logger.warning("轮询连接异常: %s", exc)
                self._stop_event.wait(self._poll_interval)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPT-SoVITS Studio GPU Worker Agent")
    parser.add_argument("--control-plane", default=os.environ.get("CONTROL_PLANE_URL", "http://127.0.0.1:8795"))
    parser.add_argument("--worker-token", default=os.environ.get("WORKER_TOKEN", ""))
    parser.add_argument("--worker-id", default=os.environ.get("WORKER_ID", ""))
    parser.add_argument("--worker-name", default=os.environ.get("WORKER_NAME", ""))
    parser.add_argument("--provider", default=os.environ.get("WORKER_PROVIDER", "manual"))
    parser.add_argument("--instance-id", default=os.environ.get("WORKER_INSTANCE_ID", ""))
    parser.add_argument("--gpt-sovits-url", default=os.environ.get("GPT_SOVITS_API_URL", "http://127.0.0.1:9880"))
    parser.add_argument("--poll-interval", type=float, default=float(os.environ.get("WORKER_POLL_INTERVAL", "2.0")))
    parser.add_argument("--mock-engine", action="store_true", default=os.environ.get("WORKER_MOCK_ENGINE", "").lower() in ("1", "true", "yes"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.worker_token:
        raise SystemExit("错误: 必须通过 --worker-token 或环境变量 WORKER_TOKEN 提供 Worker 令牌")

    agent = StudioWorkerAgent(
        control_plane_url=args.control_plane,
        worker_token=args.worker_token,
        worker_id=args.worker_id or None,
        worker_name=args.worker_name or None,
        provider=args.provider,
        instance_id=args.instance_id,
        poll_interval_seconds=args.poll_interval,
        mock_engine=args.mock_engine,
        gpt_sovits_url=args.gpt_sovits_url,
    )

    def _handle_signal(_sig, _frame):
        agent.request_stop()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        agent.run_forever()
    finally:
        agent.close()


if __name__ == "__main__":
    main()
