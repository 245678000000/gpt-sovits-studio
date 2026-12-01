"""核心业务编排层：声音库、任务快照、一次性传输令牌、按需开机与防误杀看门狗。"""

from __future__ import annotations

import asyncio
import io
import re
import secrets
import time
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from backend.audio_utils import normalize_reference_audio, parse_wav_duration, prepare_voice_reference_audio
from backend.auth import AuthManager
from backend.colab_runtime import ColabRuntime, VALID_MODEL_VERSIONS
from backend.config import SecretStore, StudioPaths, mask_secret
from backend.database import Database, utc_now, utc_now_iso
from backend.events import EventBus
from backend.oauth_manager import UnifiedOAuthManager
from backend.providers.base import ComputeProvider, ComputeStatus
from backend.providers.factory import build_compute_provider
from backend.storage.factory import StorageManager
from backend.text_utils import clean_prompt_text, clean_tts_text


@dataclass
class ArtifactToken:
    """签发给 GPU Worker 的短时单目标对象读写令牌（严防 Google Drive 凭据外泄）。"""

    token: str
    mode: str  # read | write
    key: str
    content_type: str
    expires_at: float


class StudioService:
    """聚合全部核心子系统，提供给 HTTP 路由与后台定时任务调用。"""

    def __init__(
        self,
        *,
        paths: StudioPaths,
        db: Database,
        secrets_store: SecretStore,
        auth: AuthManager,
        storage_manager: StorageManager,
        event_bus: EventBus,
        provider_factory: Callable[[dict[str, Any], SecretStore], ComputeProvider] = build_compute_provider,
    ) -> None:
        self.paths = paths
        self.db = db
        self.secrets = secrets_store
        self.auth = auth
        self.storage = storage_manager
        self.events = event_bus
        self._provider_factory = provider_factory
        self.colab = ColabRuntime(
            paths,
            db,
            emit=event_bus.publish,
            drive_cache_provider=storage_manager.get_gdrive_cache_context,
        )
        self.oauth = UnifiedOAuthManager(db, self.colab, storage_manager.drive_oauth)

        self._compute_lock = asyncio.Lock()
        self._colab_task_lock = asyncio.Lock()
        self._training_lock = asyncio.Lock()
        self._artifact_tokens: dict[str, ArtifactToken] = {}
        self._last_compute_state: dict[str, Any] = {
            "provider": "manual",
            "state": "stopped",
            "detail": "尚未触发云端算力调度",
            "updated_at": utc_now_iso(),
        }

    # ---------------- 脱敏配置读取与更新 ----------------

    def get_sanitized_settings(self) -> dict[str, Any]:
        """返回完整公开配置 + 已脱敏的凭据状态标记，严禁暴露明文密钥。"""
        settings = self.db.get_app_settings()
        sec = self.secrets.load()
        return {
            **settings,
            "secrets_status": {
                "has_s3_secret_key": bool(sec.get("s3_secret_access_key")),
                "s3_secret_preview": mask_secret(sec.get("s3_secret_access_key")),
                "has_runpod_api_key": bool(sec.get("runpod_api_key")),
                "runpod_key_preview": mask_secret(sec.get("runpod_api_key")),
                "has_autodl_api_token": bool(sec.get("autodl_api_token")),
                "autodl_token_preview": mask_secret(sec.get("autodl_api_token")),
                "has_manual_webhook_secret": bool(sec.get("manual_webhook_secret")),
                "worker_token_preview": mask_secret(self.auth.get_worker_token(), 6, 4),
            },
            "gdrive_oauth": self.storage.drive_oauth.get_public_status(),
        }

    def update_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        """拆分保存公开配置到 SQLite 与敏感凭据到 0600 secrets.json。"""
        public_patch: dict[str, Any] = {}
        secret_patch: dict[str, Any] = {}

        for section in ("storage", "compute", "inference"):
            if section in payload and isinstance(payload[section], dict):
                public_patch[section] = payload[section]
        # 若粘贴了 Google Drive 文件夹 URL，自动提取其中的 Folder ID
        gd_patch = (public_patch.get("storage") or {}).get("gdrive")
        if isinstance(gd_patch, dict) and gd_patch.get("root_folder_url"):
            m = re.search(r"/folders/([A-Za-z0-9_-]{10,})", str(gd_patch["root_folder_url"]))
            if m and not str(gd_patch.get("root_folder_id") or "").strip():
                gd_patch["root_folder_id"] = m.group(1)
        if "public_base_url" in payload and isinstance(payload["public_base_url"], str):
            public_patch["public_base_url"] = payload["public_base_url"].strip().rstrip("/")

        secrets_in = payload.get("secrets")
        if isinstance(secrets_in, dict):
            allowed_secret_keys = {
                "s3_secret_access_key",
                "runpod_api_key",
                "autodl_api_token",
                "manual_webhook_secret",
            }
            for k, v in secrets_in.items():
                if k in allowed_secret_keys and isinstance(v, str) and v.strip():
                    secret_patch[k] = v.strip()

        if public_patch:
            self.db.update_app_settings(public_patch)
        if secret_patch:
            self.secrets.update(secret_patch)
        return self.get_sanitized_settings()

    # ---------------- 一次性传输令牌 ----------------

    def issue_artifact_token(
        self,
        *,
        mode: str,
        key: str,
        content_type: str = "application/octet-stream",
        ttl_seconds: int = 900,
    ) -> str:
        now = time.time()
        # 清理过期令牌防止内存累积
        self._artifact_tokens = {k: v for k, v in self._artifact_tokens.items() if v.expires_at > now}
        raw = secrets.token_urlsafe(32)
        self._artifact_tokens[raw] = ArtifactToken(
            token=raw,
            mode=mode,
            key=key,
            content_type=content_type,
            expires_at=now + ttl_seconds,
        )
        return raw

    def consume_artifact_token(self, token: str, expected_mode: str) -> ArtifactToken | None:
        item = self._artifact_tokens.get(token)
        if not item or item.expires_at < time.time() or item.mode != expected_mode:
            return None
        return item

    # ---------------- 个人声音库 ----------------

    def create_voice(
        self,
        *,
        name: str,
        prompt_text: str,
        prompt_lang: str,
        audio_bytes: bytes,
        filename: str,
        description: str = "",
        tags: list[str] | None = None,
        default_text_lang: str = "zh",
        default_speed: float = 1.0,
        default_params: dict[str, Any] | None = None,
        gpt_weights_key: str = "",
        sovits_weights_key: str = "",
        denoise: bool = False,
    ) -> dict[str, Any]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("声音名称不能为空")

        resolved_lang = prompt_lang.strip() or "zh"
        cleaned_prompt = clean_prompt_text(prompt_text, resolved_lang)

        prepared = prepare_voice_reference_audio(audio_bytes, filename, denoise=denoise)
        voice_id = f"v_{uuid.uuid4().hex[:12]}"
        ref_key = f"voices/{voice_id}/ref{prepared.primary_ext}"
        backend = self.storage.get_backend()
        backend.put_bytes(ref_key, prepared.primary_bytes, content_type=prepared.primary_content_type)

        aux_keys: list[str] = []
        for idx, clip_bytes in enumerate(prepared.aux_clips):
            akey = f"voices/{voice_id}/aux_{idx}.wav"
            backend.put_bytes(akey, clip_bytes, content_type="audio/wav")
            aux_keys.append(akey)

        source_key = ""
        if prepared.source_bytes:
            source_key = f"voices/{voice_id}/source.wav"
            backend.put_bytes(source_key, prepared.source_bytes, content_type="audio/wav")

        return self.db.create_voice(
            {
                "id": voice_id,
                "name": clean_name,
                "description": description.strip(),
                "tags": tags or [],
                "ref_audio_key": ref_key,
                "ref_audio_filename": Path(filename or f"ref{prepared.primary_ext}").name if filename else f"ref{prepared.primary_ext}",
                "ref_audio_duration": prepared.primary_duration,
                "ref_audio_size": len(prepared.primary_bytes),
                "aux_ref_audio_keys": aux_keys,
                "source_audio_key": source_key,
                "source_audio_duration": prepared.source_duration or prepared.primary_duration,
                "denoise_applied": prepared.denoise_applied,
                "prompt_text": cleaned_prompt,
                "prompt_lang": resolved_lang,
                "default_text_lang": default_text_lang.strip() or "zh",
                "default_speed": max(0.5, min(float(default_speed or 1.0), 2.0)),
                "default_params": default_params or {},
                "gpt_weights_key": gpt_weights_key.strip(),
                "sovits_weights_key": sovits_weights_key.strip(),
            }
        )

    def delete_voice(self, voice_id: str) -> dict[str, Any] | None:
        deleted = self.db.delete_voice(voice_id)
        if deleted:
            backend = self.storage.get_backend()
            keys = [deleted.get("ref_audio_key"), deleted.get("source_audio_key"), *(deleted.get("aux_ref_audio_keys") or [])]
            for k in keys:
                if k:
                    try:
                        backend.delete(k)
                    except Exception:
                        pass
        return deleted

    # ---------------- 任务提交与按需开机 ----------------

    async def submit_tts_task(
        self,
        *,
        text: str,
        text_lang: str,
        voice_id: str = "",
        temp_ref_audio_bytes: bytes | None = None,
        temp_ref_audio_filename: str = "ref.wav",
        prompt_text: str = "",
        prompt_lang: str = "zh",
        speed_factor: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
        sample_steps: int | None = None,
        text_split_method: str | None = None,
        batch_size: int | None = None,
        seed: int = -1,
        gpt_weights_key: str = "",
        sovits_weights_key: str = "",
        project_name: str = "",
        source: str = "web",
        save_as_voice_name: str = "",
        auto_clean_text: bool | None = None,
        denoise: bool = False,
    ) -> dict[str, Any]:
        """冻结生成参数快照入队，并在无可用 GPU 且允许自动开机时触发云算力启动。"""
        raw_text = (text or "").strip()
        if not raw_text:
            raise ValueError("待合成文本不能为空")

        settings = self.db.get_app_settings()
        inf_cfg = settings.get("inference", {})
        should_clean = bool(inf_cfg.get("auto_clean_text", True) if auto_clean_text is None else auto_clean_text)
        synth_text = clean_tts_text(raw_text, auto_clean=should_clean)

        voice: dict[str, Any] | None = None
        aux_ref_audio_keys: list[str] = []
        if voice_id:
            voice = self.db.find_voice_by_id_or_name(voice_id)
            if not voice:
                raise LookupError(f"未找到指定声音配置: {voice_id}")
            ref_audio_key = voice["ref_audio_key"]
            aux_ref_audio_keys = list(voice.get("aux_ref_audio_keys") or [])
            resolved_prompt_lang = prompt_lang.strip() or voice["prompt_lang"]
            resolved_prompt_text = clean_prompt_text(prompt_text.strip() or voice["prompt_text"], resolved_prompt_lang)
            resolved_gpt = gpt_weights_key.strip() or voice.get("gpt_weights_key", "")
            resolved_sovits = sovits_weights_key.strip() or voice.get("sovits_weights_key", "")
            resolved_speed = (
                float(speed_factor)
                if speed_factor is not None
                else float(voice.get("default_speed", inf_cfg.get("default_speed", 1.0)))
            )
            voice_name = voice["name"]
            resolved_voice_id = voice["id"]
        else:
            if not temp_ref_audio_bytes:
                raise ValueError("请选择个人声音或上传参考音频")
            resolved_prompt_lang = prompt_lang.strip() or inf_cfg.get("default_prompt_lang", "zh")
            resolved_prompt_text = clean_prompt_text(prompt_text, resolved_prompt_lang)
            if save_as_voice_name.strip():
                voice = self.create_voice(
                    name=save_as_voice_name.strip(),
                    prompt_text=resolved_prompt_text,
                    prompt_lang=resolved_prompt_lang,
                    audio_bytes=temp_ref_audio_bytes,
                    filename=temp_ref_audio_filename,
                    default_text_lang=text_lang or "zh",
                    default_speed=float(speed_factor if speed_factor is not None else 1.0),
                    gpt_weights_key=gpt_weights_key,
                    sovits_weights_key=sovits_weights_key,
                    denoise=denoise,
                )
                ref_audio_key = voice["ref_audio_key"]
                aux_ref_audio_keys = list(voice.get("aux_ref_audio_keys") or [])
                voice_name = voice["name"]
                resolved_voice_id = voice["id"]
            else:
                prepared = prepare_voice_reference_audio(
                    temp_ref_audio_bytes, temp_ref_audio_filename, denoise=denoise
                )
                temp_id = uuid.uuid4().hex[:12]
                ref_audio_key = f"voices/temp/{temp_id}{prepared.primary_ext}"
                backend = self.storage.get_backend()
                backend.put_bytes(ref_audio_key, prepared.primary_bytes, content_type=prepared.primary_content_type)
                for idx, clip_bytes in enumerate(prepared.aux_clips):
                    akey = f"voices/temp/{temp_id}_aux_{idx}.wav"
                    backend.put_bytes(akey, clip_bytes, content_type="audio/wav")
                    aux_ref_audio_keys.append(akey)
                voice_name = "临时参考音频"
                resolved_voice_id = ""
            resolved_gpt = gpt_weights_key.strip()
            resolved_sovits = sovits_weights_key.strip()
            resolved_speed = float(
                speed_factor if speed_factor is not None else inf_cfg.get("default_speed", 1.0)
            )

        snapshot = {
            "text": synth_text,
            "text_lang": (text_lang or inf_cfg.get("default_text_lang", "zh")).strip(),
            "ref_audio_key": ref_audio_key,
            "aux_ref_audio_keys": aux_ref_audio_keys,
            "prompt_text": resolved_prompt_text,
            "prompt_lang": resolved_prompt_lang,
            "speed_factor": max(0.5, min(resolved_speed, 2.0)),
            "top_k": int(top_k if top_k is not None else inf_cfg.get("default_top_k", 15)),
            "top_p": float(top_p if top_p is not None else inf_cfg.get("default_top_p", 1.0)),
            "temperature": float(
                temperature if temperature is not None else inf_cfg.get("default_temperature", 1.0)
            ),
            "repetition_penalty": float(
                repetition_penalty
                if repetition_penalty is not None
                else inf_cfg.get("default_repetition_penalty", 1.35)
            ),
            "sample_steps": int(
                sample_steps if sample_steps is not None else inf_cfg.get("default_sample_steps", 16)
            ),
            "text_split_method": str(
                text_split_method or inf_cfg.get("default_text_split_method", "cut5")
            ),
            "batch_size": max(1, int(batch_size if batch_size is not None else inf_cfg.get("default_batch_size", 1))),
            "seed": int(seed),
            "media_type": "wav",
            "gpt_weights_key": resolved_gpt,
            "sovits_weights_key": resolved_sovits,
        }

        task = self.db.create_task(
            text=raw_text,
            text_lang=snapshot["text_lang"],
            snapshot=snapshot,
            voice_id=resolved_voice_id,
            voice_name=voice_name,
            project_name=project_name,
            status="queued",
            max_retries=int(inf_cfg.get("task_max_retries", 2)),
            source=source,
        )
        self.events.publish("task_updated", task)

        # 若当前无在线 Worker 且开启了按需自动拉起 GPU，则异步尝试开机
        if not self.db.list_online_workers() and settings.get("compute", {}).get("auto_start_gpu", True):
            started = await self.start_compute(triggered_by="auto_queue")
            if started.get("state") in ("starting", "running"):
                updated = self.db.update_task_status_to_starting(task["id"])
                if updated:
                    task = updated
                    self.events.publish("task_updated", task)

        return task

    async def wait_for_task(self, task_id: str, timeout_seconds: float = 180.0) -> dict[str, Any]:
        """等待指定任务进入终态（供同步 API 与 OpenAI /v1/audio/speech 使用）。"""
        current = self.db.get_task(task_id)
        if not current:
            raise LookupError("任务不存在")
        if current["status"] in ("succeeded", "failed", "cancelled"):
            return current

        ev = self.events.register_task_waiter(task_id)
        deadline = time.monotonic() + max(1.0, timeout_seconds)
        try:
            while True:
                current = self.db.get_task(task_id)
                if not current:
                    raise LookupError("任务不存在")
                if current["status"] in ("succeeded", "failed", "cancelled"):
                    return current
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"等待语音合成超时（当前状态: {current['status']}）")
                ev.clear()
                try:
                    await asyncio.wait_for(ev.wait(), timeout=min(1.0, remaining))
                except asyncio.TimeoutError:
                    continue
        finally:
            self.events.unregister_task_waiter(task_id, ev)

    # ---------------- Worker 协议编排 ----------------

    @staticmethod
    def _build_output_key(task: dict[str, Any]) -> str:
        proj = re.sub(r"[\\/:*?\"<>|]+", "_", str(task.get("project_name") or "").strip()).strip(".")
        if proj:
            return f"outputs/projects/{proj}/{task['id']}.wav"
        month_bucket = utc_now().strftime("%Y-%m")
        return f"outputs/{month_bucket}/{task['id']}.wav"

    def prune_local_archived_outputs(self) -> dict[str, Any]:
        """当主存储为 Google Drive / S3 时，清理 VPS 本地残留的 outputs 音频以释放磁盘空间。"""
        backend_name = self.db.get_app_settings().get("storage", {}).get("backend", "local")
        if backend_name == "local":
            return {"ok": False, "deleted_files": 0, "freed_bytes": 0, "detail": "当前正使用本地存储，跳过清理以防误删音频"}
        outputs_dir = self.paths.local_storage_dir / "outputs"
        if not outputs_dir.is_dir():
            return {"ok": True, "deleted_files": 0, "freed_bytes": 0, "detail": "本地无冗余音频缓存"}
        deleted = 0
        freed = 0
        for p in list(outputs_dir.rglob("*.wav")):
            if p.is_file():
                try:
                    freed += p.stat().st_size
                    p.unlink()
                    deleted += 1
                except OSError:
                    continue
        return {
            "ok": True,
            "deleted_files": deleted,
            "freed_bytes": freed,
            "detail": f"已清理 {deleted} 个已归档本地音频，释放 {freed / (1024 * 1024):.2f} MB",
        }

    def build_tasks_zip(self, task_ids: list[str]) -> bytes:
        """将多条已完成任务的 WAV 音频打包为一个 ZIP 字节流供前端一键批量下载。"""
        backend = self.storage.get_backend()
        buf = io.BytesIO()
        added = 0
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for tid in task_ids[:100]:
                task = self.db.get_task(tid)
                if not task or task.get("status") != "succeeded" or not task.get("output_audio_key"):
                    continue
                try:
                    wav_bytes = backend.get_bytes(task["output_audio_key"])
                except FileNotFoundError:
                    continue
                snippet = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", (task.get("text") or "")[:18]).strip("_")
                proj_prefix = f"{re.sub(r'[\\\\/:*?\"<>|]+', '_', task['project_name'])}/" if task.get("project_name") else ""
                arcname = f"{proj_prefix}{task['id']}_{snippet or 'audio'}.wav"
                zf.writestr(arcname, wav_bytes)
                added += 1
        if added == 0:
            raise ValueError("所选任务中没有可下载的已完成 WAV 音频")
        return buf.getvalue()

    def poll_task_for_worker(self, worker_id: str, base_url: str) -> dict[str, Any] | None:
        """为在线 Worker 原子分配任务，并签发对应的存储下载/上传地址。"""
        workers = {w["id"]: w for w in self.db.list_workers()}
        worker = workers.get(worker_id)
        if not worker:
            raise LookupError("Worker 未注册，请先调用 register")

        lease_seconds = int(self.db.get_app_settings().get("inference", {}).get("task_lease_seconds", 90))
        task = self.db.claim_next_task(
            worker_id=worker_id,
            gpu_name=worker.get("gpu_name", "Unknown GPU"),
            lease_seconds=lease_seconds,
        )
        if not task:
            return None

        self.db.touch_worker_activity(worker_id)
        self.events.publish("task_updated", task)

        snap = task["snapshot"]
        output_key = self._build_output_key(task)

        backend = self.storage.get_backend()
        clean_base = base_url.rstrip("/")

        def make_read_transfer(key: str) -> dict[str, Any]:
            if not key:
                return {}
            presigned = backend.presign_get(key, expires_seconds=900)
            if presigned:
                return {"key": key, "url": presigned, "direct": True}
            tok = self.issue_artifact_token(mode="read", key=key)
            return {"key": key, "url": f"{clean_base}/api/worker/artifacts/{tok}", "direct": False}

        def make_write_transfer(key: str, content_type: str) -> dict[str, Any]:
            presigned = backend.presign_put(key, content_type=content_type, expires_seconds=900)
            if presigned:
                return {"key": key, "url": presigned, "direct": True, "content_type": content_type}
            tok = self.issue_artifact_token(mode="write", key=key, content_type=content_type)
            return {
                "key": key,
                "url": f"{clean_base}/api/worker/artifacts/{tok}",
                "direct": False,
                "content_type": content_type,
            }

        return {
            "task_id": task["id"],
            "task_type": task["task_type"],
            "lease_seconds": lease_seconds,
            "snapshot": snap,
            "transfers": {
                "ref_audio": make_read_transfer(snap["ref_audio_key"]),
                "gpt_weights": make_read_transfer(snap.get("gpt_weights_key", "")),
                "sovits_weights": make_read_transfer(snap.get("sovits_weights_key", "")),
                "output_audio": make_write_transfer(output_key, "audio/wav"),
            },
        }

    def finalize_worker_task_success(
        self,
        *,
        task_id: str,
        worker_id: str,
        output_audio_key: str,
        output_duration: float,
        output_size: int,
    ) -> dict[str, Any]:
        # 若 Worker 未能解析 WAV 时长，且存储可快速读取，保持容错
        duration = float(output_duration or 0.0)
        size = int(output_size or 0)
        if duration <= 0 and size == 0:
            try:
                raw = self.storage.get_backend().get_bytes(output_audio_key)
                size = len(raw)
                duration = parse_wav_duration(raw)
            except Exception:
                pass
        completed = self.db.complete_task(
            task_id=task_id,
            worker_id=worker_id,
            output_audio_key=output_audio_key,
            output_duration=duration,
            output_size=size,
        )
        if not completed:
            raise LookupError("任务不存在、已取消或租约已失效")
        self.db.touch_worker_activity(worker_id)
        self.events.publish("task_updated", completed)
        return completed

    def finalize_worker_task_failure(
        self,
        *,
        task_id: str,
        worker_id: str,
        error_message: str,
        retryable: bool = False,
    ) -> dict[str, Any]:
        updated = self.db.fail_task(
            task_id=task_id,
            worker_id=worker_id,
            error_message=error_message[:1000],
            retryable=retryable,
        )
        if not updated:
            raise LookupError("任务不存在或租约已失效")
        self.db.touch_worker_activity(worker_id)
        self.events.publish("task_updated", updated)
        return updated

    # ---------------- GPU 按需启停与防误杀看门狗 ----------------

    def _get_provider(self) -> ComputeProvider:
        return self._provider_factory(self.db.get_app_settings(), self.secrets)

    def get_compute_overview(self, refresh_remote: bool = False) -> dict[str, Any]:
        settings = self.db.get_app_settings()
        compute_cfg = settings.get("compute", {})
        workers = self.db.list_workers()
        online_workers = [w for w in workers if w["status"] in ("online", "busy")]

        remote_state = dict(self._last_compute_state)
        if refresh_remote:
            provider = self._get_provider()
            st = provider.status()
            remote_state = {**st.to_dict(), "updated_at": utc_now_iso()}
            self._last_compute_state = remote_state

        idle_seconds = 0
        if online_workers:
            anchors = [
                max(w["ready_at"], w["last_activity_at"])
                for w in online_workers
            ]
            latest_anchor = max(anchors)
            try:
                anchor_dt = datetime.fromisoformat(latest_anchor)
                idle_seconds = max(0, int((utc_now() - anchor_dt).total_seconds()))
            except ValueError:
                idle_seconds = 0

        return {
            "provider": compute_cfg.get("provider", "manual"),
            "runtime_mode": compute_cfg.get("runtime_mode", "temporary"),
            "auto_start_gpu": bool(compute_cfg.get("auto_start_gpu", True)),
            "idle_timeout_minutes": int(compute_cfg.get("idle_timeout_minutes", 10)),
            "idle_seconds": idle_seconds,
            "active_task_count": self.db.count_active_tasks(),
            "online_worker_count": len(online_workers),
            "workers": workers,
            "remote": remote_state,
        }

    async def start_compute(self, triggered_by: str = "manual") -> dict[str, Any]:
        async with self._compute_lock:
            provider = self._get_provider()
            # 防止已在 starting/running 时重复发起云 API 申请
            if triggered_by == "auto_queue" and self._last_compute_state.get("state") in ("starting", "running"):
                return self._last_compute_state
            try:
                st = await asyncio.to_thread(provider.start)
                self._last_compute_state = {**st.to_dict(), "updated_at": utc_now_iso(), "triggered_by": triggered_by}
            except Exception as exc:
                self._last_compute_state = {
                    "provider": provider.provider_name,
                    "state": "unknown",
                    "detail": f"触发 GPU 开机失败: {exc}",
                    "updated_at": utc_now_iso(),
                    "triggered_by": triggered_by,
                }
            self.events.publish("compute_updated", self.get_compute_overview(refresh_remote=False))
            return self._last_compute_state

    async def stop_compute(self, reason: str = "manual") -> dict[str, Any]:
        async with self._compute_lock:
            provider = self._get_provider()
            try:
                st = await asyncio.to_thread(provider.stop)
                self._last_compute_state = {**st.to_dict(), "updated_at": utc_now_iso(), "stop_reason": reason}
            except Exception as exc:
                self._last_compute_state = {
                    "provider": provider.provider_name,
                    "state": "unknown",
                    "detail": f"停止 GPU 失败: {exc}",
                    "updated_at": utc_now_iso(),
                    "stop_reason": reason,
                }
            self.db.mark_all_workers_offline()
            self.events.publish("compute_updated", self.get_compute_overview(refresh_remote=False))
            return self._last_compute_state

    async def maintenance_tick(self, now: datetime | None = None) -> dict[str, Any]:
        """后台巡检：清理超时 Worker、回收过期租约任务，并执行防误杀空闲关机检查。"""
        current = now or utc_now()
        stale_workers = self.db.mark_stale_workers_offline(stale_seconds=45, now=current)
        reclaimed_tasks = self.db.reclaim_expired_tasks(now=current)
        for t in reclaimed_tasks:
            self.events.publish("task_updated", t)
        if stale_workers:
            self.events.publish("compute_updated", self.get_compute_overview(refresh_remote=False))

        auto_stopped = await self.idle_watchdog_tick(now=current)
        return {
            "stale_workers": stale_workers,
            "reclaimed_tasks": [t["id"] for t in reclaimed_tasks],
            "auto_stopped": auto_stopped,
        }

    async def idle_watchdog_tick(self, now: datetime | None = None) -> bool:
        """空闲自动释放看门狗：严格锚定 max(ready_at, last_activity_at) 并在停机前加锁二次复核。"""
        current = now or utc_now()
        settings = self.db.get_app_settings()
        compute_cfg = settings.get("compute", {})

        # 常驻模式永不自动释放
        if compute_cfg.get("runtime_mode", "temporary") != "temporary":
            return False

        timeout_minutes = max(1, int(compute_cfg.get("idle_timeout_minutes", 10)))
        online_workers = self.db.list_online_workers()
        if not online_workers:
            return False

        if self.db.count_active_tasks() > 0:
            return False

        # 取所有在线 Worker 最晚一次就绪或活动时间作为空闲锚点
        anchors: list[datetime] = []
        for w in online_workers:
            anchor_str = max(w["ready_at"], w["last_activity_at"])
            try:
                anchors.append(datetime.fromisoformat(anchor_str))
            except ValueError:
                anchors.append(current)
        latest_anchor = max(anchors)
        if (current - latest_anchor).total_seconds() < timeout_minutes * 60:
            return False

        # 进入排他锁执行二次复核，杜绝新任务刚入队瞬间误关机
        async with self._compute_lock:
            if self.db.get_app_settings().get("compute", {}).get("runtime_mode") != "temporary":
                return False
            if self.db.count_active_tasks() > 0:
                return False
            still_online = self.db.list_online_workers()
            if not still_online:
                return False
            recheck_anchor = max(datetime.fromisoformat(max(w["ready_at"], w["last_activity_at"])) for w in still_online)
            if (current - recheck_anchor).total_seconds() < timeout_minutes * 60:
                return False

            provider = self._get_provider()
            st = await asyncio.to_thread(provider.stop)
            self._last_compute_state = {
                **st.to_dict(),
                "updated_at": current.isoformat(),
                "stop_reason": f"空闲超过 {timeout_minutes} 分钟自动释放",
            }
            self.db.mark_all_workers_offline()
            self.events.publish("compute_updated", self.get_compute_overview(refresh_remote=False))
            return True

    # ---------------- Colab 隧道自动消费任务与空闲看门狗 ----------------

    async def process_one_colab_task(self) -> bool:
        """若 Colab 运行时已就绪，自动领取一条排队任务并通过隧道直接推理回传 WAV。"""
        if self.colab.handle.get("state") != "ready" or self._colab_task_lock.locked() or self._training_lock.locked():
            return False

        async with self._colab_task_lock:
            if self.colab.handle.get("state") != "ready" or self._training_lock.locked():
                return False
            gpu_label = str(self.colab.handle.get("actual_gpu") or f"Colab {self.colab.handle.get('gpu') or 'GPU'}")
            lease_seconds = int(self.db.get_app_settings().get("inference", {}).get("task_lease_seconds", 90))
            task = self.db.claim_next_task(
                worker_id="colab-runtime",
                gpu_name=gpu_label,
                lease_seconds=max(lease_seconds, 240),
            )
            if not task:
                return False

            self.events.publish("task_updated", task)
            self.colab.touch_activity(persist=True)
            snap = task["snapshot"]
            backend = self.storage.get_backend()

            def _read_with_gdrive_fallback(key: str) -> bytes:
                try:
                    return backend.get_bytes(key)
                except Exception:
                    if backend.backend_name != "gdrive" and self.storage.drive_oauth.load_credentials():
                        return self.storage.get_backend("gdrive").get_bytes(key)
                    raise

            try:
                ref_key = snap["ref_audio_key"]
                ref_bytes = await asyncio.to_thread(_read_with_gdrive_fallback, ref_key)
                ref_ext = Path(ref_key).suffix or ".wav"

                aux_list: list[tuple[bytes, str]] = []
                for akey in snap.get("aux_ref_audio_keys") or []:
                    try:
                        ab = await asyncio.to_thread(_read_with_gdrive_fallback, akey)
                        aux_list.append((ab, Path(akey).suffix or ".wav"))
                    except Exception:
                        continue

                gpt_bytes = None
                if snap.get("gpt_weights_key"):
                    gpt_bytes = await asyncio.to_thread(_read_with_gdrive_fallback, snap["gpt_weights_key"])
                sovits_bytes = None
                if snap.get("sovits_weights_key"):
                    sovits_bytes = await asyncio.to_thread(_read_with_gdrive_fallback, snap["sovits_weights_key"])

                wav_bytes = await self.colab.synthesize_tts(
                    ref_audio_bytes=ref_bytes,
                    ref_audio_ext=ref_ext,
                    snapshot=snap,
                    aux_ref_audio_list=aux_list or None,
                    gpt_weights_bytes=gpt_bytes,
                    sovits_weights_bytes=sovits_bytes,
                )
                output_key = self._build_output_key(task)
                await asyncio.to_thread(backend.put_bytes, output_key, wav_bytes, "audio/wav")
                duration = parse_wav_duration(wav_bytes)
                completed = self.db.complete_task(
                    task_id=task["id"],
                    worker_id="colab-runtime",
                    output_audio_key=output_key,
                    output_duration=duration,
                    output_size=len(wav_bytes),
                )
                if completed:
                    self.events.publish("task_updated", completed)
                self.colab.touch_activity(persist=True)
            except Exception as exc:
                failed = self.db.fail_task(
                    task_id=task["id"],
                    worker_id="colab-runtime",
                    error_message=str(exc)[:1000],
                    retryable=False,
                )
                if failed:
                    self.events.publish("task_updated", failed)
            return True

    async def auto_transcribe_voice(self, voice_id: str) -> dict[str, Any]:
        """使用在线 Colab GPU Whisper 自动识别音色主参考音频文字并更新音色卡。"""
        voice = self.db.get_voice(voice_id)
        if not voice:
            raise LookupError("声音不存在")
        backend = self.storage.get_backend()
        ref_bytes = await asyncio.to_thread(backend.get_bytes, voice["ref_audio_key"])
        ext = Path(voice["ref_audio_key"]).suffix or ".wav"
        raw_text = await self.colab.transcribe_audio(
            audio_bytes=ref_bytes,
            ext=ext,
            lang=voice.get("prompt_lang") or "zh",
        )
        cleaned = clean_prompt_text(raw_text, voice.get("prompt_lang") or "zh")
        updated = self.db.update_voice(voice_id, {"prompt_text": cleaned}) or voice
        self.events.publish("voice_updated", updated)
        return updated

    async def start_voice_training(
        self,
        *,
        voice_id: str,
        extra_audio_bytes: bytes | None = None,
        extra_audio_filename: str = "train.wav",
        model_version: str = "v2ProPlus",
        sovits_epochs: int = 8,
        gpt_epochs: int = 15,
        denoise: bool = True,
    ) -> dict[str, Any]:
        """创建并异步启动 Colab GPU 专属声音微调训练任务，完成后自动归档并绑定到音色卡。"""
        voice = self.db.get_voice(voice_id)
        if not voice:
            raise LookupError("声音不存在")
        if self._training_lock.locked():
            raise RuntimeError("当前已有正在进行中的专属声音微调任务，请等待其完成")
        if self.colab.handle.get("state") != "ready":
            raise RuntimeError("请先在「算力与状态」启动 Colab GPU 并等待就绪后再发起微调训练")

        ver = model_version if model_version in ("v2ProPlus", "v2Pro", "v2") else "v2ProPlus"
        backend = self.storage.get_backend()

        # 确定训练音频来源：优先本次新上传的长素材 → 其次音色保留的原始完整长音频 → 最后主参考音频
        if extra_audio_bytes:
            prepared = prepare_voice_reference_audio(extra_audio_bytes, extra_audio_filename, denoise=False)
            train_wav = prepared.source_bytes or prepared.primary_bytes
            dataset_key = f"datasets/{voice_id}/train_{uuid.uuid4().hex[:8]}.wav"
            await asyncio.to_thread(backend.put_bytes, dataset_key, train_wav, "audio/wav")
            dataset_dur = prepared.source_duration or prepared.primary_duration
            # 同时更新音色卡保留的长音频记录，方便下次复训
            self.db.update_voice(
                voice_id,
                {"source_audio_key": dataset_key, "source_audio_duration": dataset_dur},
            )
        else:
            dataset_key = voice.get("source_audio_key") or voice["ref_audio_key"]
            train_wav = await asyncio.to_thread(backend.get_bytes, dataset_key)
            dataset_dur = float(voice.get("source_audio_duration") or voice.get("ref_audio_duration") or parse_wav_duration(train_wav))

        job = self.db.create_training_job(
            voice_id=voice_id,
            voice_name=voice["name"],
            model_version=ver,
            config={
                "sovits_epochs": max(2, min(int(sovits_epochs), 25)),
                "gpt_epochs": max(3, min(int(gpt_epochs), 30)),
                "denoise": bool(denoise),
                "lang": voice.get("prompt_lang") or "zh",
            },
            dataset_audio_key=dataset_key,
            dataset_duration=dataset_dur,
        )
        self.events.publish("training_updated", job)

        async def _bg_train() -> None:
            async with self._training_lock:
                started = self.db.update_training_job(
                    job["id"], status="running", stage="prepare", progress=1, started_at=utc_now_iso()
                )
                if started:
                    self.events.publish("training_updated", started)

                def _on_log(stage: str, progress: int, message: str) -> None:
                    upd = self.db.append_training_log(job["id"], message, stage=stage, progress=progress)
                    if upd:
                        self.events.publish("training_updated", upd)

                try:
                    drive_models = None
                    try:
                        drive_models = await asyncio.to_thread(self.storage.get_gdrive_models_context)
                    except Exception:
                        drive_models = None

                    result = await self.colab.run_voice_training(
                        exp_name=f"voice_{voice_id}",
                        audio_bytes=train_wav,
                        audio_ext=Path(dataset_key).suffix or ".wav",
                        lang=voice.get("prompt_lang") or "zh",
                        model_version=ver,
                        sovits_epochs=max(2, min(int(sovits_epochs), 25)),
                        gpt_epochs=max(3, min(int(gpt_epochs), 30)),
                        denoise=bool(denoise),
                        manual_prompt_text=voice.get("prompt_text") or "",
                        drive_models=drive_models,
                        on_log=_on_log,
                    )

                    gpt_key = f"models/gpt/{result['gpt_filename']}"
                    sovits_key = f"models/sovits/{result['sovits_filename']}"
                    if not result.get("uploaded_drive"):
                        await asyncio.to_thread(backend.put_bytes, gpt_key, result["gpt_bytes"], "application/octet-stream")
                        await asyncio.to_thread(backend.put_bytes, sovits_key, result["sovits_bytes"], "application/octet-stream")

                    # 自动将微调产出权重绑定至该音色卡（若原无参考文本，同步写入 Whisper 精准标注）
                    voice_patch: dict[str, Any] = {
                        "gpt_weights_key": gpt_key,
                        "sovits_weights_key": sovits_key,
                        "trained_model_version": ver,
                    }
                    if not (voice.get("prompt_text") or "").strip() and result.get("best_ref_text"):
                        voice_patch["prompt_text"] = clean_prompt_text(result["best_ref_text"], voice.get("prompt_lang") or "zh")
                    updated_voice = self.db.update_voice(voice_id, voice_patch)
                    if updated_voice:
                        self.events.publish("voice_updated", updated_voice)

                    # 刷新一次云端模型扫描缓存
                    try:
                        await asyncio.to_thread(self.storage.scan_models)
                    except Exception:
                        pass

                    done_job = self.db.update_training_job(
                        job["id"],
                        status="succeeded",
                        stage="done",
                        progress=100,
                        output_gpt_key=gpt_key,
                        output_sovits_key=sovits_key,
                        finished_at=utc_now_iso(),
                    )
                    if done_job:
                        self.events.publish("training_updated", done_job)
                except Exception as exc:
                    err_msg = str(exc)[:1000]
                    self.db.append_training_log(job["id"], f"微调训练失败：{err_msg}", stage="error")
                    failed_job = self.db.update_training_job(
                        job["id"],
                        status="failed",
                        stage="error",
                        error_message=err_msg,
                        finished_at=utc_now_iso(),
                    )
                    if failed_job:
                        self.events.publish("training_updated", failed_job)

        asyncio.create_task(_bg_train())
        return job

    async def colab_idle_watchdog_tick(self, now_ts: float | None = None) -> bool:
        """Colab 临时模式空闲自动关机看门狗（严格锚定 ready_at / last_activity 防误杀）。"""
        if self.colab.handle.get("state") != "ready":
            return False
        if self.colab.handle.get("mode", "temporary") != "temporary":
            return False
        if self.db.count_active_tasks() > 0 or self._colab_task_lock.locked() or self._training_lock.locked():
            return False

        timeout_min = max(1, int(self.db.get_app_settings().get("compute", {}).get("idle_timeout_minutes", 60)))
        anchor = max(
            float(self.colab.handle.get("ready_at") or 0.0),
            float(self.colab.handle.get("last_activity") or 0.0),
            float(self.colab.last_activity or 0.0),
        )
        now_val = time.time() if now_ts is None else float(now_ts)
        if anchor <= 0 or (now_val - anchor) < timeout_min * 60:
            return False

        # 二次复核无任务且不在训练中
        if self.db.count_active_tasks() > 0 or self._colab_task_lock.locked() or self._training_lock.locked():
            return False
        await self.colab.stop(reason=f"空闲超过 {timeout_min} 分钟自动关机", trigger="idle_watchdog")
        return True


