"""GPT-SoVITS Studio 控制面 FastAPI 入口。

包含：
- 管理员登录（Session Cookie）与可吊销 API Key / Worker Token 三层鉴权
- 个人声音库 CRUD、音频流试听与 WAV 下载
- 任务队列、历史记录、失败恢复与 SSE 实时推送
- GPU 算力控制与 Google Drive / S3 / 本地三后端存储管理
- Worker Pull 协议与一次性 Artifact 流式传输通道
- 外部原生 REST (/api/v1/*) 与 OpenAI 兼容 (/v1/audio/speech) 接口
- 静态托管 React/Vite 前端工作台
"""

from __future__ import annotations

import asyncio
import base64
import html
import json
import mimetypes
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend import __version__
from backend.audio_utils import parse_wav_duration
from backend.auth import SESSION_COOKIE_NAME, SESSION_TTL_DAYS, AuthManager
from backend.config import SecretStore, StudioPaths
from backend.database import Database
from backend.events import EventBus
from backend.services import StudioService
from backend.storage.factory import StorageManager


# ---------------- 请求体模型 ----------------

class LoginBody(BaseModel):
    password: str


class ChangePasswordBody(BaseModel):
    current_password: str
    new_password: str = Field(min_length=6)


class CreateApiKeyBody(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class UpdateVoiceBody(BaseModel):
    name: str | None = None
    description: str | None = None
    tags: list[str] | None = None
    prompt_text: str | None = None
    prompt_lang: str | None = None
    default_text_lang: str | None = None
    default_speed: float | None = None
    default_params: dict[str, Any] | None = None
    gpt_weights_key: str | None = None
    sovits_weights_key: str | None = None


class ComputeModeBody(BaseModel):
    runtime_mode: str = Field(pattern="^(temporary|persistent)$")
    idle_timeout_minutes: int | None = Field(default=None, ge=1, le=1440)
    auto_start_gpu: bool | None = None


class DrivePkceStartBody(BaseModel):
    client_id: str
    client_secret: str = ""
    redirect_uri: str = ""


class DrivePkceExchangeBody(BaseModel):
    code_or_url: str
    state: str = ""


class DriveImportBody(BaseModel):
    credentials: dict[str, Any]
    verify_live: bool = True


class ColabAccountCreateBody(BaseModel):
    account_id: str = ""
    label: str = ""


class ColabActiveAccountBody(BaseModel):
    account_id: str


class OAuthStartBody(BaseModel):
    account_id: str | None = None
    label: str = ""
    client_id: str = ""
    client_secret: str = ""
    client_json: str = ""
    flow_mode: str = "manual"
    redirect_uri: str = ""


class OAuthExchangeBody(BaseModel):
    code_or_url: str
    flow_id: str = ""
    state: str = ""


class OAuthImportBody(BaseModel):
    credentials: dict[str, Any] | str
    account_id: str | None = None
    label: str = ""
    verify: bool = True


class ColabStartBody(BaseModel):
    gpu: str = "T4"
    mode: str = Field(default="temporary", pattern="^(temporary|persistent)$")
    account_id: str | None = None
    gpu_strategy: str = Field(default="single", pattern="^(single|fallback)$")
    fallback_gpus: list[str] | None = None
    min_vram_gb: float = 0
    auto_retry: bool = False
    max_retries: int | None = None
    retry_interval: float | None = None


class ColabModelVersionBody(BaseModel):
    model_version: str = Field(pattern="^(v2ProPlus|v2Pro|v4|v2)$")
    reload_if_running: bool = True


class CreateProjectBody(BaseModel):
    name: str = Field(min_length=1, max_length=48)


class SavePresetBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    params: dict[str, Any] = Field(default_factory=dict)


class UpdateTaskMetaBody(BaseModel):
    is_favorite: bool | None = None
    project_name: str | None = None


class BatchTasksBody(BaseModel):
    lines: list[str] = Field(min_length=1, max_length=100)
    voice_id: str = Field(min_length=1)
    text_lang: str = "zh"
    speed_factor: float = Field(default=1.0, ge=0.5, le=2.0)
    top_k: int = 15
    top_p: float = 1.0
    temperature: float = 1.0
    repetition_penalty: float = 1.35
    sample_steps: int = 16
    auto_clean_text: bool = True
    text_split_method: str = "cut5"
    seed: int = -1
    gpt_weights_key: str = ""
    sovits_weights_key: str = ""
    project_name: str = ""


class BatchZipBody(BaseModel):
    task_ids: list[str] = Field(min_length=1, max_length=100)


class WorkerRegisterBody(BaseModel):
    id: str = Field(min_length=2, max_length=80)
    name: str = ""
    provider: str = "manual"
    instance_id: str = ""
    gpu_name: str = "Unknown GPU"
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    fp16_enabled: bool = True
    max_concurrency: int = 1
    tier: str = "low_vram_8gb"


class WorkerHeartbeatBody(BaseModel):
    worker_id: str
    status: str = "online"
    gpu_name: str | None = None
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    active_tasks: int = 0
    active_task_ids: list[str] = Field(default_factory=list)
    loaded_gpt: str | None = None
    loaded_sovits: str | None = None


class WorkerPollBody(BaseModel):
    worker_id: str


class WorkerCompleteBody(BaseModel):
    worker_id: str
    output_audio_key: str
    output_duration: float = 0.0
    output_size: int = 0


class WorkerFailBody(BaseModel):
    worker_id: str
    error_message: str
    retryable: bool = False


class ExternalTtsBody(BaseModel):
    text: str = Field(min_length=1)
    text_lang: str = "zh"
    voice_id: str = ""
    ref_audio_base64: str = ""
    ref_audio_filename: str = "ref.wav"
    prompt_text: str = ""
    prompt_lang: str = "zh"
    speed_factor: float | None = Field(default=None, ge=0.5, le=2.0)
    top_k: int | None = None
    top_p: float | None = None
    temperature: float | None = None
    repetition_penalty: float | None = None
    sample_steps: int | None = None
    auto_clean_text: bool | None = None
    text_split_method: str | None = None
    batch_size: int | None = None
    seed: int = -1
    gpt_weights_key: str = ""
    sovits_weights_key: str = ""
    wait: bool = False
    timeout_seconds: float = Field(default=180.0, ge=1.0, le=600.0)


class OpenAISpeechBody(BaseModel):
    model: str = "gpt-sovits"
    input: str = Field(min_length=1)
    voice: str = "default"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    response_format: str = "wav"
    text_lang: str = "zh"
    timeout_seconds: float = Field(default=180.0, ge=1.0, le=600.0)


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def _resolve_public_base_url(request: Request, service: StudioService) -> str:
    configured = str(service.db.get_app_settings().get("public_base_url") or "").strip().rstrip("/")
    if configured:
        return configured
    return str(request.base_url).rstrip("/")


def create_app(root_override: str | Path | None = None) -> FastAPI:
    """构建控制面 FastAPI 实例（支持测试环境注入独立目录）。"""
    paths = StudioPaths.from_env(root_override=root_override)
    db = Database(paths.db_path)
    secrets_store = SecretStore(paths.private_dir)
    auth = AuthManager(db, paths, secrets_store)
    storage_manager = StorageManager(db, paths, secrets_store)
    event_bus = EventBus()
    service = StudioService(
        paths=paths,
        db=db,
        secrets_store=secrets_store,
        auth=auth,
        storage_manager=storage_manager,
        event_bus=event_bus,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        stop_event = asyncio.Event()

        async def _maintenance_loop():
            while not stop_event.is_set():
                try:
                    await service.maintenance_tick()
                    await service.colab_idle_watchdog_tick()
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=10.0)
                except asyncio.TimeoutError:
                    continue

        async def _colab_runner_loop():
            while not stop_event.is_set():
                worked = False
                try:
                    worked = await service.process_one_colab_task()
                except Exception:
                    pass
                if not worked:
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=1.2)
                    except asyncio.TimeoutError:
                        continue

        task = asyncio.create_task(_maintenance_loop())
        colab_runner = asyncio.create_task(_colab_runner_loop())
        try:
            yield
        finally:
            stop_event.set()
            task.cancel()
            colab_runner.cancel()
            await asyncio.gather(task, colab_runner, return_exceptions=True)

    app = FastAPI(title="GPT-SoVITS Studio", version=__version__, lifespan=lifespan)
    app.state.service = service

    # 记录外部 API（/api/v1/* 与 /v1/*）审计日志
    @app.middleware("http")
    async def api_audit_middleware(request: Request, call_next):
        path = request.url.path
        track = path.startswith("/api/v1/") or path.startswith("/v1/")
        start = time.perf_counter()
        response = await call_next(request)
        if track:
            duration_ms = int((time.perf_counter() - start) * 1000)
            api_key_id = str(getattr(request.state, "api_key_id", "") or "")
            try:
                db.log_api_request(
                    api_key_id=api_key_id,
                    method=request.method,
                    path=path,
                    status_code=response.status_code,
                    duration_ms=duration_ms,
                )
            except Exception:
                pass
        return response

    # ---------------- 鉴权依赖 ----------------

    def require_admin(request: Request) -> dict[str, Any]:
        session_token = request.cookies.get(SESSION_COOKIE_NAME)
        if auth.verify_session(session_token):
            return {"role": "admin"}
        raise HTTPException(status_code=401, detail="请先登录管理员账号")

    def require_admin_or_api_key(
        request: Request,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        session_token = request.cookies.get(SESSION_COOKIE_NAME)
        if auth.verify_session(session_token):
            return {"role": "admin", "api_key_id": ""}
        bearer = _extract_bearer(authorization)
        key_info = auth.verify_api_key(bearer)
        if key_info:
            request.state.api_key_id = key_info["id"]
            return {"role": "api_key", "api_key_id": key_info["id"]}
        raise HTTPException(status_code=401, detail="未授权，请登录或提供有效 API Key")

    def require_worker(x_worker_token: str | None = Header(default=None)) -> str:
        if not auth.verify_worker_token(x_worker_token):
            raise HTTPException(status_code=401, detail="无效的 X-Worker-Token")
        return x_worker_token or ""

    # ---------------- 健康检查与认证 ----------------

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__, "service": "gpt-sovits-studio"}

    @app.get("/api/auth/status")
    def auth_status(request: Request):
        authenticated = auth.verify_session(request.cookies.get(SESSION_COOKIE_NAME))
        return {
            "authenticated": authenticated,
            "version": __version__,
            "has_initial_password_file": paths.admin_password_file.exists(),
        }

    @app.post("/api/auth/login")
    def login(body: LoginBody, request: Request, response: Response):
        if not auth.verify_admin_password(body.password):
            raise HTTPException(status_code=401, detail="管理员密码错误")
        token = auth.create_session(request.headers.get("user-agent", ""))
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            max_age=SESSION_TTL_DAYS * 86400,
            path="/",
        )
        return {"ok": True}

    @app.post("/api/auth/logout")
    def logout(request: Request, response: Response):
        auth.revoke_session(request.cookies.get(SESSION_COOKIE_NAME))
        response.delete_cookie(SESSION_COOKIE_NAME, path="/")
        return {"ok": True}

    @app.post("/api/auth/password")
    def change_password(
        body: ChangePasswordBody,
        request: Request,
        response: Response,
        _admin=Depends(require_admin),
    ):
        try:
            ok = auth.change_admin_password(body.current_password, body.new_password)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not ok:
            raise HTTPException(status_code=400, detail="当前管理员密码不正确")
        # 签发新会话避免当前浏览器立刻掉线
        new_token = auth.create_session(request.headers.get("user-agent", ""))
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=new_token,
            httponly=True,
            samesite="lax",
            max_age=SESSION_TTL_DAYS * 86400,
            path="/",
        )
        return {"ok": True}

    # ---------------- 实时 SSE 事件流 ----------------

    @app.get("/api/events")
    async def sse_events(_auth=Depends(require_admin_or_api_key)):
        return StreamingResponse(
            event_bus.subscribe_sse(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ---------------- 个人声音库 ----------------

    @app.get("/api/voices")
    def list_voices(
        q: str = Query(default=""),
        lang: str = Query(default=""),
        _auth=Depends(require_admin_or_api_key),
    ):
        return {"items": db.list_voices(query=q, lang=lang)}

    @app.post("/api/voices")
    async def create_voice(
        name: str = Form(...),
        prompt_text: str = Form(""),
        prompt_lang: str = Form("zh"),
        description: str = Form(""),
        tags: str = Form(""),
        default_text_lang: str = Form("zh"),
        default_speed: float = Form(1.0),
        gpt_weights_key: str = Form(""),
        sovits_weights_key: str = Form(""),
        denoise: bool = Form(False),
        ref_audio: UploadFile = File(...),
        _auth=Depends(require_admin_or_api_key),
    ):
        raw_audio = await ref_audio.read()
        tag_list = [t.strip() for t in tags.replace("，", ",").split(",") if t.strip()]
        try:
            voice = service.create_voice(
                name=name,
                prompt_text=prompt_text,
                prompt_lang=prompt_lang,
                audio_bytes=raw_audio,
                filename=ref_audio.filename or "ref.wav",
                description=description,
                tags=tag_list,
                default_text_lang=default_text_lang,
                default_speed=default_speed,
                gpt_weights_key=gpt_weights_key,
                sovits_weights_key=sovits_weights_key,
                denoise=denoise,
            )
            return voice
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/voices/{voice_id}/transcribe")
    async def transcribe_voice_ref(voice_id: str, _admin=Depends(require_admin)):
        try:
            return await service.auto_transcribe_voice(voice_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/voices/{voice_id}/train")
    async def train_voice_model(
        voice_id: str,
        model_version: str = Form("v2ProPlus"),
        sovits_epochs: int = Form(8),
        gpt_epochs: int = Form(15),
        denoise: bool = Form(True),
        train_audio: UploadFile | None = File(default=None),
        _admin=Depends(require_admin),
    ):
        extra_bytes = await train_audio.read() if train_audio is not None else None
        extra_name = train_audio.filename if train_audio and train_audio.filename else "train.wav"
        try:
            return await service.start_voice_training(
                voice_id=voice_id,
                extra_audio_bytes=extra_bytes,
                extra_audio_filename=extra_name,
                model_version=model_version,
                sovits_epochs=sovits_epochs,
                gpt_epochs=gpt_epochs,
                denoise=denoise,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/training-jobs")
    def list_training_jobs(
        voice_id: str = Query(default=""),
        limit: int = Query(default=30, ge=1, le=100),
        _admin=Depends(require_admin),
    ):
        return {"items": db.list_training_jobs(voice_id=voice_id, limit=limit)}

    @app.get("/api/training-jobs/{job_id}")
    def get_training_job(job_id: str, _admin=Depends(require_admin)):
        job = db.get_training_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="微调训练任务不存在")
        return job

    @app.get("/api/voices/{voice_id}")
    def get_voice(voice_id: str, _auth=Depends(require_admin_or_api_key)):
        voice = db.get_voice(voice_id)
        if not voice:
            raise HTTPException(status_code=404, detail="声音配置不存在")
        return voice

    @app.patch("/api/voices/{voice_id}")
    def update_voice(voice_id: str, body: UpdateVoiceBody, _auth=Depends(require_admin_or_api_key)):
        updated = db.update_voice(voice_id, body.model_dump(exclude_none=True))
        if not updated:
            raise HTTPException(status_code=404, detail="声音配置不存在")
        return updated

    @app.delete("/api/voices/{voice_id}")
    def delete_voice(voice_id: str, _auth=Depends(require_admin_or_api_key)):
        deleted = service.delete_voice(voice_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="声音配置不存在")
        return {"ok": True, "id": voice_id}

    @app.get("/api/voices/{voice_id}/ref-audio")
    def get_voice_ref_audio(voice_id: str, _auth=Depends(require_admin_or_api_key)):
        voice = db.get_voice(voice_id)
        if not voice:
            raise HTTPException(status_code=404, detail="声音配置不存在")
        try:
            data = storage_manager.get_backend().get_bytes(voice["ref_audio_key"])
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="参考音频文件不存在") from exc
        media_type = mimetypes.guess_type(voice["ref_audio_key"])[0] or "audio/wav"
        return Response(
            content=data,
            media_type=media_type,
            headers={
                "Accept-Ranges": "bytes",
                "Cache-Control": "private, max-age=300",
            },
        )

    # ---------------- 任务队列与历史 ----------------

    @app.get("/api/tasks")
    def list_tasks(
        status: str = Query(default=""),
        voice_id: str = Query(default=""),
        project: str | None = Query(default=None),
        favorite: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        _auth=Depends(require_admin_or_api_key),
    ):
        return {
            "items": db.list_tasks(
                status=status,
                voice_id=voice_id,
                project_name=project,
                favorite_only=favorite,
                limit=limit,
                offset=offset,
            ),
            "active_count": db.count_active_tasks(),
        }

    @app.post("/api/tasks")
    async def create_task_form(
        text: str = Form(...),
        text_lang: str = Form("zh"),
        voice_id: str = Form(""),
        prompt_text: str = Form(""),
        prompt_lang: str = Form("zh"),
        speed_factor: float = Form(1.0),
        top_k: int = Form(15),
        top_p: float = Form(1.0),
        temperature: float = Form(1.0),
        repetition_penalty: float = Form(1.35),
        sample_steps: int = Form(16),
        auto_clean_text: bool = Form(True),
        denoise: bool = Form(False),
        text_split_method: str = Form("cut5"),
        batch_size: int = Form(1),
        seed: int = Form(-1),
        gpt_weights_key: str = Form(""),
        sovits_weights_key: str = Form(""),
        project_name: str = Form(""),
        save_as_voice_name: str = Form(""),
        ref_audio: UploadFile | None = File(default=None),
        _auth=Depends(require_admin_or_api_key),
    ):
        temp_bytes = await ref_audio.read() if ref_audio is not None else None
        temp_name = ref_audio.filename if ref_audio and ref_audio.filename else "ref.wav"
        try:
            return await service.submit_tts_task(
                text=text,
                text_lang=text_lang,
                voice_id=voice_id.strip(),
                temp_ref_audio_bytes=temp_bytes,
                temp_ref_audio_filename=temp_name,
                prompt_text=prompt_text,
                prompt_lang=prompt_lang,
                speed_factor=speed_factor,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                sample_steps=sample_steps,
                auto_clean_text=auto_clean_text,
                denoise=denoise,
                text_split_method=text_split_method,
                batch_size=batch_size,
                seed=seed,
                gpt_weights_key=gpt_weights_key,
                sovits_weights_key=sovits_weights_key,
                project_name=project_name,
                source="web",
                save_as_voice_name=save_as_voice_name,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/tasks/batch")
    async def create_batch_tasks(body: BatchTasksBody, _auth=Depends(require_admin_or_api_key)):
        cleaned_lines = [line.strip() for line in body.lines if line and line.strip()]
        if not cleaned_lines:
            raise HTTPException(status_code=400, detail="请至少提供一条非空台词文本")
        created: list[dict[str, Any]] = []
        for idx, line in enumerate(cleaned_lines):
            item_seed = body.seed if body.seed < 0 else body.seed + idx
            try:
                task = await service.submit_tts_task(
                    text=line,
                    text_lang=body.text_lang,
                    voice_id=body.voice_id.strip(),
                    speed_factor=body.speed_factor,
                    top_k=body.top_k,
                    top_p=body.top_p,
                    temperature=body.temperature,
                    repetition_penalty=body.repetition_penalty,
                    sample_steps=body.sample_steps,
                    auto_clean_text=body.auto_clean_text,
                    text_split_method=body.text_split_method,
                    seed=item_seed,
                    gpt_weights_key=body.gpt_weights_key,
                    sovits_weights_key=body.sovits_weights_key,
                    project_name=body.project_name,
                    source="web",
                )
                created.append(task)
            except LookupError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, "count": len(created), "items": created}

    @app.post("/api/tasks/batch-zip")
    def download_tasks_zip(body: BatchZipBody, _auth=Depends(require_admin_or_api_key)):
        try:
            zip_bytes = service.build_tasks_zip(body.task_ids)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="gpt-sovits-studio-batch.zip"'},
        )

    @app.patch("/api/tasks/{task_id}")
    def patch_task_meta(task_id: str, body: UpdateTaskMetaBody, _auth=Depends(require_admin_or_api_key)):
        updated = db.update_task_meta(
            task_id,
            is_favorite=body.is_favorite,
            project_name=body.project_name,
        )
        if not updated:
            raise HTTPException(status_code=404, detail="任务不存在")
        event_bus.publish("task_updated", updated)
        return updated

    @app.get("/api/texts/history")
    def list_text_history(limit: int = Query(default=20, ge=1, le=50), _auth=Depends(require_admin_or_api_key)):
        return {"items": db.list_recent_texts(limit=limit)}

    # ---------------- 项目归档与参数预设 ----------------

    @app.get("/api/projects")
    def list_projects(_auth=Depends(require_admin_or_api_key)):
        return db.list_projects()

    @app.post("/api/projects")
    def create_project(body: CreateProjectBody, _auth=Depends(require_admin_or_api_key)):
        try:
            return db.create_project(body.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/projects/{project_id}")
    def delete_project(project_id: str, _auth=Depends(require_admin_or_api_key)):
        if not db.delete_project(project_id):
            raise HTTPException(status_code=404, detail="项目不存在")
        return {"ok": True}

    @app.get("/api/presets")
    def list_presets(_auth=Depends(require_admin_or_api_key)):
        return {"items": db.list_presets()}

    @app.post("/api/presets")
    def save_preset(body: SavePresetBody, _auth=Depends(require_admin_or_api_key)):
        try:
            return db.save_preset(body.name, body.params)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/presets/{preset_id}")
    def delete_preset(preset_id: str, _auth=Depends(require_admin_or_api_key)):
        if not db.delete_preset(preset_id):
            raise HTTPException(status_code=404, detail="预设不存在")
        return {"ok": True}

    @app.post("/api/storage/prune-local")
    def prune_local_storage(_admin=Depends(require_admin)):
        return service.prune_local_archived_outputs()

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: str, _auth=Depends(require_admin_or_api_key)):
        task = db.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")
        return task

    @app.post("/api/tasks/{task_id}/retry")
    async def retry_task(task_id: str, _auth=Depends(require_admin_or_api_key)):
        retried = db.retry_task(task_id)
        if not retried:
            raise HTTPException(status_code=404, detail="任务不存在")
        event_bus.publish("task_updated", retried)
        settings = db.get_app_settings()
        if not db.list_online_workers() and settings.get("compute", {}).get("auto_start_gpu", True):
            started = await service.start_compute(triggered_by="auto_retry")
            if started.get("state") in ("starting", "running"):
                updated = db.update_task_status_to_starting(retried["id"])
                if updated:
                    retried = updated
                    event_bus.publish("task_updated", retried)
        return retried

    @app.post("/api/tasks/{task_id}/cancel")
    def cancel_task(task_id: str, _auth=Depends(require_admin_or_api_key)):
        cancelled = db.cancel_task(task_id)
        if not cancelled:
            raise HTTPException(status_code=400, detail="任务不存在或已处于终态")
        event_bus.publish("task_updated", cancelled)
        return cancelled

    @app.delete("/api/tasks/{task_id}")
    def delete_task(task_id: str, _auth=Depends(require_admin_or_api_key)):
        deleted = db.delete_task(task_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="任务不存在")
        if deleted.get("output_audio_key"):
            try:
                storage_manager.get_backend().delete(deleted["output_audio_key"])
            except Exception:
                pass
        return {"ok": True, "id": task_id}

    @app.get("/api/tasks/{task_id}/audio")
    def download_task_audio(
        task_id: str,
        download: bool = Query(default=False),
        _auth=Depends(require_admin_or_api_key),
    ):
        task = db.get_task(task_id)
        if not task or not task.get("output_audio_key"):
            raise HTTPException(status_code=404, detail="音频尚未生成或不存在")
        try:
            data = storage_manager.get_backend().get_bytes(task["output_audio_key"])
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="云端存储中未找到该音频文件") from exc
        disposition = f'attachment; filename="{task_id}.wav"' if download else f'inline; filename="{task_id}.wav"'
        return Response(
            content=data,
            media_type="audio/wav",
            headers={
                "Content-Disposition": disposition,
                "Accept-Ranges": "bytes",
                "Cache-Control": "private, max-age=600",
            },
        )

    # ---------------- 算力控制与模型存储 ----------------

    @app.get("/api/compute/status")
    def compute_status(refresh: bool = Query(default=False), _auth=Depends(require_admin_or_api_key)):
        return service.get_compute_overview(refresh_remote=refresh)

    @app.post("/api/compute/start")
    async def compute_start(_admin=Depends(require_admin)):
        res = await service.start_compute(triggered_by="manual")
        return {"ok": res.get("state") != "unknown", "compute": res}

    @app.post("/api/compute/stop")
    async def compute_stop(_admin=Depends(require_admin)):
        res = await service.stop_compute(reason="manual")
        return {"ok": res.get("state") != "unknown", "compute": res}

    @app.patch("/api/compute/mode")
    def compute_mode(body: ComputeModeBody, _admin=Depends(require_admin)):
        patch: dict[str, Any] = {"runtime_mode": body.runtime_mode}
        if body.idle_timeout_minutes is not None:
            patch["idle_timeout_minutes"] = body.idle_timeout_minutes
        if body.auto_start_gpu is not None:
            patch["auto_start_gpu"] = body.auto_start_gpu
        db.update_app_settings({"compute": patch})
        overview = service.get_compute_overview(refresh_remote=False)
        event_bus.publish("compute_updated", overview)
        return overview

    @app.post("/api/compute/test")
    def compute_test(_admin=Depends(require_admin)):
        provider = service._get_provider()
        return provider.test_connection()

    @app.get("/api/models")
    def list_models(_auth=Depends(require_admin_or_api_key)):
        return {
            "backend": db.get_app_settings().get("storage", {}).get("backend", "local"),
            "items": storage_manager.get_cached_models(),
        }

    @app.post("/api/models/scan")
    def scan_models(_auth=Depends(require_admin_or_api_key)):
        try:
            items = storage_manager.scan_models()
            return {
                "ok": True,
                "backend": db.get_app_settings().get("storage", {}).get("backend", "local"),
                "items": items,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"扫描模型目录失败: {exc}") from exc

    @app.post("/api/storage/test")
    def test_storage(_admin=Depends(require_admin)):
        try:
            return storage_manager.get_backend().test_connection()
        except Exception as exc:
            return {"ok": False, "detail": str(exc)}

    # ---------------- 统一多槽位 Google Colab & Drive OAuth 路由 ----------------

    @app.get("/api/oauth/status")
    def unified_oauth_status(request: Request, _admin=Depends(require_admin)):
        return service.oauth.all_status(base_url=_resolve_public_base_url(request, service))

    @app.post("/api/oauth/colab/accounts")
    def create_colab_account(body: ColabAccountCreateBody, _admin=Depends(require_admin)):
        try:
            return service.oauth.create_colab_account(account_id=body.account_id, label=body.label)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/oauth/colab/accounts/{account_id}")
    def delete_colab_account(account_id: str, _admin=Depends(require_admin)):
        try:
            return service.oauth.delete_colab_account(account_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/oauth/colab/active")
    def set_active_colab_account(body: ColabActiveAccountBody, _admin=Depends(require_admin)):
        if service.colab.handle.get("state") not in (None, "off", "error", "disconnected"):
            raise HTTPException(status_code=409, detail="请先关闭当前运行中的 Colab 机器再切换算力账号")
        try:
            res = service.oauth.set_active_colab_account(body.account_id)
            event_bus.publish("colab_updated", service.colab.public_snapshot())
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/oauth/{purpose}/start")
    def unified_oauth_start(purpose: str, body: OAuthStartBody, request: Request, _admin=Depends(require_admin)):
        cb = f"{_resolve_public_base_url(request, service)}/api/oauth/{purpose}/callback"
        try:
            return service.oauth.start_pkce(purpose, body.model_dump(), callback_url=cb)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/oauth/{purpose}/exchange")
    async def unified_oauth_exchange(purpose: str, body: OAuthExchangeBody, _admin=Depends(require_admin)):
        try:
            return await service.oauth.exchange(
                purpose,
                code_or_url=body.code_or_url,
                flow_id=body.flow_id,
                state=body.state,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/oauth/{purpose}/callback")
    async def unified_oauth_callback(purpose: str, code: str = "", state: str = "", error: str = ""):
        if error:
            return HTMLResponse(f"<h3>Google 授权已取消</h3><p>{html.escape(error)}</p>", status_code=400)
        try:
            res = await service.oauth.exchange(purpose, code_or_url=code, state=state)
            email = html.escape(res.get("account_email") or "已授权")
            return HTMLResponse(
                "<!doctype html><html><body style='font-family:sans-serif;padding:24px'>"
                f"<h3>{html.escape(purpose.upper())} 授权成功（{email}）</h3>"
                "<p>可以关闭此窗口返回 GPT-SoVITS Studio。</p>"
                "<script>if(window.opener){window.opener.postMessage({type:'gsv-oauth-done',purpose:"
                + json.dumps(purpose)
                + "}, window.location.origin);}</script></body></html>"
            )
        except Exception as exc:
            return HTMLResponse(f"<h3>授权失败</h3><p>{html.escape(str(exc))}</p>", status_code=400)

    @app.post("/api/oauth/{purpose}/import")
    async def unified_oauth_import(purpose: str, body: OAuthImportBody, _admin=Depends(require_admin)):
        try:
            return await service.oauth.import_credentials(
                purpose,
                credentials=body.credentials,
                account_id=body.account_id,
                label=body.label,
                verify=body.verify,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/oauth/{purpose}/test")
    async def unified_oauth_test(purpose: str, account_id: str | None = Query(default=None), _admin=Depends(require_admin)):
        try:
            return await service.oauth.test_connection(purpose, account_id=account_id)
        except Exception as exc:
            return {"ok": False, "purpose": purpose, "detail": str(exc)}

    @app.delete("/api/oauth/{purpose}")
    def unified_oauth_disconnect(purpose: str, account_id: str | None = Query(default=None), _admin=Depends(require_admin)):
        try:
            return service.oauth.disconnect(purpose, account_id=account_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------- Google Colab 机器与额度控制路由 ----------------

    @app.get("/api/colab/status")
    async def colab_status(refresh: bool = Query(default=False), _auth=Depends(require_admin_or_api_key)):
        return await service.colab.status(refresh_quota=refresh)

    @app.get("/api/colab/gpus")
    async def colab_gpus(account_id: str | None = Query(default=None), _auth=Depends(require_admin_or_api_key)):
        try:
            return await service.colab.gpus(account_id=account_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/colab/start")
    async def colab_start(body: ColabStartBody, _admin=Depends(require_admin)):
        try:
            snap = service.colab.reserve_start(
                gpu=body.gpu,
                mode=body.mode,
                account_id=body.account_id,
                gpu_strategy=body.gpu_strategy,
                fallback_gpus=body.fallback_gpus,
                min_vram_gb=body.min_vram_gb,
                auto_retry=body.auto_retry,
                max_retries=body.max_retries,
                retry_interval=body.retry_interval,
            )
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        event_bus.publish("colab_updated", snap)

        async def _bg_start():
            try:
                await service.colab.start(
                    gpu=body.gpu,
                    mode=body.mode,
                    reserved=True,
                    account_id=body.account_id,
                    gpu_strategy=body.gpu_strategy,
                    fallback_gpus=body.fallback_gpus,
                    min_vram_gb=body.min_vram_gb,
                    auto_retry=body.auto_retry,
                    max_retries=body.max_retries,
                    retry_interval=body.retry_interval,
                )
            except Exception:
                pass

        asyncio.create_task(_bg_start())
        return snap

    @app.post("/api/colab/stop")
    async def colab_stop(_admin=Depends(require_admin)):
        return await service.colab.stop(reason="手动关闭机器", trigger="manual")

    @app.post("/api/colab/reset")
    async def colab_reset(_admin=Depends(require_admin)):
        return await service.colab.reset()

    @app.post("/api/colab/restart")
    async def colab_restart(_admin=Depends(require_admin)):
        try:
            snap = service.colab.reserve_restart()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        event_bus.publish("colab_updated", snap)

        async def _bg_restart():
            try:
                await service.colab.restart_sovits(reserved=True)
            except Exception:
                pass

        asyncio.create_task(_bg_restart())
        return snap

    @app.post("/api/colab/model-version")
    async def colab_switch_model_version(body: ColabModelVersionBody, _admin=Depends(require_admin)):
        db.update_app_settings({"inference": {"model_version": body.model_version}})
        reloading = False
        if body.reload_if_running and service.colab.handle.get("endpoint") and service.colab.handle.get("state") in ("ready", "error"):
            try:
                snap = service.colab.reserve_restart()
                event_bus.publish("colab_updated", snap)
                reloading = True

                async def _bg_switch():
                    try:
                        await service.colab.restart_sovits(reserved=True, model_version=body.model_version)
                    except Exception:
                        pass

                asyncio.create_task(_bg_switch())
            except Exception:
                pass
        else:
            event_bus.publish("colab_updated", service.colab.public_snapshot())
        return {
            "ok": True,
            "model_version": body.model_version,
            "reloading": reloading,
            "colab": service.colab.public_snapshot(),
        }

    # ---------------- 设置、API Key 与审计日志 ----------------

    @app.get("/api/settings")
    def get_settings(_admin=Depends(require_admin)):
        return service.get_sanitized_settings()

    @app.patch("/api/settings")
    def patch_settings(payload: dict[str, Any], _admin=Depends(require_admin)):
        return service.update_settings(payload)

    @app.get("/api/api-keys")
    def list_api_keys(_admin=Depends(require_admin)):
        return {"items": auth.list_api_keys()}

    @app.post("/api/api-keys")
    def create_api_key(body: CreateApiKeyBody, _admin=Depends(require_admin)):
        return auth.create_api_key(body.name)

    @app.delete("/api/api-keys/{key_id}")
    def revoke_api_key(key_id: str, _admin=Depends(require_admin)):
        if not auth.revoke_api_key(key_id):
            raise HTTPException(status_code=404, detail="API Key 不存在")
        return {"ok": True}

    @app.get("/api/request-logs")
    def list_request_logs(limit: int = Query(default=50, ge=1, le=200), _admin=Depends(require_admin)):
        return {"items": db.list_request_logs(limit=limit)}

    @app.get("/api/worker-token")
    def get_worker_token(_admin=Depends(require_admin)):
        return {"worker_token": auth.get_worker_token()}

    @app.post("/api/worker-token/rotate")
    def rotate_worker_token(_admin=Depends(require_admin)):
        return {"worker_token": auth.rotate_worker_token()}

    # ---------------- Worker 内部 Pull 协议 ----------------

    @app.post("/api/worker/register")
    def worker_register(body: WorkerRegisterBody, _tok=Depends(require_worker)):
        worker = db.upsert_worker(body.model_dump())
        event_bus.publish("compute_updated", service.get_compute_overview(refresh_remote=False))
        return {"ok": True, "worker": worker}

    @app.post("/api/worker/heartbeat")
    def worker_heartbeat(body: WorkerHeartbeatBody, _tok=Depends(require_worker)):
        patch = {
            "id": body.worker_id,
            "status": body.status,
            "active_tasks": body.active_tasks,
        }
        if body.gpu_name is not None:
            patch["gpu_name"] = body.gpu_name
        if body.vram_total_mb is not None:
            patch["vram_total_mb"] = body.vram_total_mb
        if body.vram_free_mb is not None:
            patch["vram_free_mb"] = body.vram_free_mb
        if body.loaded_gpt is not None:
            patch["loaded_gpt"] = body.loaded_gpt
        if body.loaded_sovits is not None:
            patch["loaded_sovits"] = body.loaded_sovits

        worker = db.upsert_worker(patch)
        lease_seconds = int(db.get_app_settings().get("inference", {}).get("task_lease_seconds", 90))
        renewed = [
            tid for tid in body.active_task_ids if db.renew_task_lease(tid, body.worker_id, lease_seconds)
        ]
        if renewed:
            db.touch_worker_activity(body.worker_id)
        return {"ok": True, "worker": worker, "renewed_tasks": renewed}

    @app.post("/api/worker/poll")
    def worker_poll(body: WorkerPollBody, request: Request, _tok=Depends(require_worker)):
        base_url = _resolve_public_base_url(request, service)
        try:
            job = service.poll_task_for_worker(body.worker_id, base_url=base_url)
            return {"job": job}
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/worker/tasks/{task_id}/complete")
    def worker_complete(task_id: str, body: WorkerCompleteBody, _tok=Depends(require_worker)):
        try:
            completed = service.finalize_worker_task_success(
                task_id=task_id,
                worker_id=body.worker_id,
                output_audio_key=body.output_audio_key,
                output_duration=body.output_duration,
                output_size=body.output_size,
            )
            return {"ok": True, "task": completed}
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/worker/tasks/{task_id}/fail")
    def worker_fail(task_id: str, body: WorkerFailBody, _tok=Depends(require_worker)):
        try:
            updated = service.finalize_worker_task_failure(
                task_id=task_id,
                worker_id=body.worker_id,
                error_message=body.error_message,
                retryable=body.retryable,
            )
            return {"ok": True, "task": updated}
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/worker/artifacts/{token}")
    def worker_download_artifact(token: str):
        info = service.consume_artifact_token(token, expected_mode="read")
        if not info:
            raise HTTPException(status_code=401, detail="无效或已过期的下载令牌")
        try:
            data = storage_manager.get_backend().get_bytes(info.key)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="目标文件不存在") from exc
        return Response(content=data, media_type=info.content_type)

    @app.put("/api/worker/artifacts/{token}")
    async def worker_upload_artifact(token: str, request: Request):
        info = service.consume_artifact_token(token, expected_mode="write")
        if not info:
            raise HTTPException(status_code=401, detail="无效或已过期的上传令牌")
        data = await request.body()
        if not data:
            raise HTTPException(status_code=400, detail="上传内容不能为空")
        obj = storage_manager.get_backend().put_bytes(info.key, data, content_type=info.content_type)
        duration = parse_wav_duration(data) if info.content_type == "audio/wav" else 0.0
        return {"ok": True, "key": obj.key, "size": obj.size, "duration": duration}

    # ---------------- 外部原生 API (/api/v1/*) ----------------

    @app.get("/api/v1/voices")
    def external_list_voices(_auth=Depends(require_admin_or_api_key)):
        return {"items": db.list_voices()}

    @app.post("/api/v1/tts")
    async def external_tts(body: ExternalTtsBody, _auth=Depends(require_admin_or_api_key)):
        temp_bytes: bytes | None = None
        if body.ref_audio_base64:
            try:
                temp_bytes = base64.b64decode(body.ref_audio_base64)
            except Exception as exc:
                raise HTTPException(status_code=400, detail="ref_audio_base64 解码失败") from exc
        try:
            task = await service.submit_tts_task(
                text=body.text,
                text_lang=body.text_lang,
                voice_id=body.voice_id.strip(),
                temp_ref_audio_bytes=temp_bytes,
                temp_ref_audio_filename=body.ref_audio_filename,
                prompt_text=body.prompt_text,
                prompt_lang=body.prompt_lang,
                speed_factor=body.speed_factor,
                top_k=body.top_k,
                top_p=body.top_p,
                temperature=body.temperature,
                repetition_penalty=body.repetition_penalty,
                sample_steps=body.sample_steps,
                auto_clean_text=body.auto_clean_text,
                text_split_method=body.text_split_method,
                batch_size=body.batch_size,
                seed=body.seed,
                gpt_weights_key=body.gpt_weights_key,
                sovits_weights_key=body.sovits_weights_key,
                source="api",
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not body.wait:
            return {
                "task_id": task["id"],
                "status": task["status"],
                "audio_url": f"/api/v1/tasks/{task['id']}/audio",
            }

        try:
            finished = await service.wait_for_task(task["id"], timeout_seconds=body.timeout_seconds)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc

        if finished["status"] != "succeeded":
            raise HTTPException(
                status_code=502,
                detail=finished.get("error_message") or f"任务失败（状态: {finished['status']}）",
            )
        return {
            "task_id": finished["id"],
            "status": finished["status"],
            "output_duration": finished["output_duration"],
            "output_size": finished["output_size"],
            "audio_url": f"/api/v1/tasks/{finished['id']}/audio",
        }

    @app.get("/api/v1/tasks/{task_id}")
    def external_get_task(task_id: str, _auth=Depends(require_admin_or_api_key)):
        task = db.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")
        return task

    @app.get("/api/v1/tasks/{task_id}/audio")
    def external_download_audio(task_id: str, _auth=Depends(require_admin_or_api_key)):
        return download_task_audio(task_id=task_id, download=True, _auth=_auth)

    # ---------------- OpenAI TTS 兼容接口 (/v1/audio/speech) ----------------

    @app.post("/v1/audio/speech")
    async def openai_audio_speech(body: OpenAISpeechBody, _auth=Depends(require_admin_or_api_key)):
        voice_identifier = body.voice.strip()
        voice: dict[str, Any] | None = None
        if voice_identifier and voice_identifier.lower() not in ("default", "alloy", "echo", "nova"):
            voice = db.find_voice_by_id_or_name(voice_identifier)
        if voice is None:
            voices = db.list_voices()
            if not voices:
                raise HTTPException(status_code=400, detail="声音库为空，请先在工作台添加至少一个声音配置")
            if voice_identifier and voice_identifier.lower() not in ("default", "alloy", "echo", "nova"):
                raise HTTPException(status_code=404, detail=f"未找到指定声音: {voice_identifier}")
            voice = voices[0]

        task = await service.submit_tts_task(
            text=body.input,
            text_lang=body.text_lang or voice.get("default_text_lang", "zh"),
            voice_id=voice["id"],
            speed_factor=body.speed,
            source="openai",
        )
        try:
            finished = await service.wait_for_task(task["id"], timeout_seconds=body.timeout_seconds)
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc

        if finished["status"] != "succeeded":
            raise HTTPException(
                status_code=502,
                detail=finished.get("error_message") or "语音合成失败",
            )
        wav_bytes = storage_manager.get_backend().get_bytes(finished["output_audio_key"])
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": f'inline; filename="{finished["id"]}.wav"',
                "X-Task-Id": finished["id"],
            },
        )

    # ---------------- 静态托管前端工作台 ----------------

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path.startswith("v1/"):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        dist = paths.web_dist_dir
        if dist.is_dir():
            if full_path:
                candidate = (dist / full_path).resolve()
                if dist in candidate.parents and candidate.is_file():
                    return FileResponse(candidate)
            index_file = dist / "index.html"
            if index_file.is_file():
                return FileResponse(index_file)
        return HTMLResponse(
            "<!doctype html><html><body style='font-family:sans-serif;padding:32px'>"
            "<h2>GPT-SoVITS Studio 控制面运行中</h2>"
            "<p>前端尚未构建，请运行 <code>cd web && npm install && npm run build</code>。</p>"
            "</body></html>"
        )

    return app


app = create_app()
