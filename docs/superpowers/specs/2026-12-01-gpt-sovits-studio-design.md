# GPT-SoVITS Studio 第一阶段架构与详细设计规格

> 版本基线：`v1.0.0`（第一阶段：声音克隆、TTS 推理、个人声音库、云端存储与按需 GPU 调度）
> 参考架构：`TizenryA/drawing-studio-release`（VPS 控制面 + 按需算力 + 外部持久化存储解耦）
> 底层引擎：`bilibili/GPT-SoVITS`（`api_v2.py`）

---

## 1. 目标与核心约束

1. **三层彻底解耦**：
   - **VPS 控制面**：常驻轻量化单容器（`FastAPI + SQLite WAL + React/Vite`），离线态仍可管理声音库、浏览历史音频、调整配置、查看日志与管理 API Key。
   - **按需 GPU 算力（Worker）**：基于官方 GPT-SoVITS 镜像叠加轻量 `Pull Agent`，无需暴露公网入站端口；由控制面 `ComputeProvider` 按需开机并在空闲超时后自动释放。
   - **持久化外部存储（Storage）**：支持 **Google Drive（OAuth2 PKCE + 目录同步）**、**S3 兼容存储（Cloudflare R2 / AWS S3 / 阿里云 OSS / MinIO）** 与 **VPS 本地卷兜底** 三后端热切换。
2. **8GB 显存优先**：
   - 自动探测 GPU 型号与显存容量；在 6–10GB 显存环境默认开启 `FP16 (is_half=true)`、限制并发 `max_concurrency=1`、`batch_size=1` 并智能切分长文本，推理或切换模型后释放无用显存缓存。
   - 不绑定固定 GPU 型号或单一云厂商。
3. **可靠恢复与安全隔离**：
   - SQLite WAL + 任务快照 + 租约（Lease）心跳机制，控制面重启或 GPU 抢占断线后任务可自动恢复重排或一键手动重试。
   - 管理员登录（`scrypt` + 30 天 `HttpOnly` Cookie）、可吊销 `gsv-...` API Key、独立 `X-Worker-Token` 三权分立；所有第三方凭据以 `0600` 权限落盘且接口统一脱敏。
4. **第二阶段平滑演进**：
   - 存储目录预留 `models/` 与 `datasets/`，数据表 `voices` 预留自定义 `gpt_weights_key` / `sovits_weights_key`，Worker 任务分发预留 `task_type`（第一阶段为 `tts`，第二阶段扩展 `train`）。

---

## 2. 系统架构与数据流

```text
+-------------------------------------------------------------------+
|  Browser (PC / 手机) 或 外部 Agent / 机器人                        |
|  - Web 工作台 (React/Vite) + SSE /api/events                      |
|  - 原生 REST (/api/v1/tts) + OpenAI 兼容 (/v1/audio/speech)        |
+-------------------------------+-----------------------------------+
                                | HTTPS
                                v
+-------------------------------------------------------------------+
|  VPS 控制面 (单容器: FastAPI + SQLite WAL + 静态前端)               |
|  ├── Auth (Admin Session / API Key gsv-... / Worker Token)        |
|  ├── Voices & Tasks (入队快照 / 90s Lease 租约 / 自动重排)         |
|  ├── ComputeProvider (RunPod / AutoDL / Webhook-Manual)           |
|  ├── Idle Watchdog (锚定 ready_at / last_activity_at 防误关机)     |
|  └── StorageBackend (Google Drive OAuth / S3-R2-OSS / Local)      |
+---------------+-----------------------------------+---------------+
                | HTTPS Pull (心跳 / 领任务 / 签发短时读写通道)       | OAuth / S3 API
                v                                                   v
+---------------------------------------+         +----------------------------------+
|  GPU Worker (任意 8GB+ NVIDIA GPU)    |         |  持久化云端存储                   |
|  ├── gpu_profile.py (显存探测 & FP16)  |  S3预签名|  ├── voices/{id}/ref.wav         |
|  ├── worker/agent.py (心跳/领任务/缓存)| <-----> |  ├── models/{name}.{ckpt,pth}    |
|  └── GPT-SoVITS api_v2.py (127.0.0.1) | (Drive经 |  ├── outputs/{YYYY-MM}/{id}.wav  |
+---------------------------------------+ VPS流式) |  └── datasets/ (第二阶段预留)     |
                                                  +----------------------------------+
```

### 安全传输通道设计
- **S3 兼容存储**：控制面签发短时预签名 GET/PUT URL（默认 15 分钟有效）随任务下发，Worker 直接与对象存储交换参考音频、权重和生成的 WAV，不消耗 VPS 带宽。
- **Google Drive / 本地卷**：Google Drive OAuth `refresh_token` 严格保留在 VPS `config/private/drive.json`（`0600`），绝不下发给云端 GPU；控制面签发一次性短时传输 Token，Worker 通过 `/api/worker/artifacts/{token}` 流式下载参考音频/权重与上传生成 WAV，控制面同步落盘到 Google Drive（或本地卷）。

---

## 3. 核心数据模型（SQLite WAL）

数据库路径：`${STUDIO_DATA_DIR}/studio.db`，启用 `PRAGMA journal_mode=WAL`、`PRAGMA foreign_keys=ON`、`PRAGMA busy_timeout=5000`。

1. **`settings(key TEXT PRIMARY KEY, value_json TEXT, updated_at TEXT)`**
   - 存放非敏感配置（当前存储类型、Drive 根目录 ID/名称、S3 公开配置、算力 Provider 类型及非敏感 ID、运行模式 `temporary|persistent`、空闲释放分钟数 `idle_timeout_minutes`、默认推理参数）。
   - 敏感凭据统一存于 `${STUDIO_CONFIG_DIR}/private/`（权限 `0700` 目录 + `0600` 文件）：`secrets.json`、`drive.json`。
2. **`admin_sessions(token_hash TEXT PRIMARY KEY, created_at TEXT, expires_at TEXT, user_agent TEXT)`**
3. **`api_keys(id TEXT PRIMARY KEY, name TEXT, key_prefix TEXT, key_hash TEXT UNIQUE, revoked INTEGER DEFAULT 0, call_count INTEGER DEFAULT 0, last_used_at TEXT, created_at TEXT)`**
4. **`voices(...)`**
   - `id TEXT PRIMARY KEY`, `name TEXT NOT NULL`, `description TEXT`, `tags_json TEXT`
   - `ref_audio_key TEXT NOT NULL`, `ref_audio_filename TEXT`, `ref_audio_duration REAL`, `ref_audio_size INTEGER`
   - `prompt_text TEXT NOT NULL`, `prompt_lang TEXT NOT NULL`（`zh|en|ja|yue|ko|auto`）
   - `default_text_lang TEXT DEFAULT 'zh'`, `default_speed REAL DEFAULT 1.0`, `default_params_json TEXT`
   - `gpt_weights_key TEXT`, `sovits_weights_key TEXT`（可选，对应存储 `models/` 下权重路径）
   - `created_at TEXT`, `updated_at TEXT`
5. **`tasks(...)`**
   - `id TEXT PRIMARY KEY`, `task_type TEXT DEFAULT 'tts'`, `status TEXT NOT NULL`（`queued|starting_gpu|running|succeeded|failed|cancelled`）
   - `voice_id TEXT`, `voice_name TEXT`, `text TEXT NOT NULL`, `text_lang TEXT NOT NULL`
   - `snapshot_json TEXT NOT NULL`（冻结入队时的完整推理参数、参考音频 Key、权重 Key）
   - `worker_id TEXT`, `gpu_name TEXT`, `lease_expires_at TEXT`
   - `retry_count INTEGER DEFAULT 0`, `max_retries INTEGER DEFAULT 2`
   - `output_audio_key TEXT`, `output_duration REAL`, `output_size INTEGER`
   - `error_message TEXT`, `source TEXT DEFAULT 'web'`（`web|api|openai`）
   - `created_at TEXT`, `started_at TEXT`, `finished_at TEXT`, `updated_at TEXT`
6. **`workers(...)`**
   - `id TEXT PRIMARY KEY`, `name TEXT`, `provider TEXT`, `instance_id TEXT`
   - `status TEXT`（`online|busy|offline`）, `gpu_name TEXT`, `vram_total_mb INTEGER`, `vram_free_mb INTEGER`
   - `fp16_enabled INTEGER`, `max_concurrency INTEGER`, `active_tasks INTEGER`, `loaded_gpt TEXT`, `loaded_sovits TEXT`
   - `ready_at TEXT`, `last_heartbeat_at TEXT`, `last_activity_at TEXT`, `created_at TEXT`
7. **`request_logs(...)`**
   - `id TEXT PRIMARY KEY`, `api_key_id TEXT`, `method TEXT`, `path TEXT`, `status_code INTEGER`, `duration_ms INTEGER`, `created_at TEXT`

---

## 4. 关键机制规格

### 4.1 8GB 显存自适应规则（`worker/gpu_profile.py`）
- 优先通过 `torch.cuda.get_device_properties` 探测，不可用时回退 `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`，无 NVIDIA GPU 时在 `--mock-engine` 下输出虚拟配置或 CPU 模式标记。
- 分档规则：
  - `vram_total_mb < 6144`：`is_half=True`, `max_concurrency=1`, `batch_size=1`, `split_bucket=False`, `force_gc=True`, `tier="ultra_low_vram"`
  - `6144 <= vram_total_mb <= 10240`（8GB 主力档）：`is_half=True`, `max_concurrency=1`, `batch_size=1`, `split_bucket=True`, `force_gc=True`, `tier="low_vram_8gb"`
  - `vram_total_mb > 10240`：`is_half=True`, `max_concurrency=min(env_max, 2)`, `batch_size=2`, `split_bucket=True`, `force_gc=False`, `tier="standard"`
- Worker 本地目录 `/tmp/gsv-cache` 保留最近使用的模型与参考音频文件（默认上限 8GB LRU 淘汰），通过追踪 `loaded_gpt` / `loaded_sovits` 避免冗余权重重载。

### 4.2 任务调度、租约与空闲看门狗
- **领任务原子性**：Worker 调用 `POST /api/worker/poll`，控制面在 SQLite 写事务中选取最早一条 `status IN ('queued', 'starting_gpu')` 任务，原子更新为 `running`，写入 `worker_id` 与 `lease_expires_at = now + 90s`。
- **心跳续租**：Worker 执行中每 15 秒发送 `POST /api/worker/heartbeat`（携带实时显存、当前任务 ID），刷新 `lease_expires_at` 与 `workers.last_heartbeat_at`。
- **崩溃回收**：控制面后台协程每 10 秒扫描：
  - 心跳超过 45 秒未更新的 Worker 标记 `offline`。
  - `status='running'` 且 `lease_expires_at < now` 的任务：若 `retry_count < max_retries`，原子递增 `retry_count` 并退回 `queued`；否则置为 `failed` 并记录断线原因，SSE 广播。
- **按需开机**：新任务入队时，若无 `online`/`busy` 的 Worker 且 `auto_start_gpu=True`，异步调用 `ComputeProvider.start()`，并将任务状态标为 `starting_gpu`；开机失败则记录错误但保留 `queued` 供手动重试或人工拉起 Worker。
- **防误杀空闲看门狗**：后台每 30 秒检查一次：
  - 仅在 `runtime_mode == 'temporary'`、存在活跃实例、无 `queued/starting_gpu/running` 任务、且 `now - max(ready_at, last_activity_at) >= idle_timeout_minutes * 60` 时触发。
  - 停机前进入异步锁二次核验队列为空，确认后调用 `ComputeProvider.stop()` 并广播 SSE `compute_status` 事件。

### 4.3 存储驱动规格（`backend/storage/`）
统一异步/同步接口：`put_bytes(key, data, content_type)`、`get_bytes(key)`、`stream_read(key)`、`delete(key)`、`exists(key)`、`list_prefix(prefix)`、`presign_get(key, expires)`、`presign_put(key, expires)`、`test_connection()`。
- **`LocalStorage`**：写入 `${STUDIO_DATA_DIR}/storage/`，路径严格校验防目录穿越。
- **`S3Storage`**：基于 `boto3`（支持自定义 `endpoint_url` 适配 Cloudflare R2 / 阿里云 OSS / MinIO、自定义 region、`path_style`），原生签发 `presigned_url`。
- **`GoogleDriveStorage`**：使用 `httpx` 直接调用 Google Drive API v3（零重量级 SDK 依赖），支持自动刷新 OAuth `access_token` 并原子写回 `0600` 的 `drive.json`；内置 `DriveOAuthManager` 实现 `S256` PKCE 手动授权码、同源回调、导入 JSON 验活与连通性测试；维护 `GPTSoVITSStudio/{voices,models,outputs,datasets}` 文件夹 ID 缓存，支持扫描 `models/` 下的 `.ckpt`/`.pth` 列表。

### 4.4 算力 Provider 规格（`backend/providers/`）
统一接口：`start()`、`stop()`、`status()`、`test_connection()`。
- **`ManualWebhookProvider`**：无外部云 API 依赖，支持可选自定义 `start_webhook_url` / `stop_webhook_url` / `status_webhook_url` 与自定义请求头（兼容 Vast.ai、云函数、家用电脑脚本或纯手动启动）。
- **`RunPodProvider`**：通过 RunPod GraphQL API（`podResume` / `podStop` / `myself { pods }`）按 Pod ID 按需开机、关机并查询 GPU 型号与计费速率。
- **`AutoDLProvider`**：通过 AutoDL OpenAPI / 实例管理接口执行开机、关机与状态查询，支持配置 `api_token` 与 `instance_uuid` 及自定义 API Base URL。

---

## 5. API 契约汇总

### 5.1 管理端与工作台接口（Admin Session Cookie 或 API Key）
- 认证：`GET /api/auth/status`、`POST /api/auth/login`、`POST /api/auth/logout`、`POST /api/auth/password`
- 实时事件：`GET /api/events`（SSE：推送 `task_updated`、`worker_updated`、`compute_updated`）
- 声音库：`GET/POST /api/voices`、`GET/PATCH/DELETE /api/voices/{id}`、`GET /api/voices/{id}/ref-audio`
- 任务与历史：`GET/POST /api/tasks`、`GET /api/tasks/{id}`、`POST /api/tasks/{id}/retry`、`POST /api/tasks/{id}/cancel`、`DELETE /api/tasks/{id}`、`GET /api/tasks/{id}/audio`
- 算力控制：`GET /api/compute/status`、`POST /api/compute/start`、`POST /api/compute/stop`、`PATCH /api/compute/mode`
- 存储与模型：`GET /api/models`、`POST /api/models/scan`、`POST /api/storage/test`
- Google Drive OAuth：`GET /api/oauth/drive/status`、`POST /api/oauth/drive/pkce/start`、`POST /api/oauth/drive/pkce/exchange`、`GET /api/oauth/drive/callback`、`POST /api/oauth/drive/import`、`POST /api/oauth/drive/test`、`DELETE /api/oauth/drive`
- 系统设置与密钥：`GET/PATCH /api/settings`、`GET/POST /api/api-keys`、`DELETE /api/api-keys/{id}`、`GET /api/request-logs`、`POST /api/worker-token/rotate`

### 5.2 Worker 内部协议（`X-Worker-Token`）
- `POST /api/worker/register`
- `POST /api/worker/heartbeat`
- `POST /api/worker/poll`
- `POST /api/worker/tasks/{task_id}/complete`
- `POST /api/worker/tasks/{task_id}/fail`
- `GET /api/worker/artifacts/{token}` & `PUT /api/worker/artifacts/{token}`

### 5.3 外部集成 API（`Authorization: Bearer gsv-...`）
- `GET /api/v1/voices`
- `POST /api/v1/tts`（支持 `wait: true|false` 与 `timeout_seconds`）
- `GET /api/v1/tasks/{task_id}` & `GET /api/v1/tasks/{task_id}/audio`
- `POST /v1/audio/speech`（OpenAI TTS 兼容：接收 `model`, `input`, `voice`, `speed`, `response_format`，同步返回 `audio/wav`）

---

## 6. 部署与测试验收标准

- **VPS 单容器部署**：根 `Dockerfile` 多阶段构建（Node 22 构建 `web/dist` + Python 3.12 运行 FastAPI 托管 API 与前端静态资源），`docker-compose.yml` 默认绑定 `127.0.0.1:8795` 并挂载 `./data` 与 `./config`。
- **GPU Worker 容器部署**：`worker/Dockerfile` 面向 NVIDIA CUDA 12.1 + PyTorch 环境，内含官方 GPT-SoVITS 安装步骤与 `worker/agent.py` 守护入口，环境变量注入 `CONTROL_PLANE_URL` 与 `WORKER_TOKEN` 即可一键接入。
- **验收门禁**：
  1. 后端 `pytest` 全部通过（涵盖鉴权脱敏、任务租约与断线回收、Local/S3/Google Drive 存储驱动与 OAuth PKCE、RunPod/AutoDL/Webhook Provider、空闲看门狗、原生 API 与 OpenAI `/v1/audio/speech`）。
  2. 前端 `npm run build` 零错误。
  3. 启动真实 FastAPI 控制面 + `worker/agent.py --mock-engine`，完整走通登录 → 上传参考音频创建声音 → 提交合成任务 → Worker 领任务回传 WAV → 在线试听/下载 → OpenAI `/v1/audio/speech` 调用。
