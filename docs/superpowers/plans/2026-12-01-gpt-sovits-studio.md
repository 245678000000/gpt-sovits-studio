# GPT-SoVITS Studio 第一阶段实施计划

**目标：** 搭建个人私有的 GPT-SoVITS 在线语音克隆平台，实现 VPS 轻量控制面、8GB 显存优先的按需 GPU Worker、Google Drive / S3 / 本地三后端存储与 PC/移动端响应式 Web 工作台。

**架构：** 控制面使用 `FastAPI + SQLite WAL + React/Vite` 单容器常驻 VPS；算力端基于官方 `GPT-SoVITS` 叠加轻量 Pull Agent 主动心跳与领任务，避免多云公网端口暴露；存储层统一抽象，支持 Google Drive OAuth2 PKCE、S3 兼容存储（R2/OSS/S3/MinIO）与 VPS 本地卷兜底。

**技术栈：** Python 3.12、FastAPI、Uvicorn、SQLite (WAL)、httpx、boto3、pytest；React 19、Vite、Tailwind CSS、Lucide Icons；Docker & Docker Compose。

## 全局约束

- Python 运行时目标 `3.12+`，所有新增代码注释使用中文。
- 所有敏感凭据（管理员初始密码、`drive.json`、云厂商 API Key、S3 Secret）严格以 `0600` 权限落盘，任何配置读取接口必须脱敏。
- SQLite 启用 `WAL` 与 `busy_timeout=5000`，任务领取、租约回收必须原子执行。
- 8GB 显存档（6–10GB）默认 `FP16 (is_half=true)`、`max_concurrency=1`、`batch_size=1`。
- 禁止出现占位符或未实现的假接口；所有核心链路均需自动化 `pytest` 与 Mock Worker 端到端实测通过。

---

## 模块文件映射

- `backend/config.py`：路径管理、环境变量、安全私密 JSON（`0600`）读写与脱敏工具。
- `backend/database.py`：SQLite WAL 连接、表结构迁移、设置读写、原子任务领取与租约回收。
- `backend/auth.py`：`scrypt` 管理员密码、30 天 Session Cookie、可吊销 `gsv-...` API Key、`X-Worker-Token` 签发与校验。
- `backend/storage/base.py`：`StorageBackend` 抽象协议、模型扫描过滤与安全路径校验。
- `backend/storage/local.py`：VPS 本地持久化卷存储驱动。
- `backend/storage/s3.py`：S3 / Cloudflare R2 / 阿里云 OSS / MinIO 兼容驱动（支持直传预签名 URL）。
- `backend/storage/gdrive.py`：Google Drive API v3 驱动 + `DriveOAuthManager`（PKCE、同源回调、导入验活、连通性测试）。
- `backend/storage/factory.py`：根据当前配置热构建与缓存 `StorageBackend` 实例。
- `backend/providers/base.py`：`ComputeProvider` 抽象协议与状态数据结构。
- `backend/providers/manual.py`：通用远程/Docker Worker 与自定义 Webhook 开关机驱动。
- `backend/providers/runpod.py`：RunPod GraphQL 按需开机/关机/状态驱动。
- `backend/providers/autodl.py`：AutoDL 实例开关机/状态驱动。
- `backend/providers/factory.py`：算力 Provider 工厂。
- `backend/events.py`：内存异步 SSE 事件总线（支持多客户端并发订阅与心跳保活）。
- `backend/audio_utils.py`：音频格式校验、WAV 时长/采样率解析、可选 ffmpeg 转码与安全文件大小校验。
- `backend/services.py`：核心业务编排（声音库管理、任务入队快照、Worker 租约/Artifact 一次性令牌、按需开机与防误杀空闲看门狗）。
- `backend/main.py`：FastAPI 应用、鉴权依赖、Web 管理路由、Worker 协议路由、原生 REST `/api/v1/*`、OpenAI 兼容 `/v1/audio/speech` 及前端静态托管。
- `worker/gpu_profile.py`：GPU 型号/显存自动探测与 8GB 显存自适应参数计算。
- `worker/cache.py`：Worker 本地磁盘 LRU 缓存（参考音频与模型权重复用）。
- `worker/engine.py`：官方 GPT-SoVITS `api_v2.py` HTTP 客户端封装与 `--mock-engine` 本地模拟合成器。
- `worker/agent.py`：Worker 主循环（注册、心跳、轮询领任务、下载/上传、调用推理、异常上报）。
- `web/`：React + Vite + Tailwind CSS 响应式工作台（语音合成、个人声音库、任务历史、算力与模型、系统设置）。
- `Dockerfile`、`worker/Dockerfile`、`docker-compose.yml`、`README.md`。

---

## 分步任务清单

### Task 1：控制面基础设施（配置、SQLite WAL 数据库与鉴权）
- 创建 `requirements.txt`、`backend/__init__.py`、`backend/config.py`、`backend/database.py`、`backend/auth.py`
- 测试文件：`tests/test_auth_and_db.py`
- 验收：`pytest tests/test_auth_and_db.py -v` 全部通过（验证初始随机密码 `0600`、scrypt 校验、Session 过期、API Key 吊销、Worker Token 轮换、任务原子领用防双发、超时租约回收与重试上限）。

### Task 2：三后端云端存储抽象（Local / S3 / Google Drive OAuth2 PKCE）
- 创建 `backend/storage/{__init__,base,local,s3,gdrive,factory}.py`
- 测试文件：`tests/test_storage.py`
- 验收：`pytest tests/test_storage.py -v` 全部通过（验证本地读写与路径穿越防护、S3 Mock 上传/预签名/列表扫描、Google Drive PKCE 链接生成/Token 刷新原子落盘/目录缓存/模型扫描）。

### Task 3：算力 Provider 抽象与空闲看门狗
- 创建 `backend/providers/{__init__,base,manual,runpod,autodl,factory}.py`、`backend/events.py`、`backend/audio_utils.py`、`backend/services.py`
- 测试文件：`tests/test_compute_and_scheduler.py`
- 验收：`pytest tests/test_compute_and_scheduler.py -v` 全部通过（验证 RunPod/AutoDL/Webhook Provider HTTP 协议、无 Worker 自动拉起 GPU、空闲看门狗严格锚定 `max(ready_at, last_activity_at)`、`persistent` 模式不关机、二次复核防误杀）。

### Task 4：FastAPI 全量路由、Worker 协议与 OpenAI 兼容接口
- 创建 `backend/main.py`
- 测试文件：`tests/test_api_e2e.py`
- 验收：`pytest tests/test_api_e2e.py -v` 全部通过（覆盖登录/脱敏、声音库上传与试听、任务提交/取消/重试、Worker 注册/心跳/领任务/Artifact 传输/完成回调、原生 `/api/v1/tts` 与 OpenAI `/v1/audio/speech` 同步返回 WAV、SSE 推送与请求审计日志）。

### Task 5：GPU Worker Agent（8GB 显存自适应、缓存与 Mock/真实引擎）
- 创建 `worker/{__init__,gpu_profile,cache,engine,agent}.py`、`worker/requirements.txt`、`worker/entrypoint.sh`
- 测试文件：`tests/test_worker.py`
- 验收：`pytest tests/test_worker.py -v` 全部通过（验证 6GB/8GB/24GB 显存分档、LRU 缓存淘汰、`api_v2` 权重切换去重与 Mock 引擎端到端对接真实控制面）。

### Task 6：响应式 Web 工作台（PC + 移动端）
- 在 `web/` 下搭建 Vite + React + Tailwind CSS 应用，包含：登录页、语音合成主工作台（含在线录音/试听/保存为声音）、个人声音库（含自定义权重绑定）、任务与历史（含试听/WAV 下载/重试/复用）、算力与模型控制台（GPU 状态/开关机/模式切换/模型扫描）、系统设置（Google Drive PKCE 向导、S3 配置、Provider 配置、API Key 与调用文档）。
- 验收：`cd web && npm install && npm run build` 零错误且产出完整静态包供 FastAPI 直接托管。

### Task 7：Docker 镜像、Compose 编排、文档与全链路联调验收
- 创建根 `Dockerfile`、`worker/Dockerfile`、`docker-compose.yml`、`.env.example`、`README.md`。
- 验收：运行全量 `pytest -v`、启动真实 Uvicorn 服务 + `worker/agent.py --mock-engine`，实际用 HTTP 客户端验证登录、上传参考音频、生成 WAV、下载试听、OpenAI `/v1/audio/speech` 返回合法 RIFF WAV 头，清理临时进程并完成最终 git commit。
