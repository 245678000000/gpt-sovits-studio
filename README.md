# GPT-SoVITS Studio

基于官方 [bilibili/GPT-SoVITS](https://github.com/bilibili/GPT-SoVITS) 打造的个人私有在线声音克隆、TTS 语音合成与一键微调工作站。采用 **控制面常驻、按需云端 GPU 算力、云端持久化存储彻底分离** 的架构（设计灵感参考 [TizenryA/drawing-studio-release](https://github.com/TizenryA/drawing-studio-release)）。

---

## 界面预览

### 语音合成工作台（旗舰底模切换 · 多参考融合 · 批量台词 · 底部悬浮生成栏）

![语音合成工作台](docs/screenshots/studio-workspace.jpg)

### Google Colab 算力与额度控制台（CU 余额监控 · 4 步启动进度 · 实时运行日志）

![Google Colab 算力与额度控制台](docs/screenshots/compute-dashboard.png)

---

## 核心特性

### 1. Google Colab 独立隧道引擎（零公网 IP 即开即用）
- **多账号槽位与实时 CU 监控**：支持管理多个 Google Colab 算力账号槽位，实时查询 CU 剩余额度、耗电速率（`CU/h`）、活跃实例与 GPU 显存占用。
- **灵活抢卡策略**：支持「仅抢指定卡（严格不降级）」与「自动轮询候选卡（可设最低显存下限与自定义候选序列）」，并支持机房无卡（`503 / NO_RUNTIMES`）自动排队重试与防孤儿实例对账保护。
- **4 步可视化开机 + 实时流式日志**：经由已鉴权的 Jupyter Kernel WebSocket 隧道直接部署与调用 Colab 内部的 `127.0.0.1:9880`，全程零公网端口暴露。
- **Google Drive 环境冷启动加速包**：首次部署自动将自包含的 Python 3.10 + PyTorch 2.6 (CUDA 12.4) 推理环境用多核 `zstd` 打包备份至 Google Drive `GPTSoVITSStudio/cache/`；后续每次新开机通过 **6 线程 Range 滑动窗口流式管道边下边解压**，直接跳过全部依赖编译与下载。
- **按需省费看门狗**：默认临时模式空闲 60 分钟自动关机释放算力（可切换持久模式）；严格锚定任务与微调锁，防止误杀进行中任务。
- 同时保留通用 Pull GPU Worker 协议，支持接入 **RunPod / AutoDL / 自建主机 / Webhook**。

### 2. 旗舰底模引擎与音质增强
- **多代官方底模一键热切换**：
  - **`v2ProPlus`（默认旗舰）**：集成 `s1v3.ckpt` + `s2Gv2ProPlus.pth` + **ERes2NetV2 独立声纹编码器**，零样本与微调表现双优；
  - **`v4`**：48kHz 超清人声；
  - **`v2Pro` / `v2`**：轻量声纹与经典兼容版本。
- **解除 10 秒参考音频上传限制**：支持上传 **3 秒 ~ 15 分钟**（上限 120 MB）人声文件或在线录音；超过 10 秒自动按静音停顿智能切分出最优 5～8 秒主参考 + 最多 4 段辅助参考音频，推理时通过官方原生 `aux_ref_audio_paths` 进行**多参考声纹融合**，同时完整保留原始长音频供微调使用。
- **可选人声降噪 + GPU Whisper 自动精准填词**：内置 `ffmpeg` 高通/自适应祛底噪/响度均衡处理；支持留空参考文本后一键调用在线 GPU Whisper 自动精准识别主参考对应文字。
- **朗读文本自动清洗 & 官方最佳参数**：自动清洗台词中粘贴自 Markdown/文档的 `**`、`###`、孤立列表序号与异常换行，自动规范参考文本的 `\r\n` 与繁简对齐；默认启用 `top_k=15`、`repetition_penalty=1.35`、`parallel_infer=True`。

### 3. Colab GPU 一键微调专属声音模型
- 在声音库任意音色卡片上点击 **「微调模型」** 即可全自动完成：
  1. 自动暂停在线推理进程以释放全部显存；
  2. 人声降噪均衡与静音停顿智能切片；
  3. GPU Whisper (CUDA FP16 + OpenCC 简中规范) 逐句自动打标（零人工听写）；
  4. 官方全套 3 阶段特征提取（RoBERTa 文本音素 + 32kHz HuBERT + ERes2NetV2 声纹 + Semantic Token）；
  5. 官方 `s2_train.py`（SoVITS）与 `s1_train.py`（GPT）双阶段专属微调；
  6. 自动将产出的 `.ckpt` / `.pth` 权重归档至 Google Drive `models/`（或当前存储后端）并自动绑定到该声音卡片，随后自动恢复在线推理服务。

### 4. 现代创作工作台与开放 API
- **个人声音库 & 语音合成台**：归属项目管理、批量台词按行拆分入队、历史文案回填、参数组合预设、智能参数预警、浅色/深色/跟随系统主题切换。
- **音频与任务库**：按项目/星标筛选、在线试听、多选批量打包 ZIP 下载、一键复用参数重新生成。
- **三后端持久化存储热切换**：**Google Drive**（OAuth2 PKCE + JSON 导入，凭据 `0600` 仅留存本机/VPS，绝不下发长期令牌至云端 GPU）、**S3 兼容存储（R2 / AWS S3 / OSS / MinIO）** 与 **本地存储卷**。
- **原生 REST API + OpenAI 兼容接口**：提供可吊销 `gsv-...` API Key、调用审计日志，支持 `/api/v1/tts` 与标准 OpenAI 兼容 `POST /v1/audio/speech`。

---

## 系统架构

```mermaid
flowchart TB
    Client["PC / 手机浏览器 / 外部 AI Agent"]
    Client -->|"HTTPS · Web / SSE / REST / OpenAI /v1/audio/speech"| CP

    subgraph CP["控制面（单容器：FastAPI + SQLite WAL + React/Vite）"]
        Auth["管理员会话 · API Key · Worker Token"]
        Core["声音库（智能切片/多参考融合）· 任务队列 · 微调任务管理"]
        Tunnel["Google Colab 隧道引擎（抢卡 · 额度 · 看门狗 · 热切底模）"]
        StoreAPI["StorageBackend（Google Drive · S3/R2/OSS · Local）"]
    end

    Tunnel -->|"Jupyter Kernel WebSocket 隧道 / HTTPS Pull Worker"| GPU
    StoreAPI -->|"OAuth2 / S3 API"| Storage

    subgraph GPU["云端按需 GPU（Colab T4 / L4 / A100 / 外部 Worker）"]
        Env["uv 独立 Python 3.10 + PyTorch 2.6 CUDA 12.4"]
        Infer["官方 GPT-SoVITS v2ProPlus / v4（仅监听 127.0.0.1:9880）"]
        Train["Whisper 自动打标 · 3 阶段特征声纹提取 · 双阶段微调"]
    end

    subgraph Storage["云端持久化存储（Google Drive / S3 / 本地卷）"]
        Cache["cache/*.tar.zst（6 线程环境加速包）"]
        Voices["voices/{id}/（主参考 + 辅助参考 + 原始长音频）"]
        Models["models/{gpt,sovits}/（专属微调 .ckpt / .pth）"]
        Outputs["outputs/ & datasets/（项目音频归档与训练素材）"]
    end
```

---

## 快速开始

### 1. 本机直接启动（macOS / Linux）

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 构建前端静态资源
cd web && npm install && npm run build && cd ..

# 启动控制面（默认监听 http://127.0.0.1:8795）
ADMIN_PASSWORD=your_password uvicorn backend.main:app --host 127.0.0.1 --port 8795
```

若未设置 `ADMIN_PASSWORD`，首次启动会自动生成高熵随机密码写入 `data/admin-password`（权限 `0600`）。

### 2. Docker Compose 部署到 VPS

```bash
cp .env.example .env
mkdir -p data config/private
chmod 700 config/private
docker compose up -d --build
```

建议使用 Caddy 配置 HTTPS 反向代理（务必配置 `flush_interval -1` 保障 SSE 实时进度推送）：

```caddyfile
voice.example.com {
    reverse_proxy 127.0.0.1:8795 {
        flush_interval -1
    }
}
```

### 3. 配置算力与存储

1. 登录 Web 工作台，点击右上角 **设置（齿轮图标） → 账号授权**；
2. 绑定 **Google Colab（算力账号）** 与 **Google Drive（存储账号）**（支持 PKCE 授权或直接导入凭据 JSON）；
3. 点击右上角 **GPU 状态胶囊** 进入「机器与额度」，选择显卡型号（推荐 `T4` 省额度或 `L4` 高速）点击 **「申请开机」**；
4. 首次开机将自动部署并把环境加速包备份至 Google Drive，后续每次新开机将自动通过 6 线程流式还原加速。

### 4. 可选：接入外部 Pull GPU Worker（RunPod / AutoDL / 自建主机）

在 **设置 → 高级算力与 Worker 接入** 复制 `WORKER_TOKEN`，在任意 8GB+ NVIDIA GPU 机器运行：

```bash
docker build -f worker/Dockerfile -t gpt-sovits-studio-worker:latest .

docker run -d --gpus all --name gsv-worker \
  -e CONTROL_PLANE_URL="https://voice.example.com" \
  -e WORKER_TOKEN="你的_WORKER_TOKEN" \
  -v $(pwd)/pretrained_models:/opt/GPT-SoVITS/GPT_SoVITS/pretrained_models \
  gpt-sovits-studio-worker:latest
```

---

## 外部 API 调用示例

先在工作台 **设置 → 外部 API Key** 创建密钥（`gsv-...`）。

### OpenAI 兼容接口（推荐给 AI Agent / 机器人）

```bash
curl -X POST "https://voice.example.com/v1/audio/speech" \
  -H "Authorization: Bearer gsv-your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-sovits",
    "voice": "default",
    "input": "你好，这是通过个人声音克隆工作站生成的语音。",
    "speed": 1.0
  }' \
  --output output.wav
```

### 原生 REST API

```bash
curl -X POST "https://voice.example.com/api/v1/tts" \
  -H "Authorization: Bearer gsv-your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "voice_id": "v_xxxxxxxxxxxx",
    "text": "欢迎回来，任务正在队列中处理。",
    "text_lang": "zh",
    "top_k": 15,
    "repetition_penalty": 1.35,
    "auto_clean_text": true,
    "wait": false
  }'
```

---

## 安全与隐私说明

- 所有 OAuth 长期令牌（`refresh_token`、`client_secret`）与第三方 API 密钥均严格以 `0600` 权限保存在 `.gitignore` 忽略的 `config/private/` 目录，**绝不写入数据库、绝不下发至云端 GPU、绝不出现在日志中**。
- Colab 环境加速包与训练产物上传仅在内存中临时使用 1 小时有效短期 `access_token`，消费完毕即刻擦除。

---

## 运行自动化测试

```bash
pytest -v
```

---

## 致谢

- 语音克隆与微调核心引擎：[bilibili/GPT-SoVITS](https://github.com/bilibili/GPT-SoVITS)
- 控制面/算力/云盘分离交互架构参考：[TizenryA/drawing-studio-release](https://github.com/TizenryA/drawing-studio-release)
