# GPT-SoVITS Studio VPS 控制面单容器镜像（多阶段构建：React/Vite + FastAPI + SQLite WAL）

FROM node:22-alpine AS web-builder
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STUDIO_ROOT=/app \
    STUDIO_DATA_DIR=/app/data \
    STUDIO_CONFIG_DIR=/app/config \
    STUDIO_WEB_DIST=/app/web/dist

WORKDIR /app

# 安装 ffmpeg（用于将手机录音/mp3/m4a 标准化转为 32kHz 单声道 WAV）与 curl（健康检查）
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY colab/ ./colab/
COPY --from=web-builder /build/web/dist ./web/dist

RUN mkdir -p /app/data /app/config/private && chmod 700 /app/config/private

EXPOSE 8795

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -sf http://127.0.0.1:8795/api/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8795", "--proxy-headers"]
