# GPT-SoVITS Studio GPU Worker 镜像（优先适配 8GB+ NVIDIA GPU，自动开启 FP16 与单并发保护）
#
# 构建完整 GPU 推理镜像：
#   docker build -f worker/Dockerfile -t gpt-sovits-studio-worker:latest .
# 构建轻量无卡 Mock 测试镜像：
#   docker build -f worker/Dockerfile --build-arg INSTALL_GPT_SOVITS=false -t gpt-sovits-studio-worker:mock .

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ARG INSTALL_GPT_SOVITS=true
ARG GPT_SOVITS_REF=main

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GPT_SOVITS_DIR=/opt/GPT-SoVITS \
    WORKER_CACHE_DIR=/tmp/gsv-worker-cache \
    GPT_SOVITS_PORT=9880

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ffmpeg \
    libsndfile1 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 安装官方 bilibili/GPT-SoVITS（默认启用，构建 Mock 镜像时可关闭）
RUN if [ "$INSTALL_GPT_SOVITS" = "true" ]; then \
      git clone --depth 1 --branch "$GPT_SOVITS_REF" https://github.com/bilibili/GPT-SoVITS.git "$GPT_SOVITS_DIR" && \
      pip install --no-cache-dir -r "$GPT_SOVITS_DIR/requirements.txt" ; \
    fi

COPY worker/requirements.txt ./worker/requirements.txt
RUN pip install --no-cache-dir -r ./worker/requirements.txt

COPY worker/ ./worker/
RUN chmod +x /app/worker/entrypoint.sh

ENTRYPOINT ["/app/worker/entrypoint.sh"]
