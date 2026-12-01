#!/usr/bin/env bash
# GPU Worker 容器启动脚本：
# 1. 自动探测 GPU 显存并按 8GB 优先规则写入 FP16 推理配置
# 2. 在非 Mock 模式下后台启动官方 GPT-SoVITS api_v2.py 并等待就绪
# 3. 启动轻量 Pull Agent 连接 VPS 控制面领取推理任务

set -euo pipefail

GPT_SOVITS_DIR="${GPT_SOVITS_DIR:-/opt/GPT-SoVITS}"
API_PORT="${GPT_SOVITS_PORT:-9880}"
MOCK_MODE="${WORKER_MOCK_ENGINE:-false}"

echo "[entrypoint] 正在探测 GPU 硬件与显存策略..."
GPU_INFO=$(python3 -m worker.gpu_profile)
echo "[entrypoint] 硬件配置: ${GPU_INFO}"

IS_HALF=$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print("true" if d["fp16_enabled"] else "false")' "${GPU_INFO}")
DEVICE=$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print("cuda" if d["vram_total_mb"] > 0 else "cpu")' "${GPU_INFO}")

if [[ "${MOCK_MODE}" != "true" && "${MOCK_MODE}" != "1" ]]; then
  if [[ -f "${GPT_SOVITS_DIR}/api_v2.py" ]]; then
    CONFIG_PATH="${GPT_SOVITS_DIR}/GPT_SoVITS/configs/tts_infer_studio.yaml"
    cat > "${CONFIG_PATH}" <<EOF
custom:
  bert_base_path: ${GPT_SOVITS_DIR}/GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large
  cnhuhbert_base_path: ${GPT_SOVITS_DIR}/GPT_SoVITS/pretrained_models/chinese-hubert-base
  device: ${DEVICE}
  is_half: ${IS_HALF}
  t2s_weights_path: ${GPT_SOVITS_T2S_WEIGHTS:-${GPT_SOVITS_DIR}/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt}
  version: ${GPT_SOVITS_VERSION:-v2}
  vits_weights_path: ${GPT_SOVITS_VITS_WEIGHTS:-${GPT_SOVITS_DIR}/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth}
EOF
    echo "[entrypoint] 启动官方 GPT-SoVITS api_v2.py (device=${DEVICE}, is_half=${IS_HALF}, port=${API_PORT})..."
    (cd "${GPT_SOVITS_DIR}" && python3 api_v2.py -a 127.0.0.1 -p "${API_PORT}" -c "${CONFIG_PATH}") &
    API_PID=$!

    # 等待本地 api_v2.py 监听就绪
    for i in $(seq 1 90); do
      if ! kill -0 "${API_PID}" 2>/dev/null; then
        echo "[entrypoint] 错误: GPT-SoVITS api_v2.py 进程意外退出"
        exit 1
      fi
      if curl -sf "http://127.0.0.1:${API_PORT}/" >/dev/null 2>&1 || curl -s "http://127.0.0.1:${API_PORT}/tts" >/dev/null 2>&1; then
        echo "[entrypoint] GPT-SoVITS api_v2.py 已就绪 (${i}s)"
        break
      fi
      sleep 1
    done
  else
    echo "[entrypoint] 警告: 未在 ${GPT_SOVITS_DIR} 找到 api_v2.py，将假设外部已运行 ${GPT_SOVITS_API_URL:-http://127.0.0.1:9880}"
  fi
fi

echo "[entrypoint] 启动 GPT-SoVITS Studio Worker Agent..."
exec python3 -m worker.agent
