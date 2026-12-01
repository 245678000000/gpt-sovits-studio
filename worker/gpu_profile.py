"""GPU 硬件与可用显存自动检测、8GB 显存优先的 FP16 与并发自适应策略。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GpuProfile:
    """描述当前算力节点的 GPU 硬件信息与推理保护策略。"""

    gpu_name: str
    vram_total_mb: int
    vram_free_mb: int
    fp16_enabled: bool
    max_concurrency: int
    recommended_batch_size: int
    split_bucket: bool
    force_gc_after_task: bool
    tier: str  # ultra_low_vram | low_vram_8gb | standard | cpu_fallback | mock

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_vram_policy(
    *,
    gpu_name: str,
    vram_total_mb: int,
    vram_free_mb: int,
    env_fp16: str | None = None,
    env_max_concurrency: int | None = None,
) -> GpuProfile:
    """根据显存容量计算最优推理参数，重点保障 8GB 级别显存稳定不 OOM。"""
    total = max(0, int(vram_total_mb))
    free = max(0, int(vram_free_mb))

    if total == 0:
        # 无独立 NVIDIA GPU 时退回 CPU 模式，默认 FP32、单并发
        return GpuProfile(
            gpu_name=gpu_name or "CPU",
            vram_total_mb=0,
            vram_free_mb=0,
            fp16_enabled=False,
            max_concurrency=1,
            recommended_batch_size=1,
            split_bucket=False,
            force_gc_after_task=True,
            tier="cpu_fallback",
        )

    # 解析可选的 FP16 环境变量覆写（默认在 NVIDIA GPU 上启用 FP16 节省约一半显存）
    if env_fp16 is not None and env_fp16.strip() != "":
        fp16_enabled = env_fp16.strip().lower() in ("1", "true", "yes", "on")
    else:
        fp16_enabled = True

    if total < 6144:
        return GpuProfile(
            gpu_name=gpu_name,
            vram_total_mb=total,
            vram_free_mb=free,
            fp16_enabled=True if env_fp16 is None else fp16_enabled,
            max_concurrency=1,
            recommended_batch_size=1,
            split_bucket=False,
            force_gc_after_task=True,
            tier="ultra_low_vram",
        )

    if total <= 10240:
        # 8GB 级别主力档：强制单并发 + batch_size=1 + FP16 + 推理后清理显存
        return GpuProfile(
            gpu_name=gpu_name,
            vram_total_mb=total,
            vram_free_mb=free,
            fp16_enabled=fp16_enabled,
            max_concurrency=1,
            recommended_batch_size=1,
            split_bucket=True,
            force_gc_after_task=True,
            tier="low_vram_8gb",
        )

    # 12GB 及以上显存允许在环境变量放开时最多 2 并发
    desired_conc = env_max_concurrency if env_max_concurrency is not None else 1
    return GpuProfile(
        gpu_name=gpu_name,
        vram_total_mb=total,
        vram_free_mb=free,
        fp16_enabled=fp16_enabled,
        max_concurrency=max(1, min(int(desired_conc), 2)),
        recommended_batch_size=2 if total >= 16384 else 1,
        split_bucket=True,
        force_gc_after_task=False,
        tier="standard",
    )


def query_nvidia_smi() -> tuple[str, int, int] | None:
    """调用 nvidia-smi 获取首张可用 NVIDIA 显卡名称、总显存与空闲显存（MB）。"""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return None
        return parts[0], int(float(parts[1])), int(float(parts[2]))
    except Exception:
        return None


def detect_gpu_profile(mock_mode: bool = False) -> GpuProfile:
    """自动检测当前宿主机/容器的 GPU 型号与显存，支持 Mock 模式模拟 8GB 显卡。"""
    if mock_mode:
        return GpuProfile(
            gpu_name="Mock NVIDIA RTX 4060 8GB",
            vram_total_mb=8192,
            vram_free_mb=7200,
            fp16_enabled=True,
            max_concurrency=1,
            recommended_batch_size=1,
            split_bucket=True,
            force_gc_after_task=True,
            tier="low_vram_8gb",
        )

    env_fp16 = os.environ.get("WORKER_FP16")
    env_conc_raw = os.environ.get("WORKER_MAX_CONCURRENCY")
    env_conc = int(env_conc_raw) if env_conc_raw and env_conc_raw.isdigit() else None

    # 优先使用 nvidia-smi（不触发 PyTorch CUDA 初始化，避免多进程显存额外占用）
    smi_res = query_nvidia_smi()
    if smi_res is not None:
        gpu_name, total_mb, free_mb = smi_res
        return compute_vram_policy(
            gpu_name=gpu_name,
            vram_total_mb=total_mb,
            vram_free_mb=free_mb,
            env_fp16=env_fp16,
            env_max_concurrency=env_conc,
        )

    # 回退尝试 PyTorch CUDA 探测
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            return compute_vram_policy(
                gpu_name=props.name,
                vram_total_mb=int(total_bytes // (1024 * 1024)),
                vram_free_mb=int(free_bytes // (1024 * 1024)),
                env_fp16=env_fp16,
                env_max_concurrency=env_conc,
            )
    except Exception:
        pass

    return compute_vram_policy(
        gpu_name="CPU (No CUDA GPU)",
        vram_total_mb=0,
        vram_free_mb=0,
        env_fp16=env_fp16,
        env_max_concurrency=1,
    )


if __name__ == "__main__":
    # 供 entrypoint.sh 在启动 api_v2.py 前读取硬件探测 JSON
    mock = os.environ.get("WORKER_MOCK_ENGINE", "").lower() in ("1", "true", "yes")
    print(json.dumps(detect_gpu_profile(mock_mode=mock).to_dict(), ensure_ascii=False))
