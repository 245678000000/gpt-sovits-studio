"""Google Colab 按需隧道运行时引擎（多账号槽位、CU 额度监控、抢卡策略与远程 GPT-SoVITS 执行）。

借鉴 TizenryA/drawing-studio-release 的独立隧道协议设计：
- 通过 OAuth2 令牌直连 https://colab.research.google.com/tun/m/* 申请、监控与释放 GPU。
- 无需暴露控制面公网 IP，即使控制面运行在本机 127.0.0.1 也可经 Jupyter Kernel WebSocket 驱动 Colab 上的官方 GPT-SoVITS。
- 所有凭据严格以 0600 权限保存在 config/private/colab*.json，绝不泄露给第三方。
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import math
import os
import random
import re
import struct
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlencode

import httpx
from websockets.asyncio.client import connect

from backend.config import StudioPaths, atomic_write_private_json, read_private_json
from backend.database import Database

COLAB_TUNNEL = "https://colab.research.google.com"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
DEFAULT_COLAB_ACCOUNT_ID = "default"
COLAB_ACCOUNT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")

log = logging.getLogger("gsv-colab")

# 各 Colab GPU 型号显存与语音克隆推荐说明
COLAB_GPU_CATALOG = [
    {"id": "T4", "vram_gb": 16, "title": "T4 · 16 GB 显存 · 语音克隆最省额度（首推）"},
    {"id": "L4", "vram_gb": 24, "title": "L4 · 24 GB 显存 · 高速稳定推理"},
    {"id": "A100", "vram_gb": 40, "title": "A100 · 40 GB 显存 · 极速推理/后续训练"},
    {"id": "G4", "vram_gb": 96, "title": "G4 · 96 GB 显存 · 超大显存旗舰"},
    {"id": "H100", "vram_gb": 80, "title": "H100 · 80 GB 显存 · 旗舰算力"},
    {"id": "V100", "vram_gb": 16, "title": "V100 · 16 GB 显存 · 经典 GPU"},
    {"id": "CPU", "vram_gb": 0, "title": "CPU · 无独立 GPU · 仅调试用"},
]
GPU_VRAM_GB = {item["id"]: item["vram_gb"] for item in COLAB_GPU_CATALOG}
DEFAULT_GPU_FALLBACK_ORDER = ("T4", "L4", "V100", "A100", "G4", "H100")
# Google Drive 环境加速包文件名（依赖大版本升级时同步更新此版本号，自动避免旧缓存冲突）
COLAB_ENV_ARCHIVE_NAME = "gsv-env-py310-cu124-v5.tar.zst"
COLAB_MODEL_VERSIONS = [
    {"id": "v2ProPlus", "title": "v2ProPlus · 声纹旗舰（推荐，零样本与微调双优）"},
    {"id": "v4", "title": "v4 · 48kHz 超清人声（音质极细腻，推理稍慢）"},
    {"id": "v2Pro", "title": "v2Pro · 轻量声纹版（速度更快）"},
    {"id": "v2", "title": "v2 · 经典兼容版（旧版底模）"},
]
VALID_MODEL_VERSIONS = {item["id"] for item in COLAB_MODEL_VERSIONS}

_ACTIVE_STATES = {
    "allocating",
    "waiting_for_capacity",
    "bootstrapping",
    "ready",
    "stopping",
    "allocation_unknown",
}
_HARD_QUOTA_OUTCOMES = {
    2,
    3,
    5,
    "OUTCOME_QUOTA_EXCEEDED_USAGE_TIME",
    "OUTCOME_QUOTA_DENIED_SUBSCRIPTION_TIER",
    "OUTCOME_DENYLISTED",
}
_CAPACITY_OUTCOMES = {
    1,
    "OUTCOME_QUOTA_DENIED_REQUESTED_VARIANTS",
    "NO_RUNTIMES",
    "NO_BACKENDS",
    "CAPACITY_UNAVAILABLE",
    "UNAVAILABLE",
}


class ColabError(RuntimeError):
    """Colab 算力调度通用异常。"""


class ColabTunnelError(ColabError):
    """细分 HTTP/配额/无空闲卡/限流等错误类别，用于抢卡与安全中止决策。"""

    def __init__(self, message: str, *, status_code: int | None = None, payload: Any = None, kind: str = "unknown"):
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload
        self.kind = kind


def normalize_colab_account_id(account_id: str | None) -> str:
    value = str(account_id or "").strip()
    if not value or value == DEFAULT_COLAB_ACCOUNT_ID:
        return DEFAULT_COLAB_ACCOUNT_ID
    if not COLAB_ACCOUNT_ID_RE.fullmatch(value):
        raise ValueError("账号 ID 仅支持字母、数字、下划线或短横线（1-48 字符）")
    return value


def _strip_xssi(text: str) -> str:
    if text.startswith(")]}'"):
        return text.split("\n", 1)[-1]
    return text


def _parse_json_safe(text: str) -> Any:
    cleaned = _strip_xssi(str(text or "")).strip()
    if not cleaned:
        return None
    try:
        return json.loads(cleaned)
    except ValueError:
        return None


def _classify_assign_payload(payload: Any, *, is_post: bool = False) -> ColabTunnelError:
    if isinstance(payload, dict):
        outcome = payload.get("outcome")
        parts = [str(payload.get(k) or "") for k in ("outcome", "error", "reason", "message", "status", "detail")]
        diag = " ".join(p for p in parts if p).upper()
        if outcome in _HARD_QUOTA_OUTCOMES or any(
            tok in diag for tok in ("DENYLIST", "SUBSCRIPTION", "QUOTA_EXCEEDED", "EXCEEDED_USAGE")
        ):
            return ColabTunnelError(f"Colab 账号配额或权限受限（{outcome or diag}）", payload=payload, kind="quota")
        if outcome in _CAPACITY_OUTCOMES or any(
            tok in diag for tok in ("NO_RUNTIMES", "NO_BACKENDS", "CAPACITY", "UNAVAILABLE", "REQUESTED_VARIANTS")
        ):
            return ColabTunnelError(f"当前规格暂无空闲算力（{outcome or diag}）", payload=payload, kind="capacity")
    if is_post:
        return ColabTunnelError("Colab 未返回可用实例连接信息，可能暂无空闲算力", payload=payload, kind="capacity")
    return ColabTunnelError("Colab 未返回分配确认令牌", payload=payload, kind="http")


def _classify_http_error(status_code: int, text: str) -> ColabTunnelError:
    parsed = _parse_json_safe(text)
    if status_code in (401, 403):
        return ColabTunnelError(f"Colab 授权失效或无权限（HTTP {status_code}）", status_code=status_code, payload=parsed, kind="auth")
    if status_code == 429:
        return ColabTunnelError("Colab 请求频率受限（HTTP 429），已停止以保护账号", status_code=status_code, payload=parsed, kind="rate_limit")
    if status_code in (412, 502, 503, 504):
        diag_parts = [str(text or "")]
        if isinstance(parsed, dict):
            diag_parts.extend(str(parsed.get(k) or "") for k in ("outcome", "error", "reason", "message", "detail"))
        diag = " ".join(diag_parts).upper()
        if any(tok in diag for tok in ("DENYLIST", "SUBSCRIPTION", "QUOTA_EXCEEDED", "EXCEEDED_USAGE")):
            return ColabTunnelError(f"Colab 账号配额或权限受限（HTTP {status_code}）", status_code=status_code, payload=parsed, kind="quota")
        return ColabTunnelError(f"Colab 机房暂不可用或无空闲算力（HTTP {status_code}）", status_code=status_code, payload=parsed, kind="capacity")
    return ColabTunnelError(f"Colab 隧道请求失败（HTTP {status_code}）", status_code=status_code, payload=parsed, kind="http")


def normalize_start_policy(
    gpu: str = "T4",
    *,
    gpu_strategy: str = "single",
    fallback_gpus: list[str] | str | None = None,
    min_vram_gb: float = 0,
    auto_retry: bool = False,
    max_retries: int | None = None,
    retry_interval: float | None = None,
    min_retry_interval: float = 15.0,
) -> dict[str, Any]:
    primary = str(gpu or "T4").strip().upper() or "T4"
    strategy = str(gpu_strategy or "single").strip().lower()
    if strategy not in ("single", "fallback"):
        raise ValueError("抢卡策略仅支持 single 或 fallback")
    if primary == "CPU":
        strategy = "single"

    vram_req = max(0.0, float(min_vram_gb or 0.0))
    if not auto_retry:
        retries = 0
    elif max_retries is not None:
        retries = max(0, min(120, int(max_retries)))
    else:
        retries = 20

    raw_interval = float(retry_interval) if retry_interval is not None else 30.0
    interval = max(max(0.0, float(min_retry_interval)), min(300.0, raw_interval))

    if primary == "CPU":
        candidates = ["CPU"]
    elif strategy == "single":
        candidates = [primary]
    else:
        seq = (
            [x.strip().upper() for x in fallback_gpus.split(",") if x.strip()]
            if isinstance(fallback_gpus, str)
            else ([str(x).strip().upper() for x in fallback_gpus if str(x).strip()] if fallback_gpus else list(DEFAULT_GPU_FALLBACK_ORDER))
        )
        candidates = []
        for g in [primary, *seq]:
            if g and g != "CPU" and g not in candidates:
                candidates.append(g)

    return {
        "gpu": primary,
        "gpu_strategy": strategy,
        "candidate_gpus": candidates,
        "min_vram_gb": vram_req,
        "auto_retry": retries > 0,
        "retry_max": retries,
        "retry_interval": interval,
    }


class ColabCredentialStore:
    """管理多个 Colab 算力账号槽位的 0600 凭据文件与自动刷新。"""

    def __init__(
        self,
        paths: StudioPaths,
        db: Database,
        *,
        http_client_factory: Callable[..., httpx.AsyncClient] | None = None,
    ) -> None:
        self._paths = paths
        self._db = db
        self._lock = asyncio.Lock()
        self._http_client_factory = http_client_factory or (lambda timeout=30: httpx.AsyncClient(timeout=timeout))

    def path_for(self, account_id: str | None = None) -> Path:
        aid = normalize_colab_account_id(account_id)
        if aid == DEFAULT_COLAB_ACCOUNT_ID:
            return (self._paths.private_dir / "colab.json").resolve()
        return (self._paths.private_dir / f"colab-{aid}.json").resolve()

    @property
    def active_account_id(self) -> str:
        raw = self._db.get_setting("active_colab_account", DEFAULT_COLAB_ACCOUNT_ID)
        try:
            return normalize_colab_account_id(raw)
        except ValueError:
            return DEFAULT_COLAB_ACCOUNT_ID

    def set_active_account_id(self, account_id: str) -> str:
        aid = normalize_colab_account_id(account_id)
        self._db.set_setting("active_colab_account", aid)
        return aid

    def list_account_ids(self) -> list[str]:
        ids = [DEFAULT_COLAB_ACCOUNT_ID]
        meta = self._db.get_setting("colab_accounts", []) or []
        if isinstance(meta, list):
            for item in meta:
                if isinstance(item, dict) and item.get("id"):
                    try:
                        aid = normalize_colab_account_id(item["id"])
                        if aid not in ids:
                            ids.append(aid)
                    except ValueError:
                        continue
        if self._paths.private_dir.is_dir():
            for p in sorted(self._paths.private_dir.glob("colab-*.json")):
                stem = p.stem[len("colab-") :]
                try:
                    aid = normalize_colab_account_id(stem)
                    if aid not in ids:
                        ids.append(aid)
                except ValueError:
                    continue
        if self.active_account_id not in ids:
            ids.append(self.active_account_id)
        return ids

    def read_record(self, account_id: str | None = None) -> dict[str, Any]:
        aid = self.active_account_id if account_id is None else normalize_colab_account_id(account_id)
        return read_private_json(self.path_for(aid))

    def write_record(self, record: dict[str, Any], account_id: str | None = None) -> None:
        aid = self.active_account_id if account_id is None else normalize_colab_account_id(account_id)
        atomic_write_private_json(self.path_for(aid), record)

    def delete_record(self, account_id: str | None = None) -> None:
        aid = self.active_account_id if account_id is None else normalize_colab_account_id(account_id)
        self.path_for(aid).unlink(missing_ok=True)

    def account_label(self, account_id: str) -> str:
        rec = self.read_record(account_id)
        if rec.get("label"):
            return str(rec["label"]).strip()
        meta = self._db.get_setting("colab_accounts", []) or []
        for item in meta:
            if isinstance(item, dict) and item.get("id") == account_id and item.get("label"):
                return str(item["label"]).strip()
        return "主账号" if account_id == DEFAULT_COLAB_ACCOUNT_ID else account_id

    async def get_access_token(self, *, force: bool = False, account_id: str | None = None) -> str:
        async with self._lock:
            aid = self.active_account_id if account_id is None else normalize_colab_account_id(account_id)
            target = self.path_for(aid)
            rec = read_private_json(target)
            if not rec:
                raise ColabError(f"Colab 账号（{aid}）尚未授权，请先前往「设置 → 账号授权」绑定")
            if not force and rec.get("access_token") and float(rec.get("expires_at") or 0) > time.time() + 90:
                return str(rec["access_token"])
            if not rec.get("refresh_token") or not rec.get("client_id"):
                raise ColabError(f"Colab 账号（{aid}）缺少可刷新令牌，请重新授权")
            form = {k: rec[k] for k in ("client_id", "client_secret", "refresh_token") if rec.get(k)}
            form["grant_type"] = "refresh_token"
            try:
                async with self._http_client_factory(timeout=30) as client:
                    resp = await client.post(rec.get("token_uri") or GOOGLE_TOKEN_URL, data=form)
            except httpx.HTTPError as exc:
                raise ColabError(f"连接 Google 授权服务器失败: {exc}") from exc
            if resp.status_code != 200:
                raise ColabError(f"刷新 Colab 授权失败（HTTP {resp.status_code}）")
            tok = resp.json()
            if not tok.get("access_token"):
                raise ColabError("Google 未返回有效 access_token")
            rec["access_token"] = tok["access_token"]
            rec["expires_at"] = time.time() + int(tok.get("expires_in", 3600))
            if tok.get("refresh_token"):
                rec["refresh_token"] = tok["refresh_token"]
            atomic_write_private_json(target, rec)
            return str(rec["access_token"])


class ColabRuntime:
    """完整的 Google Colab 运行时生命周期控制器 + 远程 GPT-SoVITS 执行器。"""

    def __init__(
        self,
        paths: StudioPaths,
        db: Database,
        *,
        emit: Callable[[str, dict[str, Any]], Any] | None = None,
        http_client_factory: Callable[..., httpx.AsyncClient] | None = None,
        drive_cache_provider: Callable[[str], dict[str, Any] | None] | None = None,
    ) -> None:
        self._paths = paths
        self._db = db
        self._emit = emit or (lambda _ev, _data: None)
        self._http_client_factory = http_client_factory or (lambda timeout=60: httpx.AsyncClient(timeout=timeout))
        self._drive_cache_provider = drive_cache_provider
        self.creds = ColabCredentialStore(paths, db, http_client_factory=self._http_client_factory)

        self._handle_path = (paths.data_dir / "colab_runtime.json").resolve()
        loaded = read_private_json(self._handle_path)
        self.handle: dict[str, Any] = loaded if loaded else {"state": "off", "logs": []}

        self.lifecycle_lock = asyncio.Lock()
        self.kernel_lock = asyncio.Lock()
        self._status_lock = asyncio.Lock()
        self._quota_lock = asyncio.Lock()

        self.last_activity: float = float(self.handle.get("last_activity") or self.handle.get("ready_at") or time.time())
        self._quota: dict[str, Any] | None = None
        self._quota_checked: float = 0.0
        self._status_checked: float = 0.0
        self._health_checked: float = 0.0
        self._starting_task: asyncio.Task | None = None
        self._loaded_gpt: str = ""
        self._loaded_sovits: str = ""
        self._min_retry_interval = 15.0
        self._sleep = asyncio.sleep
        self._jitter_fn = random.uniform

    async def _resolve_drive_cache(self) -> dict[str, Any] | None:
        """获取短期 Google Drive 加速包上下文（失败时降级返回 None，绝不阻断开机）。"""
        if self._drive_cache_provider is None:
            return None
        try:
            ctx = await asyncio.to_thread(self._drive_cache_provider, COLAB_ENV_ARCHIVE_NAME)
            if isinstance(ctx, dict) and ctx.get("access_token") and ctx.get("cache_folder_id"):
                return ctx
        except Exception as exc:
            log.warning("获取 Google Drive 环境加速包上下文失败，将回退在线安装: %s", exc)
        return None

    def _configured_model_version(self) -> str:
        raw = str(self._db.get_app_settings().get("inference", {}).get("model_version") or "v2ProPlus").strip()
        return raw if raw in VALID_MODEL_VERSIONS else "v2ProPlus"

    def _read_bootstrap_script(self) -> str:
        """定位 colab/bootstrap_sovits.py，兼容外部指定 STUDIO_ROOT 数据目录场景。"""
        candidates = [
            self._paths.root_dir / "colab" / "bootstrap_sovits.py",
            Path(__file__).resolve().parent.parent / "colab" / "bootstrap_sovits.py",
        ]
        for p in candidates:
            if p.is_file():
                return p.read_text(encoding="utf-8")
        raise FileNotFoundError("未找到 colab/bootstrap_sovits.py 引导脚本")

    def _read_train_script(self) -> str:
        """定位 colab/train_sovits.py 一键微调训练脚本。"""
        candidates = [
            self._paths.root_dir / "colab" / "train_sovits.py",
            Path(__file__).resolve().parent.parent / "colab" / "train_sovits.py",
        ]
        for p in candidates:
            if p.is_file():
                return p.read_text(encoding="utf-8")
        raise FileNotFoundError("未找到 colab/train_sovits.py 微调脚本")

    def _save(self, **patch: Any) -> None:
        self.handle.update(patch)
        atomic_write_private_json(self._handle_path, self.handle)

    def touch_activity(self, at: float | None = None, *, persist: bool = True) -> float:
        ts = time.time() if at is None else float(at)
        self.last_activity = ts if at is not None else max(self.last_activity, ts)
        if persist and self.handle.get("state") not in (None, "off"):
            self._save(last_activity=self.last_activity)
        return self.last_activity

    async def _event(self, state: str | None = None, message: str | None = None) -> None:
        if state:
            self._save(state=state)
        if message:
            logs = (self.handle.get("logs") or [])[-199:] + [
                {"time": time.time(), "state": self.handle.get("state"), "message": message}
            ]
            self._save(logs=logs, message=message)
        res = self._emit("colab_updated", self.public_snapshot())
        if inspect.isawaitable(res):
            await res

    def _effective_account_id(self, account_id: str | None = None) -> str:
        if account_id is not None:
            return normalize_colab_account_id(account_id)
        if self.handle.get("endpoint") or self.handle.get("state") in (_ACTIVE_STATES | {"disconnected"}):
            bound = self.handle.get("colab_account")
            if bound:
                try:
                    return normalize_colab_account_id(bound)
                except ValueError:
                    pass
        return self.creds.active_account_id

    @staticmethod
    def _compute_boot_steps(state: str, boot_stage: str = "") -> list[dict[str, str]]:
        """生成与 Drawing Studio 一致的 4 步启动进度视图。"""
        labels = [
            ("allocate", "分配 GPU"),
            ("prepare", "准备环境"),
            ("engine", "启动 GPT-SoVITS"),
            ("ready", "服务可用"),
        ]
        if state == "ready":
            return [{"id": k, "title": t, "status": "done", "text": "已完成"} for k, t in labels]
        if state in ("off", "stopping", "disconnected"):
            return [{"id": k, "title": t, "status": "waiting", "text": "等待中"} for k, t in labels]
        if state in ("allocating", "waiting_for_capacity", "allocation_unknown"):
            active_idx = 0
        elif state == "bootstrapping":
            active_idx = 2 if boot_stage == "engine" else 1
        else:
            # error 状态根据上次停留阶段标错
            err_idx = 2 if boot_stage == "engine" else (1 if boot_stage == "prepare" else 0)
            out = []
            for idx, (k, t) in enumerate(labels):
                if idx < err_idx:
                    out.append({"id": k, "title": t, "status": "done", "text": "已完成"})
                elif idx == err_idx:
                    out.append({"id": k, "title": t, "status": "error", "text": "失败"})
                else:
                    out.append({"id": k, "title": t, "status": "waiting", "text": "等待中"})
            return out

        out = []
        for idx, (k, t) in enumerate(labels):
            if idx < active_idx:
                out.append({"id": k, "title": t, "status": "done", "text": "已完成"})
            elif idx == active_idx:
                out.append(
                    {
                        "id": k,
                        "title": t,
                        "status": "active",
                        "text": "排队抢卡中" if state == "waiting_for_capacity" else "进行中",
                    }
                )
            else:
                out.append({"id": k, "title": t, "status": "waiting", "text": "等待中"})
        return out

    def invalidate_quota(self) -> None:
        self._quota = None
        self._quota_checked = 0.0

    def public_snapshot(self) -> dict[str, Any]:
        """构建前端「机器与额度」页所需的完整脱敏视图。"""
        h = self.handle
        aid = self._effective_account_id()
        end_ts = (
            float(h["disconnected_at"])
            if h.get("state") == "disconnected" and h.get("disconnected_at")
            else time.time()
        )
        uptime = max(0, int(end_ts - float(h.get("started_at") or end_ts))) if h.get("endpoint") else 0
        quota = dict(self._quota) if (self._quota and self._quota.get("account_id") in (None, aid)) else None

        start_bal = h.get("session_start_balance")
        cur_bal = quota.get("balance") if quota else None
        rate = quota.get("consumption_rate") if quota else None

        def _num(v: Any) -> float | None:
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None

        sb, cb, rt = _num(start_bal), _num(cur_bal), _num(rate)
        actual = max(0.0, round(sb - cb, 3)) if sb is not None and cb is not None and h.get("endpoint") else None
        estimated = round((uptime / 3600.0) * rt, 3) if h.get("endpoint") and uptime > 0 and rt is not None and rt > 0 else None

        state = h.get("state") or "off"
        boot_stage = h.get("boot_stage") or ""
        boot_steps = self._compute_boot_steps(state, boot_stage)

        return {
            "state": state,
            "boot_steps": boot_steps,
            "gpu": h.get("gpu") or "T4",
            "actual_gpu": h.get("actual_gpu") or "",
            "mode": h.get("mode") or "temporary",
            "endpoint": h.get("endpoint") or "",
            "colab_account": aid,
            "active_colab_account": self.creds.active_account_id,
            "started_at": h.get("started_at"),
            "ready_at": h.get("ready_at"),
            "stopped_at": h.get("stopped_at"),
            "stop_reason": h.get("stop_reason") or "",
            "error": h.get("error") or "",
            "message": h.get("message") or "",
            "memory_used": h.get("memory_used"),
            "memory_total": h.get("memory_total"),
            "gpu_strategy": h.get("gpu_strategy") or "single",
            "candidate_gpus": h.get("candidate_gpus") or [],
            "retry_attempt": h.get("retry_attempt") or 0,
            "retry_max": h.get("retry_max") or 0,
            "next_retry_at": h.get("next_retry_at"),
            "current_target_gpu": h.get("current_target_gpu") or "",
            "uptime": uptime,
            "last_activity": h.get("last_activity") or self.last_activity,
            "quota": quota,
            "session_cu_used": actual if actual is not None and actual > 0 else estimated,
            "logs": h.get("logs") or [],
            "gpu_catalog": COLAB_GPU_CATALOG,
            "model_version": h.get("model_version") or self._configured_model_version(),
            "model_versions": COLAB_MODEL_VERSIONS,
            "idle_timeout_minutes": int(
                self._db.get_app_settings().get("compute", {}).get("idle_timeout_minutes", 60)
            ),
            "active_task_count": self._db.count_active_tasks(),
        }

    # ---------------- Colab 隧道 HTTP 封装 ----------------

    async def _tun(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        account_id: str | None = None,
    ) -> Any:
        aid = self._effective_account_id(account_id)
        token = await self.creds.get_access_token(account_id=aid)
        for attempt in range(2):
            try:
                async with self._http_client_factory(timeout=60) as client:
                    resp = await client.request(
                        method,
                        COLAB_TUNNEL + path,
                        params={"authuser": "0", **(params or {})},
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Accept": "application/json",
                            "X-Colab-Client-Agent": "colab-cli",
                            **(headers or {}),
                        },
                    )
            except httpx.HTTPError as exc:
                raise ColabTunnelError(f"Colab 隧道网络异常: {exc}", kind="network") from exc

            if resp.status_code == 401 and attempt == 0:
                token = await self.creds.get_access_token(force=True, account_id=aid)
                continue
            if resp.status_code >= 400:
                raise _classify_http_error(resp.status_code, resp.text)
            cleaned = _strip_xssi(resp.text)
            try:
                return json.loads(cleaned) if cleaned.strip() else {}
            except ValueError as exc:
                raise ColabTunnelError("Colab 隧道返回无效 JSON", status_code=resp.status_code, kind="http") from exc

    async def _assignments(self, account_id: str | None = None) -> list[dict[str, Any]]:
        data = await self._tun("GET", "/tun/m/assignments", account_id=account_id)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return list(data.get("assignments") or [])
        return []

    async def gpus(self, account_id: str | None = None) -> dict[str, Any]:
        """查询当前 Colab 账号的剩余 CU 额度、实时耗电速率、活跃实例与可用 GPU。"""
        aid = self._effective_account_id(account_id)
        info = await self._tun("GET", "/tun/m/ccu-info", account_id=aid)
        if isinstance(info, list):
            info = dict(
                zip(
                    (
                        "currentBalance",
                        "consumptionRateHourly",
                        "assignmentsCount",
                        "eligibleGpus",
                        "unused4",
                        "unused5",
                        "eligibleTpus",
                    ),
                    info,
                )
            )
        eligible = [str(g).upper() for g in (info.get("eligibleGpus") or [])]
        quota_snapshot = {
            "balance": info.get("currentBalance"),
            "consumption_rate": info.get("consumptionRateHourly"),
            "assignments_count": info.get("assignmentsCount") or 0,
            "eligible_gpus": eligible,
            "account_id": aid,
            "updated_at": time.time(),
        }
        if aid == self._effective_account_id():
            self._quota = quota_snapshot
            self._quota_checked = time.monotonic()
        return {
            "gpus": [{"id": g, "name": g, "vram_gb": GPU_VRAM_GB.get(g, 16), "eligible": True} for g in eligible],
            "balance": info.get("currentBalance"),
            "consumption_rate": info.get("consumptionRateHourly"),
            "assignments_count": info.get("assignmentsCount") or 0,
            "cpu_available": True,
            "account_id": aid,
        }

    async def quota(self, *, force: bool = False) -> dict[str, Any] | None:
        aid = self._effective_account_id()
        same = self._quota is not None and self._quota.get("account_id") in (None, aid)
        if not force and same and (time.monotonic() - self._quota_checked) < 60:
            return dict(self._quota)
        async with self._quota_lock:
            same = self._quota is not None and self._quota.get("account_id") in (None, aid)
            if not force and same and (time.monotonic() - self._quota_checked) < 60:
                return dict(self._quota)
            if not self.creds.path_for(aid).is_file():
                return None
            try:
                await self.gpus(account_id=aid)
            except Exception as exc:
                log.warning("拉取 Colab CU 额度失败: %s", exc)
            return dict(self._quota) if (self._quota and self._quota.get("account_id") in (None, aid)) else None

    def _save_proxy(self, assignment: dict[str, Any]) -> None:
        p = assignment.get("runtimeProxyInfo") or {}
        if not p.get("url") or not p.get("token"):
            raise ColabError("Colab 实例缺少代理连接信息")
        self._save(
            endpoint=assignment["endpoint"],
            proxy_url=str(p["url"]).rstrip("/"),
            proxy_token=str(p["token"]),
            proxy_expires_at=time.time() + int(p.get("tokenExpiresInSeconds") or 3600),
        )

    async def _connection(self) -> tuple[str, str]:
        if not self.handle.get("endpoint"):
            raise ColabError("尚未申请 Colab GPU 实例")
        if self.handle.get("proxy_token") and float(self.handle.get("proxy_expires_at") or 0) > time.time() + 120:
            return str(self.handle["proxy_url"]), str(self.handle["proxy_token"])
        matched = next((a for a in await self._assignments() if a.get("endpoint") == self.handle["endpoint"]), None)
        if not matched:
            self._save(state="disconnected", error="Colab 运行时已回收或释放", memory_used=None, memory_total=None, disconnected_at=time.time())
            await self._event("disconnected", "Colab 运行时已回收或释放")
            raise ColabError("Colab 运行时已回收或释放")
        self._save_proxy(matched)
        return str(self.handle["proxy_url"]), str(self.handle["proxy_token"])

    # ---------------- 开机、抢卡、引导安装 GPT-SoVITS ----------------

    def reserve_start(
        self,
        gpu: str = "T4",
        mode: str = "temporary",
        account_id: str | None = None,
        *,
        gpu_strategy: str = "single",
        fallback_gpus: list[str] | str | None = None,
        min_vram_gb: float = 0,
        auto_retry: bool = False,
        max_retries: int | None = None,
        retry_interval: float | None = None,
    ) -> dict[str, Any]:
        if self.lifecycle_lock.locked() or self.handle.get("endpoint") or self.handle.get("state") in _ACTIVE_STATES:
            raise ColabError("机器正在运行或启动中，请勿重复申请")
        aid = normalize_colab_account_id(account_id) if account_id else self.creds.active_account_id
        policy = normalize_start_policy(
            gpu,
            gpu_strategy=gpu_strategy,
            fallback_gpus=fallback_gpus,
            min_vram_gb=min_vram_gb,
            auto_retry=auto_retry,
            max_retries=max_retries,
            retry_interval=retry_interval,
            min_retry_interval=self._min_retry_interval,
        )
        now = time.time()
        self.handle = {
            "state": "allocating",
            "gpu": policy["gpu"],
            "mode": mode if mode in ("temporary", "persistent") else "temporary",
            "colab_account": aid,
            "gpu_strategy": policy["gpu_strategy"],
            "candidate_gpus": policy["candidate_gpus"],
            "min_vram_gb": policy["min_vram_gb"],
            "retry_attempt": 0,
            "retry_max": policy["retry_max"],
            "retry_interval": policy["retry_interval"],
            "next_retry_at": None,
            "current_target_gpu": policy["gpu"],
            "started_at": now,
            "ready_at": None,
            "stopped_at": None,
            "stop_reason": "",
            "last_activity": now,
            "error": "",
            "message": "正在核对 Colab 账号额度与 GPU 可用性",
            "logs": [{"time": now, "state": "allocating", "message": "正在核对 Colab 账号额度与 GPU 可用性"}],
        }
        self.last_activity = now
        self._save()
        return self.public_snapshot()

    async def start(
        self,
        gpu: str = "T4",
        mode: str = "temporary",
        *,
        reserved: bool = False,
        account_id: str | None = None,
        gpu_strategy: str = "single",
        fallback_gpus: list[str] | str | None = None,
        min_vram_gb: float = 0,
        auto_retry: bool = False,
        max_retries: int | None = None,
        retry_interval: float | None = None,
    ) -> dict[str, Any]:
        if not reserved:
            self.reserve_start(
                gpu,
                mode,
                account_id=account_id,
                gpu_strategy=gpu_strategy,
                fallback_gpus=fallback_gpus,
                min_vram_gb=min_vram_gb,
                auto_retry=auto_retry,
                max_retries=max_retries,
                retry_interval=retry_interval,
            )
        async with self.lifecycle_lock:
            self._starting_task = asyncio.current_task()
            post_inflight = False
            try:
                aid = self._effective_account_id(account_id)
                primary_gpu = str(self.handle.get("gpu") or gpu).upper()
                strategy = self.handle.get("gpu_strategy") or gpu_strategy
                candidates_cfg = list(self.handle.get("candidate_gpus") or [primary_gpu])
                min_vram = float(self.handle.get("min_vram_gb") or 0)
                retry_max = int(self.handle.get("retry_max") or 0)
                retry_interval = float(self.handle.get("retry_interval") or 30.0)

                available = await self.gpus(account_id=aid)
                eligible_ids = [str(r["id"]).upper() for r in (available.get("gpus") or [])]
                if primary_gpu == "CPU":
                    candidates = ["CPU"]
                elif strategy == "single":
                    if eligible_ids and primary_gpu not in eligible_ids:
                        raise ColabTunnelError(f"当前账号可用 GPU 为 {'/'.join(eligible_ids)}，不含 {primary_gpu}", kind="http")
                    candidates = [primary_gpu]
                else:
                    candidates = [
                        g
                        for g in candidates_cfg
                        if (not eligible_ids or g in eligible_ids)
                        and (min_vram <= 0 or GPU_VRAM_GB.get(g, 0) >= min_vram)
                    ] or [primary_gpu]

                self._save(candidate_gpus=candidates, colab_account=aid, session_start_balance=available.get("balance"))
                baseline_rows = await self._assignments(account_id=aid)
                baseline_endpoints = {a.get("endpoint") for a in baseline_rows if isinstance(a, dict) and a.get("endpoint")}

                assigned = None
                target_gpu = candidates[0]
                # 自动轮询模式即使未开启循环排队，也至少把勾选的候选卡完整顺延尝试一遍
                effective_attempts = max(len(candidates), retry_max + 1) if strategy == "fallback" else (retry_max + 1)
                for attempt in range(effective_attempts):
                    target_gpu = candidates[attempt % len(candidates)]
                    req_id = str(uuid.uuid4())
                    params: dict[str, Any] = {"nbh": req_id.replace("-", "_").ljust(44, ".")}
                    if target_gpu != "CPU":
                        params.update(variant="GPU", accelerator=target_gpu)
                    self._save(gpu=target_gpu, current_target_gpu=target_gpu, retry_attempt=attempt, next_retry_at=None)
                    await self._event(
                        "allocating",
                        f"正在申请 Colab GPU 运行时（{target_gpu}）"
                        if attempt == 0
                        else f"第 {attempt + 1}/{effective_attempts} 次尝试申请 {target_gpu} 运行时",
                    )
                    post_inflight = False
                    try:
                        first = await self._tun("GET", "/tun/m/assign", params, account_id=aid)
                        if isinstance(first, dict) and first.get("endpoint"):
                            assigned = first
                        else:
                            if not isinstance(first, dict) or not first.get("token"):
                                raise _classify_assign_payload(first, is_post=False)
                            post_inflight = True
                            self._save(state="allocation_unknown")
                            assigned = await self._tun(
                                "POST",
                                "/tun/m/assign",
                                params,
                                {"X-Goog-Colab-Token": first["token"]},
                                account_id=aid,
                            )
                            if not isinstance(assigned, dict) or not assigned.get("endpoint"):
                                raise _classify_assign_payload(assigned, is_post=True)
                            post_inflight = False
                        break
                    except ColabTunnelError as exc:
                        if post_inflight or exc.kind in ("capacity", "network"):
                            try:
                                live_rows = await self._assignments(account_id=aid)
                            except ColabError:
                                live_rows = None
                            if live_rows is not None:
                                new_rows = [a for a in live_rows if a.get("endpoint") and a.get("endpoint") not in baseline_endpoints]
                                if new_rows and (new_rows[0].get("runtimeProxyInfo") or {}).get("url"):
                                    assigned = new_rows[0]
                                    post_inflight = False
                                    await self._event("allocating", f"远端对账发现已分配实例（{assigned.get('endpoint')}），直接接管")
                                    break
                                # 远端已明确确认没有创建孤儿实例，解除 allocation_unknown 锁定
                                post_inflight = False

                        if exc.kind in ("auth", "rate_limit", "quota", "http", "unknown") or attempt + 1 >= effective_attempts:
                            raise
                        next_gpu = candidates[(attempt + 1) % len(candidates)]
                        # 同轮顺延切换下一张不同候选卡时仅停顿 1 秒快速尝试，一轮试完再按 retry_interval 排队等待
                        is_same_round_switch = strategy == "fallback" and next_gpu != target_gpu and (attempt + 1) % len(candidates) != 0
                        delay = 1.0 if is_same_round_switch else max(0.0, retry_interval + float(self._jitter_fn(0.0, 2.0)))
                        self._save(
                            state="waiting_for_capacity",
                            retry_attempt=attempt + 1,
                            retry_max=effective_attempts,
                            next_retry_at=time.time() + delay,
                            current_target_gpu=next_gpu,
                        )
                        await self._event(
                            "waiting_for_capacity",
                            f"{target_gpu} 暂无空闲算力，立即顺延尝试候选卡 {next_gpu}..."
                            if is_same_round_switch
                            else f"{target_gpu} 暂无空闲算力，{int(round(delay))} 秒后重试（目标：{next_gpu}）",
                        )
                        await self._sleep(delay)

                self._save_proxy(assigned)
                self._save(boot_stage="prepare")
                await self._event("bootstrapping", f"Colab {target_gpu} 已开机，等待 Jupyter 通道就绪并部署官方 GPT-SoVITS...")
                # 新分配的 Colab 运行时网关需 2-3 秒冷启动，避免首次连接瞬断
                await self._sleep(2.5)

                bootstrap_code = self._read_bootstrap_script()
                drive_cache = await self._resolve_drive_cache()
                model_version = self._configured_model_version()
                cfg: dict[str, Any] = {"cpu": target_gpu == "CPU", "model_version": model_version}
                if drive_cache:
                    cfg["drive_cache"] = drive_cache
                self._save(boot_stage="engine", model_version=model_version)
                await self._event(
                    "bootstrapping",
                    f"已关联 Google Drive 环境加速包，正在部署官方 GPT-SoVITS {model_version}..."
                    if drive_cache
                    else f"正在安装 Python 3.10 独立环境与官方 GPT-SoVITS {model_version} 权重...",
                )

                async def _on_stream_line(line: str) -> None:
                    text = line.strip()
                    if text.startswith("GPT-SoVITS Studio:"):
                        await self._event(None, text[len("GPT-SoVITS Studio:") :].strip())

                payload_b64 = base64.b64encode(json.dumps(cfg).encode("utf-8")).decode("ascii")
                res = await self.execute(
                    f"{bootstrap_code}\nimport base64 as _b64, json as _json\n"
                    f"_studio_cfg = _json.loads(_b64.b64decode({payload_b64!r}))\n"
                    "try:\n    bootstrap(_studio_cfg)\nfinally:\n    _studio_cfg.clear()\n",
                    timeout=1500,
                    on_stdout_line=_on_stream_line,
                )
                if res.get("executionError"):
                    err_info = res["executionError"]
                    raise ColabError(f"Colab 安装启动 GPT-SoVITS 失败：{err_info.get('value') or err_info.get('name')}")

                ready_line = next(
                    (line for line in res["stdout"].splitlines() if line.startswith("STUDIO_SOVITS_READY:")),
                    None,
                )
                if not ready_line:
                    raise ColabError("GPT-SoVITS 就绪探测未返回确认信号，请查看运行日志")
                info = json.loads(ready_line[len("STUDIO_SOVITS_READY:") :])
                ready_ts = time.time()
                self.last_activity = ready_ts
                self._loaded_gpt = ""
                self._loaded_sovits = ""
                self._save(
                    actual_gpu=info.get("gpu") or target_gpu,
                    model_version=info.get("model_version") or model_version,
                    memory_used=info.get("memory_used"),
                    memory_total=info.get("memory_total"),
                    ready_at=ready_ts,
                    last_activity=ready_ts,
                    error="",
                    next_retry_at=None,
                )
                try:
                    await asyncio.wait_for(self.quota(force=True), timeout=8)
                except Exception:
                    pass
                active_ver = info.get("model_version") or model_version
                await self._event("ready", f"GPT-SoVITS {active_ver} 推理服务已就绪（{info.get('gpu') or target_gpu}，FP16 已开启）")
                return self.public_snapshot()
            except BaseException as exc:
                state = "allocation_unknown" if (post_inflight and not self.handle.get("endpoint")) else "error"
                raw_msg = str(exc).strip()
                msg = "已取消开机" if isinstance(exc, asyncio.CancelledError) else (raw_msg or f"{type(exc).__name__}（通道连接或执行异常）")
                log.exception("Colab 开机/部署失败: %s", msg)
                self._save(next_retry_at=None, error=msg)
                await self._event(state, msg)
                raise
            finally:
                self._starting_task = None

    async def stop(self, *, reason: str = "", trigger: str = "manual") -> dict[str, Any]:
        starting = self._starting_task
        if starting and starting is not asyncio.current_task() and not starting.done():
            starting.cancel()
            await asyncio.gather(starting, return_exceptions=True)

        async with self.lifecycle_lock:
            reason_text = reason or ("空闲超时自动关机" if trigger == "idle_watchdog" else "手动关机释放")
            endpoint = self.handle.get("endpoint")
            if endpoint:
                await self._event("stopping", f"正在释放 Colab 运行时（{reason_text}）...")
                try:
                    rows = await self._assignments()
                    if any(a.get("endpoint") == endpoint for a in rows):
                        path = "/tun/m/unassign/" + quote(endpoint, safe="")
                        conf = await self._tun("GET", path)
                        if conf.get("token"):
                            await self._tun("POST", path, headers={"X-Goog-Colab-Token": conf["token"]})
                except Exception as exc:
                    log.warning("释放 Colab 实例时出现警告: %s", exc)

            prev_logs = (self.handle.get("logs") or [])[-180:]
            self.handle = {
                "state": "off",
                "gpu": self.handle.get("gpu") or "T4",
                "mode": self.handle.get("mode") or "temporary",
                "colab_account": self.creds.active_account_id,
                "stopped_at": time.time(),
                "stop_reason": reason_text,
                "logs": prev_logs,
            }
            self._loaded_gpt = ""
            self._loaded_sovits = ""
            await self._event("off", f"Colab 运行时已释放（{reason_text}）")
            try:
                await asyncio.wait_for(self.quota(force=True), timeout=8)
            except Exception:
                pass
            return self.public_snapshot()

    async def reset(self) -> dict[str, Any]:
        """清理账号下残留实例并重置本地运行状态为未启动。"""
        async with self.lifecycle_lock:
            try:
                rows = await self._assignments()
                for a in rows:
                    ep = a.get("endpoint")
                    if ep:
                        path = "/tun/m/unassign/" + quote(ep, safe="")
                        c = await self._tun("GET", path)
                        if c.get("token"):
                            await self._tun("POST", path, headers={"X-Goog-Colab-Token": c["token"]})
            except Exception:
                pass
            prev_logs = (self.handle.get("logs") or [])[-180:]
            self.handle = {
                "state": "off",
                "gpu": self.handle.get("gpu") or "T4",
                "mode": self.handle.get("mode") or "temporary",
                "colab_account": self.creds.active_account_id,
                "stopped_at": time.time(),
                "stop_reason": "已完成状态复位与残留清理",
                "logs": prev_logs,
            }
            await self._event("off", "已完成状态复位与残留清理")
            return self.public_snapshot()

    def reserve_restart(self) -> dict[str, Any]:
        """校验当前存在已开机实例并立即占位进入部署阶段，防止重复点击。"""
        if not self.handle.get("endpoint"):
            raise ColabError("当前没有已开机的 Colab 实例，请先申请开机")
        if self.handle.get("state") in ("assigning", "bootstrapping", "stopping"):
            raise ColabError("当前已有开机或部署流程正在进行中，请稍候")
        self._save(state="bootstrapping", boot_stage="engine", error="", message="准备在当前 GPU 上部署/重启 GPT-SoVITS...")
        return self.public_snapshot()

    async def restart_sovits(self, *, reserved: bool = False, model_version: str | None = None) -> dict[str, Any]:
        """在已开机的 Colab GPU 上重新部署或切换底模版本并重启 GPT-SoVITS 推理进程（不关机重抢卡）。"""
        if not reserved:
            self.reserve_restart()
        async with self.lifecycle_lock:
            self._starting_task = asyncio.current_task()
            try:
                target_ver = model_version if model_version in VALID_MODEL_VERSIONS else self._configured_model_version()
                self._save(boot_stage="engine", error="", model_version=target_ver)
                await self._event("bootstrapping", f"正在当前 Colab GPU 上部署/切换 GPT-SoVITS {target_ver} 引擎...")
                code = self._read_bootstrap_script()
                drive_cache = await self._resolve_drive_cache()
                restart_cfg: dict[str, Any] = {"model_version": target_ver}
                if drive_cache:
                    restart_cfg["drive_cache"] = drive_cache

                async def _on_line(line: str) -> None:
                    text = line.strip()
                    if text.startswith("GPT-SoVITS Studio:"):
                        await self._event(None, text[len("GPT-SoVITS Studio:") :].strip())

                payload_b64 = base64.b64encode(json.dumps(restart_cfg).encode("utf-8")).decode("ascii")
                res = await self.execute(
                    f"{code}\nimport base64 as _b64, json as _json\n"
                    f"_studio_cfg = _json.loads(_b64.b64decode({payload_b64!r}))\n"
                    "try:\n    restart_sovits(_studio_cfg)\nfinally:\n    _studio_cfg.clear()\n",
                    timeout=1500,
                    on_stdout_line=_on_line,
                )
                if res.get("executionError"):
                    err = res["executionError"]
                    raise ColabError(f"部署/重启 GPT-SoVITS 失败：{err.get('value') or err.get('name')}")
                ready_line = next(
                    (line for line in res["stdout"].splitlines() if line.startswith("STUDIO_SOVITS_READY:")),
                    None,
                )
                if not ready_line:
                    raise ColabError("GPT-SoVITS 就绪探测未返回确认信号，请查看运行日志")
                info = json.loads(ready_line[len("STUDIO_SOVITS_READY:") :])
                ready_ts = time.time()
                self.last_activity = ready_ts
                self._loaded_gpt = ""
                self._loaded_sovits = ""
                active_ver = info.get("model_version") or target_ver
                self._save(
                    actual_gpu=info.get("gpu") or self.handle.get("actual_gpu") or self.handle.get("gpu"),
                    model_version=active_ver,
                    memory_used=info.get("memory_used"),
                    memory_total=info.get("memory_total"),
                    ready_at=ready_ts,
                    last_activity=ready_ts,
                    error="",
                )
                try:
                    await asyncio.wait_for(self.quota(force=True), timeout=8)
                except Exception:
                    pass
                await self._event("ready", f"GPT-SoVITS {active_ver} 推理服务已就绪（{info.get('gpu') or self.handle.get('gpu')}，FP16 已开启）")
                return self.public_snapshot()
            except BaseException as exc:
                raw_msg = str(exc).strip()
                msg = "已取消部署" if isinstance(exc, asyncio.CancelledError) else (raw_msg or f"{type(exc).__name__}（部署异常）")
                log.exception("Colab 重新部署/重启 GPT-SoVITS 失败: %s", msg)
                self._save(error=msg)
                await self._event("error", msg)
                raise
            finally:
                self._starting_task = None

    async def status(self, *, refresh_quota: bool = False) -> dict[str, Any]:
        """返回完整状态并按 TTL 刷新远端显存与 CU 额度。"""
        if self.handle.get("endpoint") and (time.monotonic() - self._status_checked) > 15 and not self._status_lock.locked():
            async with self._status_lock:
                self._status_checked = time.monotonic()
                try:
                    matched = next((a for a in await self._assignments() if a.get("endpoint") == self.handle["endpoint"]), None)
                    if not matched:
                        self._save(state="disconnected", error="Colab 运行时已被回收或关闭", memory_used=None, memory_total=None, disconnected_at=time.time())
                        await self._event("disconnected", "Colab 运行时已被回收或关闭")
                    else:
                        self._save_proxy(matched)
                        if self.handle.get("state") == "ready" and not self.kernel_lock.locked() and (time.monotonic() - self._health_checked) > 30:
                            self._health_checked = time.monotonic()
                            try:
                                probe = await self.execute(
                                    "import json,subprocess; out=subprocess.getoutput('nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits'); print('GSV_MEM:'+out)",
                                    timeout=15,
                                    activity=False,
                                )
                                line = next((x[8:] for x in probe["stdout"].splitlines() if x.startswith("GSV_MEM:")), "")
                                if "," in line:
                                    u, t = line.splitlines()[0].split(",")
                                    self._save(memory_used=int(float(u.strip())) * 1024**2, memory_total=int(float(t.strip())) * 1024**2)
                            except Exception:
                                pass
                except Exception:
                    pass

        aid = self._effective_account_id()
        if self.creds.path_for(aid).is_file() and (refresh_quota or self._quota is None or (time.monotonic() - self._quota_checked) > 60):
            try:
                await asyncio.wait_for(self.quota(force=refresh_quota), timeout=8)
            except Exception:
                pass
        return self.public_snapshot()

    # ---------------- Jupyter Kernel WebSocket 协议 ----------------

    @staticmethod
    def pack(message: dict[str, Any]) -> bytes:
        body = json.dumps(message).encode("utf-8")
        return struct.pack(">III", 2, 12, 12 + len(body)) + body

    @staticmethod
    def unpack(raw: bytes | str) -> dict[str, Any]:
        if isinstance(raw, str):
            return json.loads(raw)
        if len(raw) < 8:
            raise ColabError("无效 Jupyter 帧")
        count = int.from_bytes(raw[:4], "big")
        offsets = struct.unpack(">" + "I" * count, raw[4 : 4 * (count + 1)])
        return json.loads(raw[offsets[0] : offsets[1] if count > 1 else len(raw)])

    async def execute(
        self,
        code: str,
        *,
        timeout: float = 180,
        activity: bool = True,
        on_stdout_line: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        async with self.kernel_lock:
            if activity:
                self.touch_activity(persist=False)
            url, token = await self._connection()
            params = {"colab-runtime-proxy-token": token, "authuser": "0"}
            headers = {"X-Colab-Client-Agent": "colab-cli", "X-Colab-Runtime-Proxy-Token": token}

            # 连接 Jupyter 内核（带冷启动 3 次退避重试）
            kernel = self.handle.get("kernel_id")
            last_conn_err: Exception | None = None
            for attempt in range(3):
                try:
                    async with self._http_client_factory(timeout=30) as client:
                        if kernel:
                            r = await client.get(f"{url}/api/kernels/{quote(str(kernel), safe='')}", params=params, headers=headers)
                            if r.status_code == 404:
                                kernel = None
                            elif r.status_code != 200:
                                raise ColabError(f"查询内核失败（HTTP {r.status_code}）")
                        if not kernel:
                            r = await client.get(f"{url}/api/kernels", params=params, headers=headers)
                            if r.status_code != 200:
                                raise ColabError(f"获取内核列表失败（HTTP {r.status_code}）")
                            kernels = r.json()
                            if kernels:
                                kernel = kernels[0]["id"]
                            else:
                                r = await client.post(f"{url}/api/kernels", json={"name": "python3"}, params=params, headers=headers)
                                if r.status_code not in (200, 201):
                                    raise ColabError(f"创建 Colab Jupyter 内核失败（HTTP {r.status_code}）")
                                kernel = r.json()["id"]
                            self._save(kernel_id=kernel)
                    last_conn_err = None
                    break
                except Exception as exc:
                    last_conn_err = exc
                    if attempt < 2:
                        await self._sleep(2.0 * (attempt + 1))
            if last_conn_err is not None:
                raise ColabError(f"连接 Colab Jupyter 内核失败：{last_conn_err or type(last_conn_err).__name__}") from last_conn_err

            session, msgid = uuid.uuid4().hex, uuid.uuid4().hex
            msg = {
                "header": {
                    "msg_id": msgid,
                    "session": session,
                    "username": "gpt-sovits-studio",
                    "date": datetime.now(timezone.utc).isoformat(),
                    "msg_type": "execute_request",
                    "version": "5.3",
                },
                "parent_header": {},
                "metadata": {},
                "channel": "shell",
                "content": {
                    "code": code,
                    "silent": False,
                    "store_history": False,
                    "user_expressions": {},
                    "allow_stdin": False,
                    "stop_on_error": True,
                },
            }
            ws_url = (
                url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
                + f"/api/kernels/{quote(str(kernel), safe='')}/channels?"
                + urlencode({**params, "session_id": session})
            )

            stdout, stderr, error, reply, idle = [], [], None, False, False
            line_buf = ""
            async with asyncio.timeout(timeout):
                async with connect(ws_url, additional_headers=headers, open_timeout=45, ping_interval=20, ping_timeout=30, max_size=None) as ws:
                    await ws.send(self.pack(msg))
                    async for raw in ws:
                        m = self.unpack(raw)
                        if (m.get("parent_header") or {}).get("msg_id") != msgid:
                            continue
                        kind = (m.get("header") or {}).get("msg_type")
                        c = m.get("content") or {}
                        if kind == "stream":
                            chunk = c.get("text", "")
                            if c.get("name") == "stderr":
                                stderr.append(chunk)
                            else:
                                stdout.append(chunk)
                                if on_stdout_line and chunk:
                                    line_buf += chunk
                                    while "\n" in line_buf:
                                        one, line_buf = line_buf.split("\n", 1)
                                        r = on_stdout_line(one)
                                        if inspect.isawaitable(r):
                                            await r
                        elif kind in ("execute_result", "display_data"):
                            stdout.append(str(c.get("data", {}).get("text/plain", "")) + "\n")
                        elif kind == "error":
                            error = {"name": c.get("ename"), "value": c.get("evalue")}
                        elif kind == "execute_reply":
                            reply = True
                            if c.get("status") == "error":
                                error = {"name": c.get("ename"), "value": c.get("evalue")}
                        elif kind == "status" and c.get("execution_state") == "idle":
                            idle = True
                        if reply and idle:
                            break
            return {"stdout": "".join(stdout), "stderr": "".join(stderr), "executionError": error}

    # ---------------- 经由 Colab 隧道直接调用 GPT-SoVITS TTS ----------------

    async def synthesize_tts(
        self,
        *,
        ref_audio_bytes: bytes,
        ref_audio_ext: str,
        snapshot: dict[str, Any],
        aux_ref_audio_list: list[tuple[bytes, str]] | None = None,
        gpt_weights_bytes: bytes | None = None,
        sovits_weights_bytes: bytes | None = None,
    ) -> bytes:
        """把主/辅助参考音频送到 Colab 本机缓存并直接调用 127.0.0.1:9880/tts 返回 WAV 字节（无需公网域名）。"""
        if self.handle.get("state") != "ready":
            raise ColabError("Colab 运行时尚未就绪")

        ref_b64 = base64.b64encode(ref_audio_bytes).decode("ascii")
        ref_name = f"ref_{uuid.uuid4().hex[:10]}{ref_audio_ext or '.wav'}"
        aux_payloads: list[tuple[str, str]] = []
        for idx, (ab, aext) in enumerate((aux_ref_audio_list or [])[:4]):
            if ab:
                aux_payloads.append(
                    (f"aux_{uuid.uuid4().hex[:8]}_{idx}{aext or '.wav'}", base64.b64encode(ab).decode("ascii"))
                )

        gpt_key = str(snapshot.get("gpt_weights_key") or "")
        sovits_key = str(snapshot.get("sovits_weights_key") or "")

        # 可选同步自定义权重到 Colab（优先复用 Colab 本地缓存，缺失时分片上传）
        if gpt_key and gpt_key != self._loaded_gpt:
            fname = Path(gpt_key).name
            remote_p = f"/content/GPTSoVITSStudio/cache/trained/{fname}"
            if gpt_weights_bytes:
                exists_res = await self.execute(
                    f"from pathlib import Path; print('EXISTS' if Path({remote_p!r}).is_file() else 'MISS')",
                    timeout=20,
                )
                if "EXISTS" not in exists_res.get("stdout", ""):
                    await self._upload_bytes_chunked(remote_p, gpt_weights_bytes)
            sync_code = (
                "import requests\n"
                f"r = requests.get('http://127.0.0.1:9880/set_gpt_weights', params={{'weights_path': {remote_p!r}}}, timeout=120)\n"
                "r.raise_for_status()\n"
            )
            res = await self.execute(sync_code, timeout=180)
            if res.get("executionError"):
                raise ColabError(f"加载自定义 GPT 权重失败：{res['executionError']}")
            self._loaded_gpt = gpt_key

        if sovits_key and sovits_key != self._loaded_sovits:
            fname = Path(sovits_key).name
            remote_p = f"/content/GPTSoVITSStudio/cache/trained/{fname}"
            if sovits_weights_bytes:
                exists_res = await self.execute(
                    f"from pathlib import Path; print('EXISTS' if Path({remote_p!r}).is_file() else 'MISS')",
                    timeout=20,
                )
                if "EXISTS" not in exists_res.get("stdout", ""):
                    await self._upload_bytes_chunked(remote_p, sovits_weights_bytes)
            sync_code = (
                "import requests\n"
                f"r = requests.get('http://127.0.0.1:9880/set_sovits_weights', params={{'weights_path': {remote_p!r}}}, timeout=120)\n"
                "r.raise_for_status()\n"
            )
            res = await self.execute(sync_code, timeout=180)
            if res.get("executionError"):
                raise ColabError(f"加载自定义 SoVITS 权重失败：{res['executionError']}")
            self._loaded_sovits = sovits_key

        tts_payload: dict[str, Any] = {
            "text": snapshot["text"],
            "text_lang": snapshot.get("text_lang", "zh"),
            "prompt_text": snapshot.get("prompt_text", ""),
            "prompt_lang": snapshot.get("prompt_lang", "zh"),
            "top_k": int(snapshot.get("top_k", 15)),
            "top_p": float(snapshot.get("top_p", 1.0)),
            "temperature": float(snapshot.get("temperature", 1.0)),
            "repetition_penalty": float(snapshot.get("repetition_penalty", 1.35)),
            "text_split_method": snapshot.get("text_split_method", "cut5"),
            "batch_size": max(1, int(snapshot.get("batch_size", 1))),
            "batch_threshold": 0.75,
            "split_bucket": True,
            "parallel_infer": True,
            "use_cuda_graph": True,
            "speed_factor": float(snapshot.get("speed_factor", 1.0)),
            "fragment_interval": 0.3,
            "seed": int(snapshot.get("seed", -1)),
            "media_type": "wav",
            "streaming_mode": False,
        }
        if snapshot.get("sample_steps"):
            tts_payload["sample_steps"] = int(snapshot["sample_steps"])

        remote_code = (
            "import base64, json, requests\n"
            "from pathlib import Path\n"
            "cache_dir = Path('/content/GPTSoVITSStudio/cache')\n"
            "cache_dir.mkdir(parents=True, exist_ok=True)\n"
            f"ref_path = cache_dir / {ref_name!r}\n"
            f"ref_path.write_bytes(base64.b64decode({ref_b64!r}))\n"
            "aux_paths = []\n"
            f"for _aname, _ab64 in {aux_payloads!r}:\n"
            "    _ap = cache_dir / _aname\n"
            "    _ap.write_bytes(base64.b64decode(_ab64))\n"
            "    aux_paths.append(_ap)\n"
            f"payload = {tts_payload!r}\n"
            "payload['ref_audio_path'] = str(ref_path)\n"
            "if aux_paths:\n"
            "    payload['aux_ref_audio_paths'] = [str(p) for p in aux_paths]\n"
            "try:\n"
            "    resp = requests.post('http://127.0.0.1:9880/tts', json=payload, timeout=240)\n"
            "    if resp.status_code >= 400:\n"
            "        raise RuntimeError(f'api_v2 错误 ({resp.status_code}): {resp.text[:300]}')\n"
            "    print('GSV_WAV_B64:' + base64.b64encode(resp.content).decode('ascii'))\n"
            "finally:\n"
            "    ref_path.unlink(missing_ok=True)\n"
            "    for _ap in aux_paths:\n"
            "        _ap.unlink(missing_ok=True)\n"
        )
        res = await self.execute(remote_code, timeout=300)
        if res.get("executionError"):
            err = res["executionError"]
            raise ColabError(f"Colab GPT-SoVITS 推理报错：{err.get('value') or err.get('name')}")
        b64_line = next((x[len("GSV_WAV_B64:") :] for x in res["stdout"].splitlines() if x.startswith("GSV_WAV_B64:")), None)
        if not b64_line:
            raise ColabError("Colab 推理未返回有效 WAV 数据")
        wav_bytes = base64.b64decode(b64_line)
        self.touch_activity(persist=True)
        return wav_bytes

    # ---------------- 大文件分片隧道传输、自动语音打标与一键微调训练 ----------------

    async def _upload_bytes_chunked(self, remote_path: str, data: bytes, chunk_size: int = 3 * 1024 * 1024) -> None:
        """按 3MB 分片将音频或权重安全写入 Colab 磁盘，防止单帧 WebSocket 消息过大。"""
        init_res = await self.execute(
            "from pathlib import Path\n"
            f"p = Path({remote_path!r})\n"
            "p.parent.mkdir(parents=True, exist_ok=True)\n"
            "p.write_bytes(b'')\n",
            timeout=30,
        )
        if init_res.get("executionError"):
            raise ColabError(f"初始化远端文件失败：{init_res['executionError']}")
        for offset in range(0, len(data), chunk_size):
            b64 = base64.b64encode(data[offset : offset + chunk_size]).decode("ascii")
            res = await self.execute(
                "import base64\n"
                f"with open({remote_path!r}, 'ab') as fh:\n"
                f"    fh.write(base64.b64decode({b64!r}))\n",
                timeout=90,
            )
            if res.get("executionError"):
                raise ColabError(f"分片传输至 Colab 失败：{res['executionError']}")

    async def _download_file_chunked(self, remote_path: str, chunk_size: int = 4 * 1024 * 1024) -> bytes:
        """从 Colab 分片读回训练权重文件（用于未授权 Google Drive 时的本地/S3 归档）。"""
        size_res = await self.execute(
            f"from pathlib import Path; print('FSIZE:' + str(Path({remote_path!r}).stat().st_size))",
            timeout=30,
        )
        size_line = next((x[6:] for x in size_res.get("stdout", "").splitlines() if x.startswith("FSIZE:")), "")
        total = int(size_line) if size_line.isdigit() else 0
        if total <= 0:
            raise ColabError(f"无法读取远端产物大小：{remote_path}")
        buf = bytearray()
        for offset in range(0, total, chunk_size):
            res = await self.execute(
                "import base64\n"
                f"with open({remote_path!r}, 'rb') as fh:\n"
                f"    fh.seek({offset})\n"
                f"    print('FCHUNK:' + base64.b64encode(fh.read({chunk_size})).decode('ascii'))\n",
                timeout=120,
            )
            if res.get("executionError"):
                raise ColabError(f"分片回传权重失败：{res['executionError']}")
            line = next((x[7:] for x in res.get("stdout", "").splitlines() if x.startswith("FCHUNK:")), "")
            if line:
                buf.extend(base64.b64decode(line))
        return bytes(buf)

    async def transcribe_audio(self, *, audio_bytes: bytes, ext: str = ".wav", lang: str = "zh") -> str:
        """调用 Colab GPU 上的 Whisper-small 精准识别参考音频文字。"""
        if not self.handle.get("endpoint") or self.handle.get("state") not in ("ready", "bootstrapping"):
            raise ColabError("请先启动 Colab GPU 实例后再使用自动语音识别")
        train_code = self._read_train_script()
        remote_p = f"/content/GPTSoVITSStudio/cache/asr_{uuid.uuid4().hex[:8]}{ext or '.wav'}"
        await self._upload_bytes_chunked(remote_p, audio_bytes)
        code = (
            f"{train_code}\n"
            "import json as _json\n"
            "from pathlib import Path as _Path\n"
            "try:\n"
            f"    _res = transcribe_wav_files([{remote_p!r}], lang={lang!r})\n"
            f"    print('STUDIO_ASR_TEXT:' + _json.dumps(_res.get({remote_p!r}, ''), ensure_ascii=False))\n"
            "finally:\n"
            f"    _Path({remote_p!r}).unlink(missing_ok=True)\n"
        )
        res = await self.execute(code, timeout=180)
        if res.get("executionError"):
            err = res["executionError"]
            raise ColabError(f"自动语音识别失败：{err.get('value') or err.get('name')}")
        line = next((x[len("STUDIO_ASR_TEXT:") :] for x in res["stdout"].splitlines() if x.startswith("STUDIO_ASR_TEXT:")), None)
        if line is None:
            raise ColabError("自动语音识别未返回文本")
        self.touch_activity(persist=True)
        return str(json.loads(line)).strip()

    async def run_voice_training(
        self,
        *,
        exp_name: str,
        audio_bytes: bytes,
        audio_ext: str = ".wav",
        lang: str = "zh",
        model_version: str = "v2ProPlus",
        sovits_epochs: int = 8,
        gpt_epochs: int = 15,
        denoise: bool = True,
        manual_prompt_text: str = "",
        drive_models: dict[str, Any] | None = None,
        on_log: Callable[[str, int, str], Any] | None = None,
    ) -> dict[str, Any]:
        """在在线 Colab GPU 上执行专属声音一键微调，并在结束后自动恢复推理服务。"""
        if not self.handle.get("endpoint") or self.handle.get("state") != "ready":
            raise ColabError("请先确保 Colab GPU 处于就绪状态后再开始微调训练")

        async with self.lifecycle_lock:
            bootstrap_code = self._read_bootstrap_script()
            train_code = self._read_train_script()
            remote_audio = f"/content/GPTSoVITSStudio/cache/train_src_{uuid.uuid4().hex[:8]}{audio_ext or '.wav'}"

            async def _emit_log(stage: str, progress: int, msg: str) -> None:
                if on_log:
                    r = on_log(stage, progress, msg)
                    if inspect.isawaitable(r):
                        await r

            await _emit_log("prepare", 2, "正在暂停在线推理进程以释放全部 GPU 显存用于微调...")
            await self.execute(f"{bootstrap_code}\nstop_sovits()\n", timeout=60)
            await _emit_log("prepare", 4, f"正在上传完整人声素材至 Colab GPU（{round(len(audio_bytes) / 1048576, 2)} MB）...")
            await self._upload_bytes_chunked(remote_audio, audio_bytes)

            cfg: dict[str, Any] = {
                "exp_name": exp_name,
                "audio_path": remote_audio,
                "lang": lang,
                "model_version": model_version,
                "sovits_epochs": sovits_epochs,
                "gpt_epochs": gpt_epochs,
                "denoise": denoise,
                "manual_prompt_text": manual_prompt_text,
            }
            if drive_models:
                cfg["drive_models"] = drive_models
            payload_b64 = base64.b64encode(json.dumps(cfg, ensure_ascii=False).encode("utf-8")).decode("ascii")

            async def _on_train_line(line: str) -> None:
                s = line.strip()
                if s.startswith("STUDIO_TRAIN_LOG:"):
                    try:
                        ev = json.loads(s[len("STUDIO_TRAIN_LOG:") :])
                        await _emit_log(ev.get("stage", "train"), int(ev.get("progress", 0)), ev.get("message", ""))
                    except Exception:
                        pass

            try:
                res = await self.execute(
                    f"{train_code}\nimport base64 as _b64, json as _json\n"
                    f"from pathlib import Path as _Path\n"
                    f"_tcfg = _json.loads(_b64.b64decode({payload_b64!r}))\n"
                    "try:\n    run_voice_training(_tcfg)\nfinally:\n"
                    "    _tcfg.clear()\n"
                    f"    _Path({remote_audio!r}).unlink(missing_ok=True)\n",
                    timeout=1800,
                    on_stdout_line=_on_train_line,
                )
                if res.get("executionError"):
                    err = res["executionError"]
                    raise ColabError(f"微调训练失败：{err.get('value') or err.get('name')}")
                done_line = next(
                    (x[len("STUDIO_TRAIN_DONE:") :] for x in res["stdout"].splitlines() if x.startswith("STUDIO_TRAIN_DONE:")),
                    None,
                )
                if not done_line:
                    raise ColabError("微调训练未返回产物清单，请查看训练日志")
                result = json.loads(done_line)

                # 若未通过 Drive 直传，分片回传产物交由控制面存入当前存储后端
                if not result.get("uploaded_drive"):
                    await _emit_log("export", 97, "正在将专属微调权重回传至控制面存储...")
                    result["sovits_bytes"] = await self._download_file_chunked(result["sovits_path"])
                    result["gpt_bytes"] = await self._download_file_chunked(result["gpt_path"])
                self.touch_activity(persist=True)
                return result
            finally:
                # 无论训练成功还是失败，自动重新拉起推理服务恢复可用
                try:
                    target_ver = self._configured_model_version()
                    await self.execute(
                        f"{bootstrap_code}\nstart_sovits(cpu=False, model_version={target_ver!r})\n",
                        timeout=300,
                    )
                    self._loaded_gpt = ""
                    self._loaded_sovits = ""
                except Exception as rec_exc:
                    log.warning("训练结束后自动恢复推理进程出现警告: %s", rec_exc)
