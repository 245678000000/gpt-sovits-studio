import React, { useEffect, useMemo, useState } from "react";
import {
  Check,
  FolderSearch,
  HardDrive,
  ListChecks,
  Power,
  PowerOff,
  RefreshCw,
  RotateCcw,
  Terminal,
  Zap,
} from "lucide-react";
import { api, formatBytes, formatDurationClock, formatTime } from "../api";
import { TaskStatusBadge, TierBadge } from "../components/StatusBadge";

const STATE_META = {
  off: { badge: "未启动", title: "等待选择 GPU", dot: "bg-neutral-400" },
  allocating: { badge: "正在申请", title: "正在向 Colab 申请 GPU...", dot: "bg-amber-500 animate-pulse" },
  waiting_for_capacity: { badge: "排队抢卡中", title: "暂无空闲算力，自动重试中...", dot: "bg-amber-500 animate-pulse" },
  bootstrapping: { badge: "部署引擎中", title: "正在安装并启动 GPT-SoVITS...", dot: "bg-orange-500 animate-pulse" },
  ready: { badge: "运行中", title: "GPT-SoVITS 推理服务已就绪", dot: "bg-emerald-500 animate-pulse" },
  stopping: { badge: "正在关机", title: "正在释放 Colab 算力...", dot: "bg-amber-500 animate-pulse" },
  disconnected: { badge: "连接中断", title: "Colab 运行时已断开或被回收", dot: "bg-red-500" },
  error: { badge: "启动异常", title: "请查看运行日志或复位重试", dot: "bg-red-500" },
  allocation_unknown: { badge: "待核对", title: "状态未知，请点「复位清理」", dot: "bg-red-500" },
};

/**
 * 机器与额度控制台（全面借鉴 Drawing Studio 极简直观交互）：
 * - 左上：机器状态 + 2x2 核心指标（剩余 CU / 实时耗电 / 运行时长 / 任务队列）+ 显存条
 * - 左下：运行配置（Colab 算力账号下拉 / GPU 型号 / 临时与持久大卡片 / 抢卡策略 / 通栏申请开机）
 * - 右侧：实时运行日志 + 云端模型目录（Google Drive / S3 models/）
 */
export function ComputePage({
  colab,
  oauthStatus,
  compute,
  activeTasks = [],
  models,
  onRefreshColab,
  onRefreshModels,
  onGoSettings,
  notify,
}) {
  const accounts = oauthStatus?.colab_accounts || [];
  const activeAccountId = colab?.active_colab_account || oauthStatus?.active_colab_account || "default";

  const [selectedAccount, setSelectedAccount] = useState(activeAccountId);
  const [selectedGpu, setSelectedGpu] = useState(colab?.gpu || "T4");
  const [mode, setMode] = useState(colab?.mode || "temporary");
  const [gpuStrategy, setGpuStrategy] = useState(colab?.gpu_strategy || "single");
  const [minVramGb, setMinVramGb] = useState(0);
  const [fallbackSelection, setFallbackSelection] = useState(["T4", "L4", "A100", "G4"]);
  const [autoRetry, setAutoRetry] = useState(false);
  const [maxRetries, setMaxRetries] = useState(20);
  const [retryInterval, setRetryInterval] = useState(30);
  const [nowSec, setNowSec] = useState(() => Math.floor(Date.now() / 1000));

  const [busy, setBusy] = useState(false);
  const [refreshingQuota, setRefreshingQuota] = useState(false);
  const [scanning, setScanning] = useState(false);

  useEffect(() => {
    setSelectedAccount(activeAccountId);
  }, [activeAccountId]);

  // 抢卡等待期间每秒刷新倒计时
  useEffect(() => {
    if (colab?.state !== "waiting_for_capacity") return;
    const timer = setInterval(() => setNowSec(Math.floor(Date.now() / 1000)), 1000);
    return () => clearInterval(timer);
  }, [colab?.state]);

  const stateKey = colab?.state || "off";
  const stateInfo = STATE_META[stateKey] || STATE_META.off;
  const isRunning = [
    "allocating",
    "waiting_for_capacity",
    "bootstrapping",
    "ready",
    "stopping",
    "allocation_unknown",
  ].includes(stateKey);
  const isReady = stateKey === "ready";
  const idleMinutes = colab?.idle_timeout_minutes || 60;

  const quota = colab?.quota || null;
  const balanceText =
    quota && quota.balance !== null && quota.balance !== undefined
      ? `${Number(quota.balance).toFixed(1)} CU`
      : "— CU";
  const rateNum =
    quota && quota.consumption_rate !== null && quota.consumption_rate !== undefined
      ? Number(quota.consumption_rate)
      : 0;
  const assignmentsCount = quota?.assignments_count ?? 0;

  const gpuOptions = useMemo(() => {
    const catalog = colab?.gpu_catalog || [
      { id: "T4", vram_gb: 16, title: "T4 · 16 GB 显存 · 语音克隆最省额度（首推）" },
      { id: "L4", vram_gb: 24, title: "L4 · 24 GB 显存 · 高速稳定推理" },
      { id: "A100", vram_gb: 40, title: "A100 · 40 GB 显存 · 极速推理/后续训练" },
      { id: "G4", vram_gb: 96, title: "G4 · 96 GB 显存 · 超大显存旗舰" },
      { id: "H100", vram_gb: 80, title: "H100 · 80 GB 显存 · 旗舰算力" },
      { id: "V100", vram_gb: 16, title: "V100 · 16 GB 显存 · 经典 GPU" },
      { id: "CPU", vram_gb: 0, title: "CPU · 无独立 GPU · 仅调试用" },
    ];
    const eligible = quota?.eligible_gpus || [];
    if (!eligible.length) return catalog;
    return catalog.filter((g) => g.id === "CPU" || eligible.includes(g.id));
  }, [colab?.gpu_catalog, quota?.eligible_gpus]);

  // 候选 GPU 轮询顺序（首选卡永远排第一，过滤掉不满足最低显存安全下限的卡）
  const fallbackPool = useMemo(() => {
    return gpuOptions.filter((g) => g.id !== "CPU");
  }, [gpuOptions]);

  const effectiveFallbackOrder = useMemo(() => {
    const validIds = new Set(
      fallbackPool
        .filter((g) => minVramGb <= 0 || g.vram_gb >= minVramGb)
        .map((g) => g.id)
    );
    const list = [];
    if (selectedGpu && selectedGpu !== "CPU" && validIds.has(selectedGpu)) {
      list.push(selectedGpu);
    }
    for (const id of fallbackSelection) {
      if (validIds.has(id) && !list.includes(id)) {
        list.push(id);
      }
    }
    return list;
  }, [fallbackPool, minVramGb, selectedGpu, fallbackSelection]);

  function toggleFallbackGpu(id) {
    if (id === selectedGpu) return;
    setFallbackSelection((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  const memUsedGb = colab?.memory_used ? (colab.memory_used / 1024 ** 3).toFixed(1) : null;
  const memTotalGb = colab?.memory_total ? (colab.memory_total / 1024 ** 3).toFixed(1) : null;
  const memPct =
    colab?.memory_total > 0 && colab?.memory_used >= 0
      ? Math.min(100, Math.round((colab.memory_used / colab.memory_total) * 100))
      : 0;

  const currentAccountObj = accounts.find((a) => a.id === selectedAccount);
  const hasAuthorizedColab = Boolean(currentAccountObj?.configured);

  async function handleAccountChange(aid) {
    setSelectedAccount(aid);
    if (!isRunning) {
      try {
        await api.setActiveColabAccount(aid);
        await onRefreshColab(true);
      } catch (err) {
        notify(err.message, "error");
      }
    }
  }

  async function handleRefreshQuota() {
    setRefreshingQuota(true);
    try {
      await onRefreshColab(true);
      notify("已刷新 Colab 额度与机器状态");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setRefreshingQuota(false);
    }
  }

  async function handleStart() {
    if (!hasAuthorizedColab) {
      notify("请先前往「设置 → 账号授权」绑定 Google Colab 算力账号", "error");
      onGoSettings?.();
      return;
    }
    setBusy(true);
    try {
      await api.colabStart({
        gpu: selectedGpu,
        mode,
        account_id: selectedAccount,
        gpu_strategy: selectedGpu === "CPU" ? "single" : gpuStrategy,
        fallback_gpus: gpuStrategy === "fallback" ? effectiveFallbackOrder : null,
        min_vram_gb: gpuStrategy === "fallback" ? Number(minVramGb) || 0 : 0,
        auto_retry: autoRetry,
        max_retries: autoRetry ? Math.max(1, Number(maxRetries) || 20) : 0,
        retry_interval: autoRetry ? Math.max(15, Number(retryInterval) || 30) : 30,
      });
      notify(`已开始申请 ${selectedGpu} 运行时，请在右侧「运行日志」查看进度`);
      onRefreshColab(false);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleStop() {
    setBusy(true);
    try {
      await api.colabStop();
      notify("已发送关闭指令，Colab 算力释放完成");
      onRefreshColab(true);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleReset() {
    if (!window.confirm("确定检查并清理该 Colab 账号下的残留实例并复位状态吗？")) return;
    setBusy(true);
    try {
      await api.colabReset();
      notify("已完成状态复位与残留清理");
      onRefreshColab(true);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleRestartEngine() {
    setBusy(true);
    try {
      await api.colabRestart();
      notify("已开始在当前 GPU 上部署/重启 GPT-SoVITS，请在右侧「运行日志」查看进度");
      onRefreshColab(false);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setBusy(false);
    }
  }

  async function handleScanModels() {
    setScanning(true);
    try {
      const res = await api.scanModels();
      notify(`扫描完成，发现 ${res.items?.length || 0} 个云端模型权重`);
      onRefreshModels();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setScanning(false);
    }
  }

  const logs = colab?.logs || [];
  const externalOnlineWorkers = (compute?.workers || []).filter((w) => w.status !== "offline");

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 items-start">
      {/* 左侧主控制台（7 列）：机器状态卡 + 运行配置卡 */}
      <div className="space-y-5 lg:col-span-7">
        {/* 卡片 1：机器与额度状态总览（复刻图 4） */}
        <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-white dark:bg-neutral-900 p-5 space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div className="space-y-1.5">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-neutral-100 dark:bg-neutral-800 px-2.5 py-1 text-xs font-medium text-neutral-700 dark:text-neutral-200">
                <span className={`h-2 w-2 rounded-full ${stateInfo.dot}`} />
                {stateInfo.badge}
              </span>
              <h2 className="text-xl font-bold tracking-tight">
                {isReady && colab?.actual_gpu ? `${colab.actual_gpu} · 已就绪` : stateInfo.title}
              </h2>
              <p className="text-xs text-studio-muted dark:text-neutral-400">
                {colab?.message || colab?.stop_reason || "按需申请 Colab GPU，用完自动关闭零费用"}
              </p>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              {stateKey !== "off" && !isReady && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleReset}
                  className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 px-3 py-1.5 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>状态复位</span>
                </button>
              )}
              <button
                type="button"
                disabled={refreshingQuota}
                onClick={handleRefreshQuota}
                className="inline-flex items-center gap-1.5 rounded-xl border border-studio-border dark:border-neutral-700 bg-white dark:bg-neutral-900 px-3.5 py-2 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800 disabled:opacity-50"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${refreshingQuota ? "animate-spin" : ""}`} />
                <span>刷新额度</span>
              </button>
            </div>
          </div>

          {/* 2x2 指标卡片 */}
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/40 p-3.5">
              <div className="flex items-center gap-1 text-xs text-studio-muted dark:text-neutral-400">
                <Zap className="h-3.5 w-3.5" />
                <span>账号剩余额度</span>
              </div>
              <div className="mt-1.5 text-lg sm:text-xl font-bold tabular-nums">
                {balanceText}
              </div>
              <div className="mt-0.5 text-[11px] text-studio-muted dark:text-neutral-400">
                {hasAuthorizedColab
                  ? `活跃实例 ${assignmentsCount} 个`
                  : "请先前往设置绑定 Colab 账号"}
              </div>
            </div>

            <div className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/40 p-3.5">
              <div className="text-xs text-studio-muted dark:text-neutral-400">实时耗电与本次已耗</div>
              <div className="mt-1.5 text-lg sm:text-xl font-bold tabular-nums">
                {rateNum.toFixed(2)} CU/h
              </div>
              <div className="mt-0.5 text-[11px] text-studio-muted dark:text-neutral-400">
                {colab?.session_cu_used
                  ? `本次已耗约 ${colab.session_cu_used} CU`
                  : isRunning
                  ? "正在统计实时消耗"
                  : "未开机无消耗"}
              </div>
            </div>

            <div className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/40 p-3.5">
              <div className="text-xs text-studio-muted dark:text-neutral-400">运行时长</div>
              <div className="mt-1.5 text-lg sm:text-xl font-bold tabular-nums">
                {formatDurationClock(colab?.uptime)}
              </div>
              <div className="mt-0.5 text-[11px] text-studio-muted dark:text-neutral-400">
                {colab?.mode === "persistent"
                  ? "持久模式（不自动关机）"
                  : `空闲 ${idleMinutes} 分自动关机`}
              </div>
            </div>

            <div className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/40 p-3.5">
              <div className="text-xs text-studio-muted dark:text-neutral-400">任务队列</div>
              <div className="mt-1.5 text-lg sm:text-xl font-bold tabular-nums">
                {colab?.active_task_count || 0} 个任务
              </div>
              <div className="mt-0.5 text-[11px] text-studio-muted dark:text-neutral-400">
                {(colab?.active_task_count || 0) > 0 ? "正在按序合成语音" : "当前队列空闲"}
              </div>
            </div>
          </div>

          {/* 显存使用进度条 */}
          <div className="space-y-1.5 pt-1">
            <div className="flex items-center justify-between text-xs">
              <span className="text-studio-muted dark:text-neutral-400">显存使用</span>
              <span className="font-mono font-semibold tabular-nums">
                {memUsedGb && memTotalGb ? `${memUsedGb} / ${memTotalGb} GB` : "— / — GB"}
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-neutral-200 dark:bg-neutral-800">
              <div
                className="h-full rounded-full bg-neutral-900 dark:bg-neutral-100 transition-all"
                style={{ width: `${memPct}%` }}
              />
            </div>
          </div>

          {/* 底部直达按钮（就绪后可重启进程，异常且机器在线时可直接重试部署无需重抢卡） */}
          {(() => {
            const canRecoverOnCurrentGpu = Boolean(colab?.endpoint) && stateKey === "error";
            const canClickEngineBtn = (isReady || canRecoverOnCurrentGpu) && !busy;
            return (
              <button
                type="button"
                disabled={!canClickEngineBtn}
                onClick={handleRestartEngine}
                className={`w-full flex items-center justify-between rounded-xl px-4 py-3 text-xs font-semibold text-white transition disabled:opacity-70 disabled:cursor-default ${
                  canRecoverOnCurrentGpu
                    ? "bg-neutral-900 dark:bg-white dark:text-neutral-950 hover:bg-neutral-800 dark:hover:bg-neutral-200"
                    : "bg-neutral-500/80 dark:bg-neutral-800 hover:bg-neutral-600"
                }`}
              >
                <span>
                  {canRecoverOnCurrentGpu
                    ? "在当前已开机 GPU 上重试部署 GPT-SoVITS（无需重新抢卡）"
                    : isReady
                    ? "重启 GPT-SoVITS 推理进程（保留当前 GPU）"
                    : "开机就绪后自动运行官方 GPT-SoVITS（FP16 显存优化）"}
                </span>
                <RefreshCw className="h-4 w-4" />
              </button>
            );
          })()}
        </section>

        {/* 卡片 2：运行配置（完全复刻图 1） */}
        <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-white dark:bg-neutral-900 p-5 space-y-4">
          <h2 className="text-base font-bold">运行配置</h2>

          {/* Colab 算力账号选择 */}
          <div className="space-y-1.5">
            <label className="block text-xs text-studio-muted dark:text-neutral-400">
              Colab 算力账号
            </label>
            <select
              disabled={isRunning}
              value={selectedAccount}
              onChange={(e) => handleAccountChange(e.target.value)}
              className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-white dark:bg-neutral-950 px-3.5 py-2.5 text-sm font-medium outline-none focus:border-neutral-900 dark:focus:border-neutral-200 disabled:opacity-60"
            >
              {accounts.length === 0 ? (
                <option value="default">主账号 (default) · 未授权</option>
              ) : (
                accounts.map((acc) => (
                  <option key={acc.id} value={acc.id}>
                    {acc.label?.includes(`(${acc.id})`) ? acc.label : `${acc.label} (${acc.id})`}
                    {acc.account_email ? ` · ${acc.account_email}` : ""} ·{" "}
                    {acc.configured ? "已授权" : "未授权"}
                  </option>
                ))
              )}
            </select>
            <p className="text-[11px] text-studio-muted dark:text-neutral-400">
              可在主账号与自定义 Colab 账号槽位之间切换；未绑定或新增槽位请点{" "}
              <button
                type="button"
                onClick={onGoSettings}
                className="underline hover:text-studio-ink dark:hover:text-white"
              >
                设置 → 账号授权
              </button>
            </p>
          </div>

          {/* GPU 型号选择 */}
          <div className="space-y-1.5">
            <label className="block text-xs text-studio-muted dark:text-neutral-400">
              GPU 型号
            </label>
            <select
              disabled={isRunning}
              value={selectedGpu}
              onChange={(e) => setSelectedGpu(e.target.value)}
              className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-white dark:bg-neutral-950 px-3.5 py-2.5 text-sm outline-none focus:border-neutral-900 dark:focus:border-neutral-200 disabled:opacity-60"
            >
              {gpuOptions.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.title}
                </option>
              ))}
            </select>
          </div>

          {/* 临时模式 / 持久模式大单选卡片 */}
          <div className="space-y-2.5">
            {[
              {
                id: "temporary",
                title: "临时模式",
                desc: `空闲 ${idleMinutes} 分钟自动关闭，省额度`,
              },
              {
                id: "persistent",
                title: "持久模式",
                desc: "不主动关机，仍可能被 Colab 回收（用完请手动关机）",
              },
            ].map((opt) => {
              const active = mode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  disabled={isRunning}
                  onClick={() => setMode(opt.id)}
                  className={`w-full flex items-center gap-3 rounded-2xl border p-3.5 text-left transition ${
                    active
                      ? "border-neutral-900 dark:border-neutral-100 bg-neutral-50 dark:bg-neutral-800/80"
                      : "border-studio-border dark:border-neutral-800 bg-white dark:bg-neutral-900 hover:bg-neutral-50/70 dark:hover:bg-neutral-800/40"
                  }`}
                >
                  <span
                    className={`flex h-4 w-4 items-center justify-center rounded-full border ${
                      active
                        ? "border-neutral-900 dark:border-neutral-100"
                        : "border-neutral-400"
                    }`}
                  >
                    {active && (
                      <span className="h-2 w-2 rounded-full bg-neutral-900 dark:bg-neutral-100" />
                    )}
                  </span>
                  <div>
                    <div className="text-sm font-semibold">{opt.title}</div>
                    <div className="text-xs text-studio-muted dark:text-neutral-400 mt-0.5">
                      {opt.desc}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>

          {/* 抢卡策略 */}
          <div className="rounded-2xl border border-studio-border dark:border-neutral-800 p-3.5 space-y-3">
            <div className="text-xs text-studio-muted dark:text-neutral-400">抢卡策略</div>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={isRunning}
                onClick={() => setGpuStrategy("single")}
                className={`rounded-xl border py-2.5 text-xs font-semibold transition ${
                  gpuStrategy === "single"
                    ? "border-neutral-900 dark:border-neutral-100 bg-white dark:bg-neutral-800 text-neutral-900 dark:text-white"
                    : "border-studio-border dark:border-neutral-800 text-studio-muted"
                }`}
              >
                仅抢指定卡（严格不降级）
              </button>
              <button
                type="button"
                disabled={isRunning}
                onClick={() => setGpuStrategy("fallback")}
                className={`rounded-xl border py-2.5 text-xs font-semibold transition ${
                  gpuStrategy === "fallback"
                    ? "border-neutral-900 dark:border-neutral-100 bg-white dark:bg-neutral-800 text-neutral-900 dark:text-white"
                    : "border-studio-border dark:border-neutral-800 text-studio-muted"
                }`}
              >
                自动轮询候选卡
              </button>
            </div>
            <p className="text-[11px] text-studio-muted dark:text-neutral-400">
              固定单卡严格不降级；自动轮询会在目标卡无空闲时按候选顺序向下尝试。
            </p>

            {/* 选中「自动轮询候选卡」时展开：最低显存安全下限 + 候选 GPU 多选胶囊 */}
            {gpuStrategy === "fallback" && selectedGpu !== "CPU" && (
              <div className="space-y-3 pt-1">
                <div className="space-y-1.5">
                  <label className="block text-xs text-studio-muted dark:text-neutral-400">
                    最低显存安全下限
                  </label>
                  <select
                    disabled={isRunning}
                    value={minVramGb}
                    onChange={(e) => setMinVramGb(Number(e.target.value))}
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-xs outline-none"
                  >
                    <option value={0}>不限显存（8GB+ 均可运行 FP16 推理）</option>
                    <option value={16}>≥ 16 GB（T4 / V100 及以上 · 稳定省额度）</option>
                    <option value={24}>≥ 24 GB（L4 及以上 · 极速推理）</option>
                    <option value={40}>≥ 40 GB（A100 / G4 / H100 · 大批量任务）</option>
                  </select>
                  <p className="text-[11px] text-studio-muted dark:text-neutral-400">
                    自动过滤低于此显存的 GPU，防止误降级到不满足显存要求的机型
                  </p>
                </div>

                <div className="space-y-2">
                  <div className="text-xs text-studio-muted dark:text-neutral-400">
                    候选 GPU 序列
                  </div>
                  <div className="flex flex-wrap gap-2">
                    {fallbackPool.map((g) => {
                      const isPrimary = g.id === selectedGpu;
                      const belowVram = minVramGb > 0 && g.vram_gb < minVramGb;
                      const checked = !belowVram && (isPrimary || fallbackSelection.includes(g.id));
                      return (
                        <button
                          key={g.id}
                          type="button"
                          disabled={isRunning || isPrimary || belowVram}
                          onClick={() => toggleFallbackGpu(g.id)}
                          className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
                            belowVram
                              ? "border-studio-border dark:border-neutral-800 opacity-35 cursor-not-allowed"
                              : isPrimary
                              ? "border-neutral-900 dark:border-neutral-200 bg-neutral-100 dark:bg-neutral-800 text-studio-ink"
                              : checked
                              ? "border-neutral-900 dark:border-neutral-100 bg-studio-card text-studio-ink"
                              : "border-studio-border dark:border-neutral-700 bg-studio-card text-studio-muted hover:border-neutral-400"
                          }`}
                        >
                          <span
                            className={`flex h-4 w-4 items-center justify-center rounded border text-[10px] ${
                              checked
                                ? isPrimary
                                  ? "border-neutral-400 bg-neutral-300 dark:bg-neutral-600 text-white"
                                  : "border-neutral-900 bg-neutral-900 text-white dark:border-neutral-100 dark:bg-neutral-100 dark:text-neutral-950"
                                : "border-neutral-300 dark:border-neutral-600"
                            }`}
                          >
                            {checked ? "✓" : ""}
                          </span>
                          <span className="font-semibold">{g.id}</span>
                          <span className="text-[11px] font-mono text-studio-muted">
                            {g.vram_gb}GB
                          </span>
                          {isPrimary && (
                            <span className="text-[11px] text-studio-muted">首选</span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                  <div className="text-xs text-studio-muted font-mono">
                    当前轮询顺序：
                    {effectiveFallbackOrder.length > 0
                      ? effectiveFallbackOrder.join(" → ")
                      : "无满足显存下限的候选卡（请调低显存下限）"}
                  </div>
                </div>
              </div>
            )}

            <div className="border-t border-dashed border-studio-border dark:border-neutral-800 pt-3 space-y-2.5">
              <label className="flex items-start gap-2.5 cursor-pointer">
                <input
                  type="checkbox"
                  disabled={isRunning}
                  checked={autoRetry}
                  onChange={(e) => setAutoRetry(e.target.checked)}
                  className="mt-0.5 h-4 w-4 rounded accent-neutral-900 dark:accent-neutral-100"
                />
                <div>
                  <div className="text-xs font-medium">无空闲卡时自动排队抢卡</div>
                  <p className="text-[11px] text-studio-muted dark:text-neutral-400 mt-0.5 leading-relaxed">
                    遇到 Colab 机房无空闲算力（NO_RUNTIMES / 503）时按间隔自动重试，配额不足或授权失效会立即停止。
                  </p>
                </div>
              </label>

              {autoRetry && (
                <div className="grid grid-cols-2 gap-3 pl-6 text-xs">
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">
                      最大重试次数（1–120）
                    </label>
                    <input
                      type="number"
                      disabled={isRunning}
                      min="1"
                      max="120"
                      value={maxRetries}
                      onChange={(e) => setMaxRetries(e.target.value)}
                      className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 font-mono"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">
                      重试间隔秒数（最低 15s）
                    </label>
                    <input
                      type="number"
                      disabled={isRunning}
                      min="15"
                      max="300"
                      value={retryInterval}
                      onChange={(e) => setRetryInterval(e.target.value)}
                      className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 font-mono"
                    />
                  </div>
                </div>
              )}

              {stateKey === "waiting_for_capacity" && (
                <div className="rounded-xl border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 px-3 py-2 text-xs text-amber-900 dark:text-amber-200 flex items-center justify-between gap-2">
                  <span>
                    正在排队抢卡（第 {colab?.retry_attempt || 1}/{colab?.retry_max || maxRetries} 次 · 目标{" "}
                    <strong>{colab?.current_target_gpu || selectedGpu}</strong>）
                  </span>
                  {colab?.next_retry_at && (
                    <span className="font-mono font-semibold tabular-nums shrink-0">
                      {Math.max(0, Math.ceil(colab.next_retry_at - nowSec))}s 后重试
                    </span>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* 底部通栏大按钮（未启动深黑「申请开机」，启动/运行中白底描边「关闭机器」） */}
          {!isRunning ? (
            <button
              type="button"
              disabled={busy}
              onClick={handleStart}
              className="w-full flex items-center justify-center gap-2 rounded-2xl bg-neutral-900 dark:bg-neutral-100 py-3.5 text-sm font-semibold text-white dark:text-neutral-950 transition hover:opacity-90 disabled:opacity-50"
            >
              <Power className="h-4 w-4" />
              <span>{busy ? "正在提交申请..." : "申请开机"}</span>
            </button>
          ) : (
            <button
              type="button"
              disabled={busy}
              onClick={handleStop}
              className="w-full flex items-center justify-center gap-2 rounded-2xl border border-studio-border dark:border-neutral-700 bg-studio-card py-3.5 text-sm font-semibold text-studio-ink transition hover:bg-neutral-50 dark:hover:bg-neutral-800 disabled:opacity-50"
            >
              <Power className="h-4 w-4" />
              <span>
                {stateKey === "waiting_for_capacity" ? "停止抢卡" : "关闭机器"}
              </span>
            </button>
          )}
        </section>
      </div>

      {/* 右侧辅栏（5 列）：4 步启动进度 + 当前进行中任务 + 运行日志 + 云端模型 */}
      <div className="space-y-5 lg:col-span-5">
        {/* 4 步可视化启动进度卡（借鉴 Drawing Studio） */}
        <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-5 space-y-3">
          <h3 className="text-sm font-bold">启动进度</h3>
          <div className="space-y-2.5">
            {(
              colab?.boot_steps || [
                { id: "allocate", title: "分配 GPU", status: "waiting", text: "等待中" },
                { id: "prepare", title: "准备环境", status: "waiting", text: "等待中" },
                { id: "engine", title: "启动 GPT-SoVITS", status: "waiting", text: "等待中" },
                { id: "ready", title: "服务可用", status: "waiting", text: "等待中" },
              ]
            ).map((step, idx) => {
              const isDone = step.status === "done";
              const isActive = step.status === "active";
              const isErr = step.status === "error";
              return (
                <div
                  key={step.id}
                  className={`flex items-center justify-between rounded-xl border px-3.5 py-2.5 text-xs transition ${
                    isActive
                      ? "border-neutral-900 dark:border-neutral-200 bg-neutral-50 dark:bg-neutral-800/70"
                      : isErr
                      ? "border-red-200 bg-red-50/60 dark:border-red-900 dark:bg-red-950/30"
                      : "border-studio-border dark:border-neutral-800 bg-studio-card"
                  }`}
                >
                  <div className="flex items-center gap-2.5">
                    <span
                      className={`flex h-6 w-6 items-center justify-center rounded-full text-[11px] font-bold ${
                        isDone
                          ? "bg-emerald-600 text-white"
                          : isActive
                          ? "bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950 animate-pulse"
                          : isErr
                          ? "bg-red-600 text-white"
                          : "bg-neutral-100 dark:bg-neutral-800 text-studio-muted"
                      }`}
                    >
                      {isDone ? <Check className="h-3.5 w-3.5" /> : idx + 1}
                    </span>
                    <span className="font-semibold">{step.title}</span>
                  </div>
                  <span
                    className={`text-[11px] font-medium ${
                      isDone
                        ? "text-emerald-600 dark:text-emerald-400"
                        : isActive
                        ? "text-studio-accent"
                        : isErr
                        ? "text-red-600"
                        : "text-studio-muted"
                    }`}
                  >
                    {step.text}
                  </span>
                </div>
              );
            })}
          </div>
        </section>

        {/* 当前进行中任务 */}
        <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold flex items-center gap-2">
              <ListChecks className="h-4 w-4 text-studio-muted" />
              <span>当前进行中任务 · {activeTasks.length}</span>
            </h3>
          </div>
          {activeTasks.length === 0 ? (
            <p className="text-xs text-studio-muted">当前没有正在进行的任务。</p>
          ) : (
            <div className="space-y-2">
              {activeTasks.slice(0, 5).map((t) => (
                <div
                  key={t.id}
                  className="rounded-xl border border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950/40 p-2.5 text-xs space-y-1"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold truncate">{t.voice_name || "临时音色"}</span>
                    <TaskStatusBadge status={t.status} />
                  </div>
                  <p className="text-studio-muted line-clamp-1">{t.text}</p>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 运行日志面板 */}
        <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-white dark:bg-neutral-900 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold flex items-center gap-2">
              <Terminal className="h-4 w-4 text-studio-muted" />
              <span>运行日志</span>
            </h3>
            <span className="text-[11px] font-mono text-studio-muted">
              {logs.length} 条记录
            </span>
          </div>
          {logs.length === 0 ? (
            <div className="rounded-xl border border-dashed border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950/40 px-4 py-10 text-center text-xs text-studio-muted">
              点击左侧「申请开机」后，这里会实时展示抢卡、安装 GPT-SoVITS、显存探测与关机日志。
            </div>
          ) : (
            <div className="max-h-[340px] overflow-y-auto space-y-2 rounded-xl bg-neutral-50 dark:bg-neutral-950 p-3 font-mono text-[11px]">
              {[...logs].reverse().map((item, idx) => (
                <div
                  key={`${item.time}-${idx}`}
                  className="border-b border-neutral-200/70 dark:border-neutral-800 pb-2 last:border-0 last:pb-0"
                >
                  <div className="text-[10px] text-studio-muted">
                    {formatTime(item.time)} · {item.state || "-"}
                  </div>
                  <div className="mt-0.5 text-neutral-800 dark:text-neutral-200 break-words">
                    {item.message}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 云端存储模型权重库 */}
        <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-white dark:bg-neutral-900 p-5 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold flex items-center gap-2">
                <HardDrive className="h-4 w-4 text-studio-muted" />
                <span>云端声音模型（models/）</span>
              </h3>
              <p className="text-[11px] text-studio-muted dark:text-neutral-400 mt-0.5">
                上传自训练的 .ckpt / .pth 到 Google Drive 的 models/ 目录即可扫描绑定
              </p>
            </div>
            <button
              type="button"
              disabled={scanning}
              onClick={handleScanModels}
              className="shrink-0 inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 px-3 py-1.5 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800 disabled:opacity-50"
            >
              <FolderSearch className="h-3.5 w-3.5" />
              <span>{scanning ? "扫描中..." : "刷新扫描"}</span>
            </button>
          </div>

          {models.length === 0 ? (
            <div className="rounded-xl border border-dashed border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950/40 px-4 py-6 text-center text-xs text-studio-muted">
              当前未放入自定义模型，将默认使用官方 GPT-SoVITS v2 预训练权重直接零样本克隆声音。
            </div>
          ) : (
            <div className="divide-y divide-neutral-100 dark:divide-neutral-800 rounded-xl border border-studio-border dark:border-neutral-800 overflow-hidden">
              {models.map((m) => (
                <div key={m.key} className="flex items-center justify-between gap-2 px-3 py-2 text-xs">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] uppercase font-semibold ${
                        m.kind === "gpt"
                          ? "bg-orange-50 text-orange-700 dark:bg-orange-950 dark:text-orange-300"
                          : "bg-emerald-50 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300"
                      }`}
                    >
                      {m.kind}
                    </span>
                    <span className="font-mono truncate">{m.name}</span>
                  </div>
                  <span className="font-mono text-[11px] text-studio-muted tabular-nums">
                    {formatBytes(m.size)}
                  </span>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* 若有外部/本机 Docker Worker 在线（含本机演示节点），简洁展示 */}
        {externalOnlineWorkers.length > 0 && (
          <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-white dark:bg-neutral-900 p-4 space-y-2.5">
            <div className="flex items-center justify-between text-xs font-semibold">
              <span>已接入的外部 / 本机算力节点</span>
              <span className="text-emerald-600">{externalOnlineWorkers.length} 台在线</span>
            </div>
            {externalOnlineWorkers.map((w) => (
              <div
                key={w.id}
                className="rounded-xl border border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950/50 p-3 flex items-center justify-between gap-2 text-xs"
              >
                <div className="min-w-0">
                  <div className="font-semibold truncate">{w.gpu_name}</div>
                  <div className="text-[11px] font-mono text-studio-muted">
                    FP16 {w.fp16_enabled ? "开" : "关"} · 并发 {w.max_concurrency}
                  </div>
                </div>
                <TierBadge tier={w.tier} />
              </div>
            ))}
          </section>
        )}
      </div>
    </div>
  );
}
