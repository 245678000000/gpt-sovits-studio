import React from "react";

const TASK_STATUS_MAP = {
  queued: { label: "排队中", cls: "bg-stone-100 text-stone-700 border-stone-200" },
  starting_gpu: { label: "启动 GPU 中", cls: "bg-amber-50 text-amber-800 border-amber-200" },
  running: { label: "合成推理中", cls: "bg-orange-50 text-orange-700 border-orange-200" },
  succeeded: { label: "已完成", cls: "bg-emerald-50 text-emerald-700 border-emerald-200" },
  failed: { label: "失败", cls: "bg-red-50 text-red-700 border-red-200" },
  cancelled: { label: "已取消", cls: "bg-stone-100 text-stone-500 border-stone-200" },
};

export function TaskStatusBadge({ status }) {
  const info = TASK_STATUS_MAP[status] || {
    label: status || "未知",
    cls: "bg-stone-100 text-stone-600 border-stone-200",
  };
  const animated = status === "running" || status === "starting_gpu";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${info.cls}`}
    >
      {animated && (
        <span className="h-1.5 w-1.5 rounded-full bg-current animate-pulse" />
      )}
      {info.label}
    </span>
  );
}

export function TierBadge({ tier }) {
  const map = {
    low_vram_8gb: { label: "8GB 显存优化档", cls: "bg-orange-50 text-orange-800 border-orange-200" },
    ultra_low_vram: { label: "超低显存保护", cls: "bg-amber-50 text-amber-800 border-amber-200" },
    standard: { label: "高显存标准档", cls: "bg-emerald-50 text-emerald-800 border-emerald-200" },
    cpu_fallback: { label: "CPU 兼容模式", cls: "bg-stone-100 text-stone-600 border-stone-200" },
  };
  const info = map[tier] || { label: tier || "自适应", cls: "bg-stone-100 text-stone-600 border-stone-200" };
  return (
    <span className={`inline-flex items-center rounded-md border px-2 py-0.5 text-xs font-medium ${info.cls}`}>
      {info.label}
    </span>
  );
}
