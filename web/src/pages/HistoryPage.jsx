import React, { useMemo, useState } from "react";
import {
  CheckSquare,
  Code2,
  Copy,
  Download,
  Folder,
  FolderPlus,
  PackageCheck,
  RefreshCw,
  Search,
  Square,
  Star,
  Trash2,
  X,
  XCircle,
} from "lucide-react";
import { api, formatBytes, formatTime } from "../api";
import { TaskStatusBadge } from "../components/StatusBadge";

const STATUS_FILTERS = [
  { id: "", label: "全部" },
  { id: "active", label: "进行中" },
  { id: "succeeded", label: "已完成" },
  { id: "failed", label: "失败" },
];

/**
 * 音频与任务库（借鉴 Drawing Studio 图库 + 任务融合体验）：
 * - 左侧项目归档侧边栏（全部 / 收藏 ★ / 未分类 / 自定义项目文件夹 + 新建项目）
 * - 支持多选批量打包下载 ZIP、星标收藏、修改归属项目、在线试听与复用参数
 */
export function HistoryPage({ tasks, projects, onRefresh, onReuseTask, notify }) {
  const [selectedFolder, setSelectedFolder] = useState("__all__"); // __all__ | __fav__ | __unclassified__ | <project_name>
  const [statusFilter, setStatusFilter] = useState("");
  const [searchQuery, setSearchQuery] = useState("");

  const [multiSelect, setMultiSelect] = useState(false);
  const [selectedIds, setSelectedIds] = useState(new Set());
  const [zipping, setZipping] = useState(false);

  const [showNewProject, setShowNewProject] = useState(false);
  const [newProjName, setNewProjName] = useState("");
  const [inspectTask, setInspectTask] = useState(null);

  const projectItems = projects?.items || [];

  const visibleTasks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return tasks.filter((t) => {
      if (selectedFolder === "__fav__" && !t.is_favorite) return false;
      if (selectedFolder === "__unclassified__" && t.project_name) return false;
      if (
        !["__all__", "__fav__", "__unclassified__"].includes(selectedFolder) &&
        t.project_name !== selectedFolder
      ) {
        return false;
      }
      if (statusFilter === "active") {
        if (!["queued", "starting_gpu", "running"].includes(t.status)) return false;
      } else if (statusFilter && t.status !== statusFilter) {
        return false;
      }
      if (!q) return true;
      return (
        (t.text || "").toLowerCase().includes(q) ||
        (t.voice_name || "").toLowerCase().includes(q) ||
        (t.project_name || "").toLowerCase().includes(q)
      );
    });
  }, [tasks, selectedFolder, statusFilter, searchQuery]);

  function toggleSelect(id) {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  function selectAllSucceeded() {
    const okIds = visibleTasks.filter((t) => t.status === "succeeded").map((t) => t.id);
    setSelectedIds(new Set(okIds));
  }

  async function handleDownloadZip() {
    const ids = Array.from(selectedIds);
    if (ids.length === 0) {
      notify("请先勾选至少一条已完成的音频", "error");
      return;
    }
    setZipping(true);
    try {
      const blob = await api.downloadTasksZip(ids);
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `gpt-sovits-studio-${ids.length}条音频.zip`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      notify(`已打包下载 ${ids.length} 条 WAV 音频`);
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setZipping(false);
    }
  }

  async function handleToggleFavorite(t) {
    try {
      await api.patchTaskMeta(t.id, { is_favorite: !t.is_favorite });
      onRefresh();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleMoveProject(t, projectName) {
    try {
      await api.patchTaskMeta(t.id, { project_name: projectName });
      notify(projectName ? `已归档至项目「${projectName}」` : "已移出项目归档");
      onRefresh();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleCreateProject(e) {
    e.preventDefault();
    if (!newProjName.trim()) return;
    try {
      const created = await api.createProject(newProjName.trim());
      setNewProjName("");
      setShowNewProject(false);
      setSelectedFolder(created.name);
      onRefresh();
      notify(`已创建项目「${created.name}」`);
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleDeleteProject(p) {
    if (!window.confirm(`删除项目「${p.name}」？（已生成的音频会保留在「未分类」中，不会删除）`)) return;
    try {
      await api.deleteProject(p.id);
      if (selectedFolder === p.name) setSelectedFolder("__all__");
      onRefresh();
      notify("项目已移除");
    } catch (err) {
      notify(err.message, "error");
    }
  }

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 items-start">
      {/* 左侧项目归档侧栏（借鉴 Drawing Studio 图库项目栏） */}
      <aside className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-3.5 lg:col-span-3 space-y-2">
        <div className="flex items-center justify-between px-1 pb-1">
          <span className="text-xs font-bold">项目 ({projectItems.length})</span>
          <button
            type="button"
            onClick={() => setShowNewProject((v) => !v)}
            className="inline-flex items-center gap-1 rounded-lg border border-studio-border dark:border-neutral-700 px-2 py-1 text-[11px] font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800"
          >
            <FolderPlus className="h-3 w-3" /> 新建项目
          </button>
        </div>

        {showNewProject && (
          <form onSubmit={handleCreateProject} className="flex gap-1.5 pb-1">
            <input
              type="text"
              autoFocus
              value={newProjName}
              onChange={(e) => setNewProjName(e.target.value)}
              placeholder="项目名称..."
              className="flex-1 min-w-0 rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1 text-xs"
            />
            <button
              type="submit"
              className="rounded-lg bg-neutral-900 dark:bg-neutral-100 px-2.5 py-1 text-xs font-semibold text-white dark:text-neutral-950"
            >
              建
            </button>
          </form>
        )}

        <div className="flex lg:flex-col gap-1 overflow-x-auto pb-1 lg:pb-0">
          {[
            { id: "__all__", label: "全部音频", count: projects?.total ?? tasks.length },
            { id: "__fav__", label: "已收藏 ★", count: projects?.favorites ?? 0 },
            { id: "__unclassified__", label: "未分类", count: projects?.unclassified ?? 0 },
          ].map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setSelectedFolder(item.id)}
              className={`shrink-0 lg:w-full flex items-center justify-between gap-2 rounded-xl px-3 py-2 text-xs font-medium transition ${
                selectedFolder === item.id
                  ? "bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-950"
                  : "hover:bg-neutral-100 dark:hover:bg-neutral-800 text-studio-ink"
              }`}
            >
              <span>{item.label}</span>
              <span className="font-mono text-[11px] opacity-75">{item.count}</span>
            </button>
          ))}

          {projectItems.map((p) => (
            <div
              key={p.id}
              className={`shrink-0 lg:w-full flex items-center justify-between gap-1 rounded-xl px-3 py-2 text-xs font-medium transition ${
                selectedFolder === p.name
                  ? "bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-950"
                  : "hover:bg-neutral-100 dark:hover:bg-neutral-800 text-studio-ink"
              }`}
            >
              <button
                type="button"
                onClick={() => setSelectedFolder(p.name)}
                className="flex items-center gap-1.5 min-w-0 flex-1 text-left"
              >
                <Folder className="h-3.5 w-3.5 shrink-0 opacity-75" />
                <span className="truncate">{p.name}</span>
              </button>
              <div className="flex items-center gap-1.5 shrink-0">
                <span className="font-mono text-[11px] opacity-75">{p.count}</span>
                <button
                  type="button"
                  onClick={() => handleDeleteProject(p)}
                  title="删除项目分组"
                  className="opacity-50 hover:opacity-100"
                >
                  <X className="h-3 w-3" />
                </button>
              </div>
            </div>
          ))}
        </div>
      </aside>

      {/* 右侧主列表区域（9 列） */}
      <div className="space-y-4 lg:col-span-9 min-w-0">
        {/* 筛选与多选工具条 */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-xl border border-studio-border dark:border-neutral-800 bg-studio-card p-1 text-xs">
              {STATUS_FILTERS.map((f) => (
                <button
                  key={f.id}
                  type="button"
                  onClick={() => setStatusFilter(f.id)}
                  className={`rounded-lg px-2.5 py-1 font-medium transition ${
                    statusFilter === f.id
                      ? "bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-950"
                      : "text-studio-muted hover:text-studio-ink"
                  }`}
                >
                  {f.label}
                </button>
              ))}
            </div>

            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-studio-muted" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="搜索台词 / 音色..."
                className="w-40 sm:w-52 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card py-1.5 pl-8 pr-3 text-xs outline-none"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setMultiSelect((v) => !v);
                setSelectedIds(new Set());
              }}
              className={`inline-flex items-center gap-1 rounded-xl border px-3 py-1.5 text-xs font-medium ${
                multiSelect
                  ? "border-neutral-900 bg-neutral-900 text-white dark:border-neutral-100 dark:bg-neutral-100 dark:text-neutral-950"
                  : "border-studio-border dark:border-neutral-700 bg-studio-card"
              }`}
            >
              <CheckSquare className="h-3.5 w-3.5" />
              <span>{multiSelect ? "退出多选" : "多选打包"}</span>
            </button>
            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>刷新</span>
            </button>
          </div>
        </div>

        {/* 多选批量操作浮条 */}
        {multiSelect && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-neutral-900/20 dark:border-neutral-700 bg-studio-card px-4 py-2.5 text-xs">
            <div className="flex items-center gap-3">
              <span>已选择 <strong className="font-mono">{selectedIds.size}</strong> 条音频</span>
              <button type="button" onClick={selectAllSucceeded} className="underline text-studio-muted hover:text-studio-ink">
                全选已完成
              </button>
              <button type="button" onClick={() => setSelectedIds(new Set())} className="underline text-studio-muted hover:text-studio-ink">
                清空勾选
              </button>
            </div>
            <button
              type="button"
              disabled={zipping || selectedIds.size === 0}
              onClick={handleDownloadZip}
              className="inline-flex items-center gap-1.5 rounded-xl bg-neutral-900 dark:bg-neutral-100 px-3.5 py-1.5 font-semibold text-white dark:text-neutral-950 disabled:opacity-40"
            >
              <PackageCheck className="h-3.5 w-3.5" />
              <span>{zipping ? "正在打包 ZIP..." : `打包下载 ZIP (${selectedIds.size})`}</span>
            </button>
          </div>
        )}

        {visibleTasks.length === 0 ? (
          <div className="rounded-2xl border border-dashed border-studio-border dark:border-neutral-800 bg-studio-card py-14 text-center text-xs text-studio-muted">
            当前分组或筛选条件下暂无音频记录
          </div>
        ) : (
          <div className="space-y-3">
            {visibleTasks.map((t) => {
              const isActive = ["queued", "starting_gpu", "running"].includes(t.status);
              const checked = selectedIds.has(t.id);
              return (
                <div
                  key={t.id}
                  className={`rounded-2xl border p-4 space-y-3 transition ${
                    checked
                      ? "border-neutral-900 dark:border-neutral-100 bg-studio-card ring-1 ring-neutral-900/20"
                      : "border-studio-border dark:border-neutral-800 bg-studio-card"
                  }`}
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex items-start gap-2.5 min-w-0 flex-1">
                      {multiSelect && (
                        <button
                          type="button"
                          disabled={t.status !== "succeeded"}
                          onClick={() => toggleSelect(t.id)}
                          className="mt-0.5 text-studio-ink disabled:opacity-30"
                        >
                          {checked ? <CheckSquare className="h-4 w-4" /> : <Square className="h-4 w-4" />}
                        </button>
                      )}
                      <div className="space-y-1 min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <TaskStatusBadge status={t.status} />
                          <span className="text-sm font-semibold">
                            {t.voice_name || "临时参考音频"}
                          </span>
                          <span className="rounded bg-neutral-100 dark:bg-neutral-800 px-1.5 py-0.5 text-[11px] font-mono uppercase text-studio-muted">
                            {t.text_lang} · {t.snapshot?.speed_factor || 1}x
                          </span>
                          {t.project_name && (
                            <span className="rounded bg-studio-accentSoft px-2 py-0.5 text-[11px] font-medium text-studio-accent">
                              {t.project_name}
                            </span>
                          )}
                          {t.source !== "web" && (
                            <span className="rounded bg-orange-50 dark:bg-orange-950 px-1.5 py-0.5 text-[11px] font-mono text-orange-700 dark:text-orange-300">
                              {t.source.toUpperCase()} API
                            </span>
                          )}
                        </div>
                        <p className="text-sm leading-relaxed break-words">{t.text}</p>
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => handleToggleFavorite(t)}
                        title={t.is_favorite ? "取消收藏" : "星标收藏"}
                        className={`rounded-lg p-1.5 transition ${
                          t.is_favorite
                            ? "text-amber-500 bg-amber-50 dark:bg-amber-950/50"
                            : "text-neutral-400 hover:bg-neutral-100 dark:hover:bg-neutral-800"
                        }`}
                      >
                        <Star className={`h-4 w-4 ${t.is_favorite ? "fill-current" : ""}`} />
                      </button>
                      <div className="text-right text-[11px] font-mono text-studio-muted">
                        <div>{formatTime(t.created_at)}</div>
                        <div>{t.gpu_name || t.id}</div>
                      </div>
                    </div>
                  </div>

                  {t.status === "succeeded" && (
                    <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
                      <audio
                        controls
                        preload="metadata"
                        src={`/api/tasks/${t.id}/audio`}
                        className="w-full sm:flex-1"
                      />
                      <div className="flex items-center justify-between sm:justify-end gap-2 text-xs">
                        <span className="font-mono text-studio-muted tabular-nums">
                          {t.output_duration?.toFixed(2) || "-"}s · {formatBytes(t.output_size)}
                        </span>
                        <a
                          href={`/api/tasks/${t.id}/audio?download=true`}
                          download={`${t.id}.wav`}
                          className="inline-flex items-center gap-1 rounded-lg bg-neutral-900 dark:bg-neutral-100 px-3 py-1.5 text-xs font-semibold text-white dark:text-neutral-950"
                        >
                          <Download className="h-3.5 w-3.5" />
                          <span>WAV</span>
                        </a>
                      </div>
                    </div>
                  )}

                  {t.error_message && (
                    <div className="rounded-xl border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 px-3 py-2 text-xs text-red-700 dark:text-red-300 break-all">
                      {t.error_message}
                    </div>
                  )}

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-neutral-100 dark:border-neutral-800 text-xs">
                    <div className="flex items-center gap-2">
                      <select
                        value={t.project_name || ""}
                        onChange={(e) => handleMoveProject(t, e.target.value)}
                        className="rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2 py-1 text-[11px] text-studio-muted"
                      >
                        <option value="">归档：未分类</option>
                        {projectItems.map((p) => (
                          <option key={p.id} value={p.name}>
                            归档：{p.name}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        onClick={() => setInspectTask(t)}
                        className="inline-flex items-center gap-1 rounded-lg border border-studio-border dark:border-neutral-700 px-2.5 py-1 text-studio-muted hover:text-studio-ink"
                      >
                        <Code2 className="h-3.5 w-3.5" /> 快照
                      </button>
                      <button
                        type="button"
                        onClick={() => onReuseTask(t)}
                        className="inline-flex items-center gap-1 rounded-lg border border-studio-border dark:border-neutral-700 px-2.5 py-1 text-studio-muted hover:text-studio-ink"
                      >
                        <Copy className="h-3.5 w-3.5" /> 复用参数
                      </button>
                      {isActive ? (
                        <button
                          type="button"
                          onClick={async () => {
                            await api.cancelTask(t.id);
                            notify("已取消任务");
                            onRefresh();
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-amber-300 bg-amber-50 px-2.5 py-1 text-amber-800"
                        >
                          <XCircle className="h-3.5 w-3.5" /> 取消
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={async () => {
                            await api.retryTask(t.id);
                            notify("已重新提交至队列");
                            onRefresh();
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-studio-border dark:border-neutral-700 px-2.5 py-1 hover:bg-neutral-50 dark:hover:bg-neutral-800"
                        >
                          <RefreshCw className="h-3.5 w-3.5" /> 重试
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={async () => {
                          if (!window.confirm("确定删除此条记录及音频文件吗？")) return;
                          await api.deleteTask(t.id);
                          notify("已删除记录");
                          onRefresh();
                        }}
                        className="rounded-lg p-1 text-neutral-400 hover:bg-red-50 hover:text-red-600"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {inspectTask && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setInspectTask(null);
          }}
        >
          <div className="w-full max-w-lg rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-5 shadow-xl">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-bold">任务参数快照 · {inspectTask.id}</h3>
              <button type="button" onClick={() => setInspectTask(null)} className="rounded-lg p-1 text-studio-muted">
                <X className="h-4 w-4" />
              </button>
            </div>
            <pre className="max-h-96 overflow-auto rounded-xl bg-neutral-950 p-3.5 text-xs font-mono text-neutral-100">
              {JSON.stringify(inspectTask.snapshot, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
