import React, { useCallback, useEffect, useState } from "react";
import {
  AudioLines,
  Cpu,
  Library,
  ListMusic,
  LogOut,
  Settings,
  Sparkles,
} from "lucide-react";
import { api } from "./api";
import { LoginPage } from "./pages/LoginPage";
import { StudioPage } from "./pages/StudioPage";
import { VoicesPage } from "./pages/VoicesPage";
import { HistoryPage } from "./pages/HistoryPage";
import { ComputePage } from "./pages/ComputePage";
import { SettingsPage } from "./pages/SettingsPage";

// 顶部清爽主导航（借鉴 Drawing Studio：主业务 Tab 在顶栏，GPU 胶囊与设置齿轮常驻右上角）
const TOP_TABS = [
  { id: "studio", label: "语音合成", icon: Sparkles },
  { id: "voices", label: "声音库", icon: Library },
  { id: "library", label: "音频与任务", icon: ListMusic },
];

function applyThemeClass(theme) {
  const root = document.documentElement;
  const prefersDark = window.matchMedia?.("(prefers-color-scheme: dark)")?.matches;
  const isDark = theme === "dark" || (theme === "system" && prefersDark);
  root.classList.toggle("dark", Boolean(isDark));
}

export default function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem("gsv-theme") || "system");
  const [authChecked, setAuthChecked] = useState(false);
  const [authenticated, setAuthenticated] = useState(false);
  const [hasInitialPwdFile, setHasInitialPwdFile] = useState(false);
  const [tab, setTab] = useState("studio");
  const [showSettingsModal, setShowSettingsModal] = useState(false);

  const [voices, setVoices] = useState([]);
  const [tasks, setTasks] = useState([]);
  const [projects, setProjects] = useState({ total: 0, unclassified: 0, favorites: 0, items: [] });
  const [presets, setPresets] = useState([]);
  const [models, setModels] = useState([]);
  const [trainingJobs, setTrainingJobs] = useState([]);
  const [compute, setCompute] = useState(null);
  const [colab, setColab] = useState(null);
  const [oauthStatus, setOauthStatus] = useState(null);
  const [prefill, setPrefill] = useState(null);
  const [toast, setToast] = useState(null);

  useEffect(() => {
    localStorage.setItem("gsv-theme", theme);
    applyThemeClass(theme);
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    if (!mq) return;
    const onChange = () => {
      if (theme === "system") applyThemeClass("system");
    };
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, [theme]);

  // Esc 快捷关闭设置弹窗
  useEffect(() => {
    if (!showSettingsModal) return;
    const onKey = (e) => {
      if (e.key === "Escape") setShowSettingsModal(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showSettingsModal]);

  const notify = useCallback((message, type = "ok") => {
    setToast({ message, type, id: Date.now() });
    setTimeout(() => {
      setToast((prev) => (prev && Date.now() - prev.id >= 3200 ? null : prev));
    }, 3400);
  }, []);

  const checkAuth = useCallback(async () => {
    try {
      const st = await api.authStatus();
      setAuthenticated(Boolean(st.authenticated));
      setHasInitialPwdFile(Boolean(st.has_initial_password_file));
    } catch {
      setAuthenticated(false);
    } finally {
      setAuthChecked(true);
    }
  }, []);

  const refreshVoices = useCallback(async () => {
    const res = await api.listVoices();
    setVoices(res.items || []);
  }, []);

  const refreshTasks = useCallback(async () => {
    const [tRes, pRes] = await Promise.all([api.listTasks("", 120), api.listProjects()]);
    setTasks(tRes.items || []);
    setProjects(pRes || { total: 0, unclassified: 0, favorites: 0, items: [] });
  }, []);

  const refreshPresets = useCallback(async () => {
    const res = await api.listPresets();
    setPresets(res.items || []);
  }, []);

  const refreshModels = useCallback(async () => {
    const res = await api.listModels();
    setModels(res.items || []);
  }, []);

  const refreshTrainingJobs = useCallback(async () => {
    try {
      const res = await api.listTrainingJobs();
      setTrainingJobs(res.items || []);
    } catch {}
  }, []);

  const refreshCompute = useCallback(async (remote = false) => {
    const res = await api.computeStatus(remote);
    setCompute(res);
  }, []);

  const refreshColab = useCallback(async (refreshQuota = false) => {
    const res = await api.colabStatus(refreshQuota);
    setColab(res);
  }, []);

  const refreshOAuth = useCallback(async () => {
    try {
      const res = await api.oauthStatus();
      setOauthStatus(res);
    } catch {}
  }, []);

  const loadWorkspace = useCallback(async () => {
    try {
      await Promise.all([
        refreshVoices(),
        refreshTasks(),
        refreshPresets(),
        refreshModels(),
        refreshTrainingJobs(),
        refreshCompute(false),
        refreshColab(false),
        refreshOAuth(),
      ]);
    } catch (err) {
      if (err.status === 401) setAuthenticated(false);
    }
  }, [refreshVoices, refreshTasks, refreshPresets, refreshModels, refreshTrainingJobs, refreshCompute, refreshColab, refreshOAuth]);

  useEffect(() => {
    checkAuth();
  }, [checkAuth]);

  useEffect(() => {
    if (!authenticated) return;
    loadWorkspace();

    const es = new EventSource("/api/events");
    es.addEventListener("task_updated", (ev) => {
      try {
        const updated = JSON.parse(ev.data);
        setTasks((prev) => {
          const idx = prev.findIndex((t) => t.id === updated.id);
          if (idx === -1) return [updated, ...prev].slice(0, 120);
          const copy = [...prev];
          copy[idx] = updated;
          return copy;
        });
        api.listProjects().then(setProjects).catch(() => {});
      } catch {}
    });
    es.addEventListener("compute_updated", (ev) => {
      try {
        setCompute(JSON.parse(ev.data));
      } catch {}
    });
    es.addEventListener("colab_updated", (ev) => {
      try {
        setColab(JSON.parse(ev.data));
      } catch {}
    });
    es.addEventListener("voice_updated", (ev) => {
      try {
        const updated = JSON.parse(ev.data);
        setVoices((prev) => {
          const idx = prev.findIndex((v) => v.id === updated.id);
          if (idx === -1) return [updated, ...prev];
          const copy = [...prev];
          copy[idx] = updated;
          return copy;
        });
      } catch {}
    });
    es.addEventListener("training_updated", (ev) => {
      try {
        const updated = JSON.parse(ev.data);
        setTrainingJobs((prev) => {
          const idx = prev.findIndex((j) => j.id === updated.id);
          if (idx === -1) return [updated, ...prev].slice(0, 50);
          const copy = [...prev];
          copy[idx] = updated;
          return copy;
        });
        if (updated.status === "succeeded") {
          refreshVoices().catch(() => {});
          refreshModels().catch(() => {});
        }
      } catch {}
    });

    const poll = setInterval(() => {
      refreshColab(false).catch(() => {});
      refreshCompute(false).catch(() => {});
    }, 15000);

    return () => {
      es.close();
      clearInterval(poll);
    };
  }, [authenticated, loadWorkspace, refreshColab, refreshCompute]);

  async function handleLogout() {
    await api.logout();
    setAuthenticated(false);
    setShowSettingsModal(false);
    notify("已退出登录");
  }

  if (!authChecked) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-studio-bg text-xs text-studio-muted">
        正在连接 GPT-SoVITS Studio...
      </div>
    );
  }

  if (!authenticated) {
    return (
      <LoginPage
        hasInitialPasswordFile={hasInitialPwdFile}
        onLoggedIn={() => setAuthenticated(true)}
      />
    );
  }

  const colabReady = colab?.state === "ready";
  const colabBusy = ["allocating", "waiting_for_capacity", "bootstrapping"].includes(colab?.state);
  const onlineWorkers = compute?.online_worker_count || 0;
  const gpuOnline = colabReady || onlineWorkers > 0;
  const activeTaskList = tasks.filter((t) =>
    ["queued", "starting_gpu", "running"].includes(t.status)
  );
  const balanceNum = colab?.quota?.balance;
  const gpuStatusText = colabReady
    ? colab?.actual_gpu || colab?.gpu || "已就绪"
    : colabBusy
    ? "启动中"
    : onlineWorkers > 0
    ? "节点在线"
    : "未启动";

  return (
    <div className="min-h-screen bg-studio-bg text-studio-ink flex flex-col">
      {/* 顶部全局导航栏（借鉴 Drawing Studio：极简顶栏 + 右上角 GPU 余额胶囊 + 齿轮设置弹窗） */}
      <header className="sticky top-0 z-30 border-b border-studio-border dark:border-neutral-800 bg-studio-card/95 backdrop-blur">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
          {/* 左：品牌 + 桌面主导航 */}
          <div className="flex items-center gap-4 min-w-0">
            <button
              type="button"
              onClick={() => setTab("studio")}
              className="flex items-center gap-2 shrink-0"
            >
              <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-neutral-900 dark:bg-neutral-100 text-white dark:text-neutral-950">
                <AudioLines className="h-4 w-4" />
              </div>
              <span className="text-sm font-bold tracking-tight hidden sm:inline">
                GPT-SoVITS Studio
              </span>
            </button>

            <nav className="hidden md:flex items-center gap-1" aria-label="桌面导航">
              {TOP_TABS.map((item) => {
                const Icon = item.icon;
                const active = tab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setTab(item.id)}
                    className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium transition ${
                      active
                        ? "bg-neutral-900 text-white dark:bg-neutral-100 dark:text-neutral-950"
                        : "text-studio-muted hover:bg-neutral-100 dark:hover:bg-neutral-800 hover:text-studio-ink"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                    <span>{item.label}</span>
                    {item.id === "library" && activeTaskList.length > 0 && (
                      <span className="rounded-full bg-studio-accent px-1.5 py-0.2 text-[10px] font-mono text-white">
                        {activeTaskList.length}
                      </span>
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          {/* 右：GPU 余额实时胶囊 + 设置弹窗齿轮 + 登出 */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              aria-label="GPU 机器与额度管理"
              onClick={() => setTab("compute")}
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium transition ${
                tab === "compute"
                  ? "border-neutral-900 bg-neutral-900 text-white dark:border-neutral-100 dark:bg-neutral-100 dark:text-neutral-950"
                  : "border-studio-border dark:border-neutral-700 bg-studio-card hover:bg-neutral-50 dark:hover:bg-neutral-800"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  gpuOnline
                    ? "bg-emerald-500 animate-pulse"
                    : colabBusy
                    ? "bg-amber-500 animate-pulse"
                    : "bg-neutral-400"
                }`}
              />
              <span className="font-semibold">GPU</span>
              <span className={tab === "compute" ? "opacity-85" : "text-studio-muted"}>
                {gpuStatusText}
              </span>
              {balanceNum !== null && balanceNum !== undefined && (
                <span className="font-mono tabular-nums pl-1 border-l border-current/20">
                  {Number(balanceNum).toFixed(1)} CU
                </span>
              )}
            </button>

            <button
              type="button"
              aria-label="设置"
              title="设置"
              onClick={() => setShowSettingsModal(true)}
              className="flex h-8 w-8 items-center justify-center rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card text-studio-ink hover:bg-neutral-100 dark:hover:bg-neutral-800 transition"
            >
              <Settings className="h-4 w-4" />
            </button>

            <button
              type="button"
              aria-label="退出登录"
              title="退出登录"
              onClick={handleLogout}
              className="hidden sm:flex h-8 w-8 items-center justify-center rounded-xl border border-transparent text-studio-muted hover:bg-neutral-100 dark:hover:bg-neutral-800 hover:text-studio-ink transition"
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>
        </div>
      </header>

      {/* 主内容区 */}
      <main className="flex-1 min-w-0 pb-24 md:pb-10">
        <div className="mx-auto max-w-6xl px-4 py-5 sm:px-6">
          {tab === "studio" && (
            <StudioPage
              voices={voices}
              models={models}
              tasks={tasks}
              projects={projects}
              presets={presets}
              colab={colab}
              compute={{
                ...(compute || {}),
                online_worker_count: (colabReady ? 1 : 0) + onlineWorkers,
              }}
              prefill={prefill}
              onClearPrefill={() => setPrefill(null)}
              onTaskCreated={(t) => {
                setTasks((prev) => [t, ...prev.filter((x) => x.id !== t.id)]);
                api.listProjects().then(setProjects).catch(() => {});
              }}
              onBatchCreated={() => refreshTasks()}
              onVoiceCreated={refreshVoices}
              onRefreshProjects={() => api.listProjects().then(setProjects).catch(() => {})}
              onRefreshPresets={refreshPresets}
              onRefreshColab={refreshColab}
              onOpenCompute={() => setTab("compute")}
              onOpenLibrary={() => setTab("library")}
              notify={notify}
            />
          )}

          {tab === "voices" && (
            <VoicesPage
              voices={voices}
              models={models}
              colab={colab}
              trainingJobs={trainingJobs}
              onRefresh={refreshVoices}
              onRefreshTraining={refreshTrainingJobs}
              onOpenCompute={() => setTab("compute")}
              onUseVoice={(v) => {
                setPrefill({ voice_id: v.id });
                setTab("studio");
              }}
              notify={notify}
            />
          )}

          {tab === "library" && (
            <HistoryPage
              tasks={tasks}
              projects={projects}
              onRefresh={refreshTasks}
              onReuseTask={(t) => {
                setPrefill({
                  voice_id: t.voice_id || "",
                  text: t.text,
                  text_lang: t.text_lang,
                  project_name: t.project_name || "",
                  ...(t.snapshot || {}),
                });
                setTab("studio");
              }}
              notify={notify}
            />
          )}

          {tab === "compute" && (
            <ComputePage
              colab={colab}
              oauthStatus={oauthStatus}
              compute={compute}
              activeTasks={activeTaskList}
              models={models}
              onRefreshColab={refreshColab}
              onRefreshModels={refreshModels}
              onGoSettings={() => setShowSettingsModal(true)}
              notify={notify}
            />
          )}
        </div>
      </main>

      {/* 手机端底部安全区 4 槽位导航栏 */}
      <nav className="fixed bottom-0 inset-x-0 z-30 border-t border-studio-border dark:border-neutral-800 bg-studio-card/95 backdrop-blur md:hidden safe-bottom">
        <div className="grid grid-cols-4">
          {[...TOP_TABS, { id: "compute", label: "机器额度", icon: Cpu }].map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`relative flex flex-col items-center justify-center py-2 text-[11px] font-medium ${
                  active ? "text-studio-ink font-semibold" : "text-studio-muted"
                }`}
              >
                <Icon className="h-5 w-5 mb-0.5" />
                <span>{item.label}</span>
                {item.id === "library" && activeTaskList.length > 0 && (
                  <span className="absolute right-5 top-1.5 h-2 w-2 rounded-full bg-studio-accent" />
                )}
              </button>
            );
          })}
        </div>
      </nav>

      {/* 弹出式「设置」模态弹窗（关掉仍在当前编辑页，不丢草稿） */}
      {showSettingsModal && (
        <div
          role="dialog"
          aria-modal="true"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-3 sm:p-6 overflow-y-auto"
          onClick={(e) => {
            if (e.target === e.currentTarget) setShowSettingsModal(false);
          }}
        >
          <div className="w-full max-w-3xl max-h-[90vh] overflow-y-auto rounded-3xl border border-studio-border dark:border-neutral-800 bg-studio-card p-5 sm:p-6 shadow-2xl my-auto">
            <SettingsPage
              theme={theme}
              onThemeChange={setTheme}
              notify={notify}
              onClose={() => setShowSettingsModal(false)}
              onSettingsSaved={() => {
                refreshCompute(false);
                refreshColab(false);
                refreshModels();
              }}
              onOAuthChanged={() => {
                refreshOAuth();
                refreshColab(true);
              }}
            />
          </div>
        </div>
      )}

      {/* 全局轻提示 Toast */}
      {toast && (
        <div className="fixed bottom-20 md:bottom-6 right-4 z-[70] max-w-sm rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-4 py-2.5 text-xs font-medium shadow-lg">
          <span className={toast.type === "error" ? "text-red-600 dark:text-red-400" : ""}>
            {toast.message}
          </span>
        </div>
      )}
    </div>
  );
}
