import React, { useEffect, useState } from "react";
import {
  Check,
  ChevronDown,
  Copy,
  ExternalLink,
  FolderSync,
  KeyRound,
  Lock,
  Monitor,
  Moon,
  Plus,
  RefreshCw,
  ShieldCheck,
  Sun,
  Trash2,
  Unlink,
  X,
} from "lucide-react";
import { api, formatTime } from "../api";

/**
 * 弹窗式设置面板（深度对标 Drawing Studio）：
 * - 高频区块直接展开：外观（浅/深/跟随系统）、账号授权（Colab 多槽位 / Drive 左右双卡）、Google Drive 目录与本地瘦身
 * - 低频区块默认折叠手风琴：运行与目录配置、API 密钥、管理员密码、高级扩展（S3 / 第三方算力）
 */
export function SettingsPage({
  theme,
  onThemeChange,
  notify,
  onSettingsSaved,
  onOAuthChanged,
  onClose,
}) {
  const [settings, setSettings] = useState(null);
  const [oauthData, setOauthData] = useState(null);
  const [apiKeys, setApiKeys] = useState([]);
  const [reqLogs, setReqLogs] = useState([]);
  const [workerToken, setWorkerToken] = useState("");
  const [showWorkerToken, setShowWorkerToken] = useState(false);

  // 高频配置：存储与 Drive 目录
  const [storageBackend, setStorageBackend] = useState("gdrive");
  const [gdriveFolderUrl, setGdriveFolderUrl] = useState("");
  const [gdriveRootId, setGdriveRootId] = useState("");
  const [gdriveRootName, setGdriveRootName] = useState("GPTSoVITSStudio");
  const [autoPruneLocal, setAutoPruneLocal] = useState(false);
  const [idleMinutes, setIdleMinutes] = useState(60);
  const [saving, setSaving] = useState(false);
  const [pruning, setPruning] = useState(false);

  // 新增槽位弹窗
  const [showAddSlot, setShowAddSlot] = useState(false);
  const [slotIdInput, setSlotIdInput] = useState("");
  const [slotLabelInput, setSlotLabelInput] = useState("");

  // 统一授权弹窗
  const [authModal, setAuthModal] = useState(null);
  const [authTab, setAuthTab] = useState("pkce");
  const [clientId, setClientId] = useState("");
  const [clientSecret, setClientSecret] = useState("");
  const [authUrl, setAuthUrl] = useState("");
  const [flowId, setFlowId] = useState("");
  const [codeInput, setCodeInput] = useState("");
  const [jsonInput, setJsonInput] = useState("");
  const [authBusy, setAuthBusy] = useState(false);

  // 高级扩展
  const [s3Endpoint, setS3Endpoint] = useState("");
  const [s3Region, setS3Region] = useState("auto");
  const [s3Bucket, setS3Bucket] = useState("");
  const [s3Prefix, setS3Prefix] = useState("gpt-sovits-studio");
  const [s3AccessKey, setS3AccessKey] = useState("");
  const [s3SecretKey, setS3SecretKey] = useState("");
  const [providerType, setProviderType] = useState("manual");
  const [publicBaseUrl, setPublicBaseUrl] = useState("");
  const [runpodPodId, setRunpodPodId] = useState("");
  const [runpodApiKey, setRunpodApiKey] = useState("");
  const [autodlUuid, setAutodlUuid] = useState("");
  const [autodlToken, setAutodlToken] = useState("");

  // API Key 与管理员密码
  const [newKeyName, setNewKeyName] = useState("");
  const [createdKeyPlain, setCreatedKeyPlain] = useState("");
  const [oldPwd, setOldPwd] = useState("");
  const [newPwd, setNewPwd] = useState("");
  const [copiedId, setCopiedId] = useState("");

  async function loadAll() {
    try {
      const [s, oa, k, l, wt] = await Promise.all([
        api.getSettings(),
        api.oauthStatus(),
        api.listApiKeys(),
        api.listRequestLogs(),
        api.getWorkerToken(),
      ]);
      setSettings(s);
      setOauthData(oa);
      setApiKeys(k.items || []);
      setReqLogs(l.items || []);
      setWorkerToken(wt.worker_token || "");

      setStorageBackend(s.storage?.backend || "local");
      setGdriveFolderUrl(s.storage?.gdrive?.root_folder_url || "");
      setGdriveRootId(s.storage?.gdrive?.root_folder_id || "");
      setGdriveRootName(s.storage?.gdrive?.root_folder_name || "GPTSoVITSStudio");
      setAutoPruneLocal(Boolean(s.storage?.gdrive?.auto_prune_local));
      setIdleMinutes(s.compute?.idle_timeout_minutes || 60);

      setS3Endpoint(s.storage?.s3?.endpoint_url || "");
      setS3Region(s.storage?.s3?.region || "auto");
      setS3Bucket(s.storage?.s3?.bucket || "");
      setS3Prefix(s.storage?.s3?.prefix || "gpt-sovits-studio");
      setS3AccessKey(s.storage?.s3?.access_key_id || "");
      setProviderType(s.compute?.provider || "manual");
      setPublicBaseUrl(s.public_base_url || "");
      setRunpodPodId(s.compute?.runpod?.pod_id || "");
      setAutodlUuid(s.compute?.autodl?.instance_uuid || "");
    } catch (err) {
      notify(err.message || "读取设置失败", "error");
    }
  }

  useEffect(() => {
    loadAll();
    const onMsg = (ev) => {
      if (ev.data?.type === "gsv-oauth-done") {
        notify(`${String(ev.data.purpose || "").toUpperCase()} 授权已完成`);
        setAuthModal(null);
        loadAll();
        onOAuthChanged?.();
      }
    };
    window.addEventListener("message", onMsg);
    return () => window.removeEventListener("message", onMsg);
  }, []);

  function copyText(id, text) {
    navigator.clipboard?.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(""), 1600);
  }

  function handleFolderUrlChange(val) {
    setGdriveFolderUrl(val);
    const m = val.match(/\/folders\/([A-Za-z0-9_-]{10,})/);
    if (m) {
      setGdriveRootId(m[1]);
    }
  }

  function openAuthModal(purpose, accountId = "", label = "") {
    setAuthModal({ purpose, accountId, label });
    setAuthTab("pkce");
    setClientId("");
    setClientSecret("");
    setAuthUrl("");
    setFlowId("");
    setCodeInput("");
    setJsonInput("");
  }

  async function handleSwitchColabSlot(accountId) {
    try {
      await api.setActiveColabAccount(accountId);
      notify("已切换当前 Colab 算力账号");
      await loadAll();
      onOAuthChanged?.();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleCreateSlot(e) {
    e.preventDefault();
    try {
      const res = await api.createColabAccount({
        account_id: slotIdInput.trim(),
        label: slotLabelInput.trim() || slotIdInput.trim() || "备用算力",
      });
      setShowAddSlot(false);
      setSlotIdInput("");
      setSlotLabelInput("");
      notify(`已新增 Colab 账号槽位：${res.account?.label || res.account?.id}`);
      await loadAll();
      onOAuthChanged?.();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleDeleteCurrentSlot() {
    const activeId = oauthData?.active_colab_account;
    if (!activeId || activeId === "default") {
      notify("主账号 (default) 不可删除，如需清除请点击「解绑」", "error");
      return;
    }
    if (!window.confirm(`确定删除 Colab 槽位「${activeId}」及其凭据文件吗？`)) return;
    try {
      await api.deleteColabAccount(activeId);
      notify(`已删除槽位 ${activeId}`);
      await loadAll();
      onOAuthChanged?.();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleTestOAuth(purpose, accountId = "") {
    try {
      const res = await api.oauthTest(purpose, accountId);
      notify(res.detail || (res.ok ? "连接正常" : "连接失败"), res.ok ? "ok" : "error");
      await loadAll();
      onOAuthChanged?.();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleDisconnect(purpose, accountId = "") {
    const label = purpose === "colab" ? `Colab 槽位 (${accountId || "default"})` : "Google Drive";
    if (!window.confirm(`确定解绑 ${label} 的本地授权凭据吗？`)) return;
    try {
      await api.oauthDisconnect(purpose, accountId);
      notify(`已解绑 ${label}`);
      await loadAll();
      onOAuthChanged?.();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleStartPkce(flowMode) {
    if (!authModal) return;
    setAuthBusy(true);
    try {
      const res = await api.oauthStart(authModal.purpose, {
        account_id: authModal.accountId || undefined,
        label: authModal.label || "",
        client_id: clientId.trim(),
        client_secret: clientSecret.trim(),
        flow_mode: flowMode,
      });
      setAuthUrl(res.auth_url);
      setFlowId(res.flow_id);
      if (flowMode === "web_callback") {
        window.open(res.auth_url, "gsv_oauth_popup", "width=540,height=680");
        notify("已打开 Google 授权弹窗，完成后将自动回传");
      } else {
        notify("授权链接已生成，请打开链接登录并粘贴跳转后的完整地址");
      }
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setAuthBusy(false);
    }
  }

  async function handleExchangeCode() {
    if (!authModal || !codeInput.trim()) return;
    setAuthBusy(true);
    try {
      const res = await api.oauthExchange(authModal.purpose, {
        code_or_url: codeInput.trim(),
        flow_id: flowId,
      });
      notify(`授权成功（${res.account_email || "已绑定"}）`);
      if (authModal.purpose === "drive") {
        await api.patchSettings({ storage: { backend: "gdrive" } });
      }
      setAuthModal(null);
      await loadAll();
      onOAuthChanged?.();
      onSettingsSaved?.();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setAuthBusy(false);
    }
  }

  async function handleImportJson() {
    if (!authModal || !jsonInput.trim()) return;
    setAuthBusy(true);
    try {
      const res = await api.oauthImport(authModal.purpose, {
        credentials: jsonInput.trim(),
        account_id: authModal.accountId || undefined,
        label: authModal.label || "",
        verify: true,
      });
      notify(`凭据导入并验活成功（${res.account_email || "已绑定"}）`);
      if (authModal.purpose === "drive") {
        await api.patchSettings({ storage: { backend: "gdrive" } });
      }
      setAuthModal(null);
      await loadAll();
      onOAuthChanged?.();
      onSettingsSaved?.();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setAuthBusy(false);
    }
  }

  async function handleSaveAllSettings() {
    setSaving(true);
    try {
      const secrets = {};
      if (s3SecretKey.trim()) secrets.s3_secret_access_key = s3SecretKey.trim();
      if (runpodApiKey.trim()) secrets.runpod_api_key = runpodApiKey.trim();
      if (autodlToken.trim()) secrets.autodl_api_token = autodlToken.trim();
      await api.patchSettings({
        public_base_url: publicBaseUrl.trim(),
        storage: {
          backend: storageBackend,
          gdrive: {
            root_folder_url: gdriveFolderUrl.trim(),
            root_folder_id: gdriveRootId.trim(),
            root_folder_name: gdriveRootName.trim() || "GPTSoVITSStudio",
            auto_prune_local: autoPruneLocal,
          },
          s3: {
            endpoint_url: s3Endpoint.trim(),
            region: s3Region.trim() || "auto",
            bucket: s3Bucket.trim(),
            prefix: s3Prefix.trim(),
            access_key_id: s3AccessKey.trim(),
          },
        },
        compute: {
          provider: providerType,
          idle_timeout_minutes: Math.max(1, Number(idleMinutes) || 30),
          runpod: { pod_id: runpodPodId.trim() },
          autodl: { instance_uuid: autodlUuid.trim() },
        },
        secrets,
      });
      setS3SecretKey("");
      setRunpodApiKey("");
      setAutodlToken("");
      notify("设置已保存");
      await loadAll();
      onSettingsSaved?.();
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setSaving(false);
    }
  }

  async function handlePruneLocal() {
    setPruning(true);
    try {
      const res = await api.pruneLocalStorage();
      notify(res.detail, res.ok ? "ok" : "error");
    } catch (err) {
      notify(err.message, "error");
    } finally {
      setPruning(false);
    }
  }

  const colabAccounts = oauthData?.colab_accounts || [];
  const activeColabId = oauthData?.active_colab_account || "default";
  const activeColab =
    colabAccounts.find((a) => a.id === activeColabId) || oauthData?.colab || {};
  const driveInfo = oauthData?.drive || {};
  const origin = publicBaseUrl || window.location.origin;
  const openaiCurl = `curl -X POST "${origin}/v1/audio/speech" -H "Authorization: Bearer ${
    createdKeyPlain || "gsv-your-api-key"
  }" -H "Content-Type: application/json" -d '{"model":"gpt-sovits","voice":"default","input":"你好，这是语音合成接口测试。","speed":1.0}' --output speech.wav`;

  return (
    <div className="space-y-5 min-w-0">
      {/* 弹窗头部 */}
      {onClose && (
        <div className="flex items-center justify-between border-b border-studio-border dark:border-neutral-800 pb-3.5">
          <h2 className="text-base font-bold">设置</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭设置"
            className="rounded-xl p-1.5 text-neutral-500 hover:bg-neutral-100 dark:hover:bg-neutral-800 hover:text-neutral-900 dark:hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>
      )}

      {/* 1. 外观 */}
      <section className="space-y-2.5">
        <h3 className="text-xs font-semibold text-studio-muted">外观</h3>
        <div className="grid grid-cols-3 gap-2.5">
          {[
            { id: "light", label: "浅色", icon: Sun },
            { id: "dark", label: "深色", icon: Moon },
            { id: "system", label: "跟随系统", icon: Monitor },
          ].map((item) => {
            const Icon = item.icon;
            const active = theme === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onThemeChange(item.id)}
                className={`flex flex-col items-center justify-center gap-1.5 rounded-2xl border py-3.5 text-xs font-medium transition ${
                  active
                    ? "border-neutral-900 dark:border-neutral-100 bg-neutral-50 dark:bg-neutral-800 text-neutral-900 dark:text-white"
                    : "border-studio-border dark:border-neutral-800 bg-studio-card text-studio-muted hover:bg-neutral-50 dark:hover:bg-neutral-800/60"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* 2. 账号授权（Google Colab / Google Drive 左右双卡） */}
      <section className="space-y-3">
        <div>
          <h3 className="text-sm font-semibold">账号授权（Google Colab / Google Drive）</h3>
          <p className="text-xs text-studio-muted mt-0.5 leading-relaxed">
            支持零公网回调 PKCE 授权、同源 HTTPS 弹窗回调，或直接导入已有凭据 JSON。Colab 支持主账号及按需新增多账号槽位，关机状态下可随时切换。
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowAddSlot(true)}
            className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>新增 Colab 账号</span>
          </button>
          {activeColabId !== "default" && (
            <button
              type="button"
              onClick={handleDeleteCurrentSlot}
              className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs font-medium hover:bg-red-50 hover:text-red-700"
            >
              <span>删除槽位 ({activeColabId})</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => {
              loadAll();
              notify("已刷新授权状态");
            }}
            className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>刷新状态</span>
          </button>
        </div>

        <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
          {/* 左卡：Google Colab */}
          <div className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/50 p-4 flex flex-col justify-between space-y-3.5">
            <div className="space-y-2.5">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h4 className="text-sm font-semibold">Google Colab（算力账号）</h4>
                  <p className="text-[11px] text-studio-muted mt-0.5 leading-relaxed">
                    用于按需申请与接管 GPU 运行时、查询可用机型与 CU 额度
                  </p>
                </div>
                <span
                  className={`shrink-0 inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                    activeColab.configured
                      ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                      : "bg-neutral-200/80 text-neutral-600 dark:bg-neutral-800 dark:text-neutral-400"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      activeColab.configured ? "bg-emerald-500" : "bg-neutral-400"
                    }`}
                  />
                  {activeColab.configured ? "已授权" : "未授权"}
                </span>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {colabAccounts.map((acc) => {
                  const isCurrent = acc.id === activeColabId;
                  return (
                    <button
                      key={acc.id}
                      type="button"
                      onClick={() => handleSwitchColabSlot(acc.id)}
                      className={`rounded-xl border px-2.5 py-1 text-xs font-medium transition ${
                        isCurrent
                          ? "border-neutral-900 bg-neutral-900 text-white dark:border-neutral-100 dark:bg-neutral-100 dark:text-neutral-950"
                          : "border-studio-border dark:border-neutral-700 bg-studio-card text-studio-ink hover:bg-neutral-100 dark:hover:bg-neutral-800"
                      }`}
                    >
                      {acc.label?.includes(`(${acc.id})`) ? acc.label : `${acc.label} (${acc.id})`}
                      {isCurrent ? " · 当前使用" : ""}
                      {acc.configured ? " ✓" : ""}
                    </button>
                  );
                })}
              </div>

              <div className="space-y-0.5 text-[11px] text-studio-muted">
                <div>
                  槽位：{activeColab.label?.includes(`(${activeColabId})`) ? activeColab.label : `${activeColab.label || "主账号"} (${activeColabId})`}
                  {activeColab.account_email ? ` · ${activeColab.account_email}` : ""}
                </div>
                {activeColab.client_id_preview && (
                  <div className="font-mono truncate">客户端：{activeColab.client_id_preview}</div>
                )}
                <div className="font-mono">文件：{activeColab.path_hint || "colab.json"}</div>
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              <button
                type="button"
                onClick={() => openAuthModal("colab", activeColabId, activeColab.label || "")}
                className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 text-xs font-medium hover:bg-neutral-100 dark:hover:bg-neutral-800"
              >
                <KeyRound className="h-3.5 w-3.5" />
                <span>{activeColab.configured ? "重新授权 / 换号" : "绑定授权"}</span>
              </button>
              <button
                type="button"
                disabled={!activeColab.configured}
                onClick={() => handleTestOAuth("colab", activeColabId)}
                className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 text-xs font-medium hover:bg-neutral-100 dark:hover:bg-neutral-800 disabled:opacity-40"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>测试连通性</span>
              </button>
              {activeColab.configured && (
                <button
                  type="button"
                  onClick={() => handleDisconnect("colab", activeColabId)}
                  className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 text-xs font-medium hover:bg-red-50 hover:text-red-700"
                >
                  <Unlink className="h-3.5 w-3.5" />
                  <span>解绑</span>
                </button>
              )}
            </div>
          </div>

          {/* 右卡：Google Drive */}
          <div className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-neutral-50/50 dark:bg-neutral-950/50 p-4 flex flex-col justify-between space-y-3.5">
            <div className="space-y-2.5">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h4 className="text-sm font-semibold">Google Drive（存储账号）</h4>
                  <p className="text-[11px] text-studio-muted mt-0.5 leading-relaxed">
                    用于保存参考音频、生成的 WAV 作品与扫描同步模型权重（可与 Colab 不同账号）
                  </p>
                </div>
                <span
                  className={`shrink-0 inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${
                    driveInfo.configured
                      ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                      : "bg-neutral-200/80 text-neutral-600 dark:bg-neutral-800 dark:text-neutral-400"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      driveInfo.configured ? "bg-emerald-500" : "bg-neutral-400"
                    }`}
                  />
                  {driveInfo.configured ? "已授权" : "未授权"}
                </span>
              </div>

              <div className="space-y-0.5 text-[11px] text-studio-muted">
                <div>账号：{driveInfo.account_email || "尚未绑定"}</div>
                {driveInfo.client_id_preview && (
                  <div className="font-mono truncate">客户端：{driveInfo.client_id_preview}</div>
                )}
                <div className="font-mono">
                  文件：{driveInfo.path_hint || "drive.json"} · 目录：{gdriveRootName}/
                </div>
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              <button
                type="button"
                onClick={() => openAuthModal("drive")}
                className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 text-xs font-medium hover:bg-neutral-100 dark:hover:bg-neutral-800"
              >
                <KeyRound className="h-3.5 w-3.5" />
                <span>{driveInfo.configured ? "重新授权 / 换号" : "绑定授权"}</span>
              </button>
              <button
                type="button"
                disabled={!driveInfo.configured}
                onClick={() => handleTestOAuth("drive")}
                className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 text-xs font-medium hover:bg-neutral-100 dark:hover:bg-neutral-800 disabled:opacity-40"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                <span>测试连通性</span>
              </button>
              {driveInfo.configured && (
                <button
                  type="button"
                  onClick={() => handleDisconnect("drive")}
                  className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 text-xs font-medium hover:bg-red-50 hover:text-red-700"
                >
                  <Unlink className="h-3.5 w-3.5" />
                  <span>解绑</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* 3. Google Drive 目录与本地空间瘦身（对标 Drawing Studio） */}
      <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-neutral-50/40 dark:bg-neutral-950/40 p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-semibold">Google Drive 目录</h3>
          <span className="text-[11px] text-studio-muted">
            Drive 授权：{driveInfo.configured ? `已配置（${driveInfo.account_email || "已授权"}）` : "未配置"} · Colab 授权：
            {activeColab.configured ? `已配置（${activeColab.account_email || activeColabId}）` : "未配置"}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div>
            <label className="block text-[11px] text-studio-muted mb-1">
              上传文件夹 URL（粘贴 Drive 链接自动提取 ID）
            </label>
            <input
              type="text"
              value={gdriveFolderUrl}
              onChange={(e) => handleFolderUrlChange(e.target.value)}
              placeholder="https://drive.google.com/drive/folders/..."
              className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-xs font-mono"
            />
          </div>
          <div>
            <label className="block text-[11px] text-studio-muted mb-1">
              Drive 根目录 ID（留空则自动创建 {gdriveRootName}/）
            </label>
            <input
              type="text"
              value={gdriveRootId}
              onChange={(e) => setGdriveRootId(e.target.value)}
              placeholder="自动提取或留空"
              className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-xs font-mono"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <label className="flex items-center gap-2 text-xs cursor-pointer">
            <input
              type="checkbox"
              checked={autoPruneLocal}
              onChange={(e) => setAutoPruneLocal(e.target.checked)}
              className="h-4 w-4 rounded accent-neutral-900 dark:accent-neutral-100"
            />
            <span>Drive 归档成功后自动清理 VPS 本地 WAV 缓存（节省磁盘）</span>
          </label>
          <button
            type="button"
            disabled={pruning}
            onClick={handlePruneLocal}
            className="inline-flex items-center gap-1.5 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs font-medium hover:bg-neutral-100 dark:hover:bg-neutral-800 disabled:opacity-50"
          >
            <FolderSync className="h-3.5 w-3.5" />
            <span>{pruning ? "清理中..." : "立即清理已归档本地音频"}</span>
          </button>
        </div>
      </section>

      {/* 4. 折叠手风琴区（低频项收起，平时只占一行） */}
      <div className="space-y-2">
        {/* 4.1 运行与目录配置 */}
        <details className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card">
          <summary className="cursor-pointer list-none flex items-center justify-between px-4 py-3 text-xs font-semibold">
            <span>运行与目录配置</span>
            <ChevronDown className="h-4 w-4 text-studio-muted" />
          </summary>
          <div className="border-t border-studio-border dark:border-neutral-800 p-4 grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
            <div>
              <label className="block text-[11px] text-studio-muted mb-1">默认存储方式</label>
              <select
                value={storageBackend}
                onChange={(e) => setStorageBackend(e.target.value)}
                className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2"
              >
                <option value="local">本机 / VPS 硬盘（离线秒开）</option>
                <option value="gdrive">Google Drive 云盘（推荐）</option>
                <option value="s3">S3 / Cloudflare R2 / OSS</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] text-studio-muted mb-1">Drive 默认文件夹名</label>
              <input
                type="text"
                value={gdriveRootName}
                onChange={(e) => setGdriveRootName(e.target.value)}
                className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono"
              />
            </div>
            <div>
              <label className="block text-[11px] text-studio-muted mb-1">临时模式空闲自动关机（分钟）</label>
              <input
                type="number"
                min="1"
                max="1440"
                value={idleMinutes}
                onChange={(e) => setIdleMinutes(e.target.value)}
                className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono"
              />
            </div>
          </div>
        </details>

        {/* 4.2 API 密钥 */}
        <details className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card">
          <summary className="cursor-pointer list-none flex items-center justify-between px-4 py-3 text-xs font-semibold">
            <span>API 密钥（给 AI Agent / 机器人调用 · {apiKeys.filter((k) => !k.revoked).length} 个生效）</span>
            <ChevronDown className="h-4 w-4 text-studio-muted" />
          </summary>
          <div className="border-t border-studio-border dark:border-neutral-800 p-4 space-y-3 text-xs">
            <form
              onSubmit={async (e) => {
                e.preventDefault();
                if (!newKeyName.trim()) return;
                try {
                  const res = await api.createApiKey(newKeyName.trim());
                  setCreatedKeyPlain(res.key);
                  setNewKeyName("");
                  notify("新 API 密钥已生成，请立即复制保存");
                  loadAll();
                } catch (err) {
                  notify(err.message, "error");
                }
              }}
              className="flex gap-2"
            >
              <input
                type="text"
                value={newKeyName}
                onChange={(e) => setNewKeyName(e.target.value)}
                placeholder="备注名称（如：飞书机器人 / OpenClaw）"
                className="flex-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2"
              />
              <button
                type="submit"
                className="inline-flex items-center gap-1 rounded-xl bg-neutral-900 dark:bg-neutral-100 px-3.5 py-2 font-semibold text-white dark:text-neutral-950"
              >
                <Plus className="h-3.5 w-3.5" /> 创建
              </button>
            </form>

            {createdKeyPlain && (
              <div className="rounded-xl border border-emerald-300 bg-emerald-50 dark:bg-emerald-950/40 p-3 space-y-1">
                <div className="flex items-center justify-between font-semibold text-emerald-900 dark:text-emerald-200">
                  <span>新密钥（仅显示一次）：</span>
                  <button
                    type="button"
                    onClick={() => copyText("apikey", createdKeyPlain)}
                    className="inline-flex items-center gap-1 rounded bg-emerald-700 px-2 py-0.5 text-[11px] text-white"
                  >
                    {copiedId === "apikey" ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                    复制
                  </button>
                </div>
                <code className="block break-all font-mono text-[11px]">{createdKeyPlain}</code>
              </div>
            )}

            {apiKeys.length > 0 && (
              <div className="divide-y divide-neutral-100 dark:divide-neutral-800 rounded-xl border border-studio-border dark:border-neutral-800">
                {apiKeys.map((k) => (
                  <div key={k.id} className="flex items-center justify-between gap-2 px-3 py-2">
                    <div className="min-w-0">
                      <span className="font-medium">{k.name}</span>
                      <span className="ml-2 font-mono text-studio-muted">{k.key_prefix}</span>
                      {k.revoked && <span className="ml-2 text-[10px] text-studio-muted">(已吊销)</span>}
                    </div>
                    <div className="flex items-center gap-2.5 text-[11px] text-studio-muted shrink-0">
                      <span className="font-mono">调用 {k.call_count} 次</span>
                      {!k.revoked && (
                        <button
                          type="button"
                          onClick={async () => {
                            await api.revokeApiKey(k.id);
                            notify("密钥已吊销");
                            loadAll();
                          }}
                          className="text-red-600 hover:underline inline-flex items-center gap-0.5"
                        >
                          <Trash2 className="h-3 w-3" /> 吊销
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="rounded-xl bg-neutral-950 p-3 text-neutral-200 space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-neutral-400">OpenAI 兼容接口 cURL 示例（/v1/audio/speech）</span>
                <button
                  type="button"
                  onClick={() => copyText("curl", openaiCurl)}
                  className="inline-flex items-center gap-1 rounded bg-neutral-800 px-2 py-0.5"
                >
                  {copiedId === "curl" ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
                  复制
                </button>
              </div>
              <pre className="whitespace-pre-wrap break-all font-mono text-[11px] text-neutral-300">
                {openaiCurl}
              </pre>
            </div>
            {reqLogs.length > 0 && (
              <div className="max-h-32 overflow-auto rounded-lg border border-studio-border dark:border-neutral-800 font-mono text-[11px]">
                {reqLogs.slice(0, 10).map((r) => (
                  <div key={r.id} className="flex justify-between px-2.5 py-1 border-b border-neutral-100 dark:border-neutral-800 last:border-0">
                    <span>{r.method} {r.path}</span>
                    <span className="text-studio-muted">HTTP {r.status_code} · {r.duration_ms}ms · {formatTime(r.created_at)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </details>

        {/* 4.3 管理员密码 */}
        <details className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card">
          <summary className="cursor-pointer list-none flex items-center justify-between px-4 py-3 text-xs font-semibold">
            <span>管理员密码</span>
            <ChevronDown className="h-4 w-4 text-studio-muted" />
          </summary>
          <div className="border-t border-studio-border dark:border-neutral-800 p-4">
            <form
              onSubmit={async (e) => {
                e.preventDefault();
                try {
                  await api.changePassword(oldPwd, newPwd);
                  setOldPwd("");
                  setNewPwd("");
                  notify("管理员密码已修改");
                } catch (err) {
                  notify(err.message, "error");
                }
              }}
              className="grid grid-cols-1 gap-2.5 sm:grid-cols-3 text-xs"
            >
              <input
                type="password"
                required
                value={oldPwd}
                onChange={(e) => setOldPwd(e.target.value)}
                placeholder="当前管理员密码"
                className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2"
              />
              <input
                type="password"
                required
                minLength={6}
                value={newPwd}
                onChange={(e) => setNewPwd(e.target.value)}
                placeholder="新密码（至少 6 位）"
                className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2"
              />
              <button
                type="submit"
                className="inline-flex items-center justify-center gap-1 rounded-xl bg-neutral-900 dark:bg-neutral-100 px-4 py-2 font-semibold text-white dark:text-neutral-950"
              >
                <Lock className="h-3.5 w-3.5" /> 更新密码
              </button>
            </form>
          </div>
        </details>

        {/* 4.4 高级扩展（S3 / 外部 GPU Worker） */}
        <details className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card">
          <summary className="cursor-pointer list-none flex items-center justify-between px-4 py-3 text-xs font-semibold text-studio-muted">
            <span>高级扩展：S3 / Cloudflare R2 存储与第三方 GPU Worker</span>
            <ChevronDown className="h-4 w-4" />
          </summary>
          <div className="border-t border-studio-border dark:border-neutral-800 p-4 space-y-3 text-xs">
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              <input
                type="text"
                value={s3Endpoint}
                onChange={(e) => setS3Endpoint(e.target.value)}
                placeholder="S3/R2 Endpoint URL"
                className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono"
              />
              <input
                type="text"
                value={s3Bucket}
                onChange={(e) => setS3Bucket(e.target.value)}
                placeholder="S3 Bucket 名称"
                className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono"
              />
              <input
                type="text"
                value={s3AccessKey}
                onChange={(e) => setS3AccessKey(e.target.value)}
                placeholder="S3 Access Key ID"
                className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono"
              />
              <input
                type="password"
                value={s3SecretKey}
                onChange={(e) => setS3SecretKey(e.target.value)}
                placeholder={settings?.secrets_status?.has_s3_secret_key ? "S3 Secret Key（已保存，留空不变）" : "S3 Secret Key"}
                className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono"
              />
              <select
                value={providerType}
                onChange={(e) => setProviderType(e.target.value)}
                className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2"
              >
                <option value="manual">通用远程 / 自建 Docker Worker</option>
                <option value="runpod">RunPod Cloud GPU</option>
                <option value="autodl">AutoDL 算力云</option>
              </select>
              <input
                type="text"
                value={publicBaseUrl}
                onChange={(e) => setPublicBaseUrl(e.target.value)}
                placeholder="控制面公网地址（远端 Worker 回连用）"
                className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono"
              />
              {providerType === "runpod" && (
                <>
                  <input type="text" value={runpodPodId} onChange={(e) => setRunpodPodId(e.target.value)} placeholder="RunPod Pod ID" className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono" />
                  <input type="password" value={runpodApiKey} onChange={(e) => setRunpodApiKey(e.target.value)} placeholder="RunPod API Key（留空不变）" className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono" />
                </>
              )}
              {providerType === "autodl" && (
                <>
                  <input type="text" value={autodlUuid} onChange={(e) => setAutodlUuid(e.target.value)} placeholder="AutoDL 实例 UUID" className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono" />
                  <input type="password" value={autodlToken} onChange={(e) => setAutodlToken(e.target.value)} placeholder="AutoDL Token（留空不变）" className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono" />
                </>
              )}
            </div>

            <div className="rounded-xl bg-neutral-950 p-3 text-neutral-200 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
              <span className="break-all">
                WORKER_TOKEN={showWorkerToken ? workerToken : "••••••••••••••••••••"}
              </span>
              <div className="flex gap-1.5">
                <button type="button" onClick={() => setShowWorkerToken((v) => !v)} className="rounded bg-neutral-800 px-2 py-0.5">
                  {showWorkerToken ? "隐藏" : "显示"}
                </button>
                <button type="button" onClick={() => copyText("wt", workerToken)} className="rounded bg-neutral-800 px-2 py-0.5">
                  {copiedId === "wt" ? "已复制" : "复制"}
                </button>
              </div>
            </div>
          </div>
        </details>
      </div>

      {/* 底部统一保存按钮 */}
      <div className="flex items-center justify-end gap-2 pt-1">
        <button
          type="button"
          onClick={async () => {
            const r = await api.testStorage();
            notify(r.detail, r.ok ? "ok" : "error");
          }}
          className="rounded-xl border border-studio-border dark:border-neutral-700 px-4 py-2 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800"
        >
          测试存储连通性
        </button>
        <button
          type="button"
          disabled={saving}
          onClick={handleSaveAllSettings}
          className="rounded-xl bg-neutral-900 dark:bg-neutral-100 px-5 py-2 text-xs font-semibold text-white dark:text-neutral-950 hover:opacity-90 disabled:opacity-50"
        >
          {saving ? "保存中..." : "保存设置"}
        </button>
      </div>

      {/* 子弹窗：新增 Colab 槽位 */}
      {showAddSlot && (
        <div className="fixed inset-0 z-[60] flex items-center justify-center bg-black/45 p-4">
          <div className="w-full max-w-sm rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-5 shadow-xl space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">新增 Colab 算力账号槽位</h3>
              <button type="button" onClick={() => setShowAddSlot(false)} className="rounded-lg p-1 text-neutral-400">
                <X className="h-4 w-4" />
              </button>
            </div>
            <form onSubmit={handleCreateSlot} className="space-y-3 text-xs">
              <input
                required
                type="text"
                value={slotLabelInput}
                onChange={(e) => setSlotLabelInput(e.target.value)}
                placeholder="显示名称（如：主力算力 / 备用算力）"
                className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2"
              />
              <input
                type="text"
                value={slotIdInput}
                onChange={(e) => setSlotIdInput(e.target.value)}
                placeholder="槽位英文 ID（选填，留空自动编号）"
                className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono"
              />
              <div className="flex justify-end gap-2">
                <button type="button" onClick={() => setShowAddSlot(false)} className="rounded-xl border border-studio-border px-3.5 py-2">
                  取消
                </button>
                <button type="submit" className="rounded-xl bg-neutral-900 dark:bg-neutral-100 px-4 py-2 font-semibold text-white dark:text-neutral-950">
                  创建
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* 子弹窗：统一 OAuth2 授权向导 */}
      {authModal && (
        <div className="fixed inset-0 z-[60] flex items-center justify-center bg-black/45 p-4 overflow-y-auto">
          <div className="w-full max-w-lg rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-5 shadow-xl space-y-4 my-auto">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">
                {authModal.purpose === "colab"
                  ? `授权 Google Colab（${authModal.label || authModal.accountId || "主账号"}）`
                  : "授权 Google Drive 存储"}
              </h3>
              <button type="button" onClick={() => setAuthModal(null)} className="rounded-lg p-1 text-neutral-400">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="grid grid-cols-3 gap-1 rounded-xl bg-neutral-100 dark:bg-neutral-800 p-1 text-xs">
              {[
                { id: "pkce", label: "PKCE 零回调" },
                { id: "web", label: "弹窗回调" },
                { id: "import", label: "粘贴导入 JSON" },
              ].map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setAuthTab(t.id)}
                  className={`rounded-lg py-1.5 font-medium ${
                    authTab === t.id ? "bg-studio-card text-studio-ink shadow-sm" : "text-studio-muted"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {authTab !== "import" ? (
              <div className="space-y-3 text-xs">
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <input type="text" value={clientId} onChange={(e) => setClientId(e.target.value)} placeholder="OAuth Client ID（已绑定可留空复用）" className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono" />
                  <input type="password" value={clientSecret} onChange={(e) => setClientSecret(e.target.value)} placeholder="Client Secret（可选）" className="rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono" />
                </div>
                <div className="flex flex-wrap gap-2">
                  <button type="button" disabled={authBusy} onClick={() => handleStartPkce(authTab === "web" ? "web_callback" : "manual")} className="rounded-xl bg-neutral-900 dark:bg-neutral-100 px-4 py-2 font-semibold text-white dark:text-neutral-950">
                    {authTab === "web" ? "弹窗打开 Google 授权" : "第 1 步：生成授权链接"}
                  </button>
                  {authUrl && authTab === "pkce" && (
                    <a href={authUrl} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 rounded-xl border border-studio-accent bg-studio-accentSoft px-3 py-2 font-medium text-studio-accent">
                      打开授权页 <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  )}
                </div>
                {authUrl && authTab === "pkce" && (
                  <div className="space-y-2">
                    <input type="text" value={codeInput} onChange={(e) => setCodeInput(e.target.value)} placeholder="第 2 步：粘贴跳转后的完整回调 URL 或 code" className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 font-mono" />
                    <button type="button" disabled={authBusy || !codeInput.trim()} onClick={handleExchangeCode} className="w-full rounded-xl bg-neutral-900 dark:bg-neutral-100 py-2 font-semibold text-white dark:text-neutral-950">
                      换取并保存凭据
                    </button>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-3 text-xs">
                <textarea rows={5} value={jsonInput} onChange={(e) => setJsonInput(e.target.value)} placeholder='粘贴包含 client_id 与 refresh_token 的 JSON...' className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card p-3 font-mono text-[11px]" />
                <button type="button" disabled={authBusy || !jsonInput.trim()} onClick={handleImportJson} className="w-full rounded-xl bg-neutral-900 dark:bg-neutral-100 py-2 font-semibold text-white dark:text-neutral-950">
                  {authBusy ? "正在验证..." : "导入凭据并联网验活"}
                </button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
