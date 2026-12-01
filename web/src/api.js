/**
 * GPT-SoVITS Studio 控制面 API 客户端封装（含 Colab 多槽位与机器额度接口）。
 */

export const LANGUAGES = [
  { value: "zh", label: "中文 (ZH)" },
  { value: "en", label: "英文 (EN)" },
  { value: "ja", label: "日文 (JA)" },
  { value: "yue", label: "粤语 (YUE)" },
  { value: "ko", label: "韩文 (KO)" },
  { value: "auto", label: "多语混合 (AUTO)" },
];

export const SPLIT_METHODS = [
  { value: "cut5", label: "按标点智能切分（推荐）" },
  { value: "cut1", label: "凑四句一切" },
  { value: "cut2", label: "凑 50 字一切" },
  { value: "cut3", label: "按中文句号切分" },
  { value: "cut4", label: "按英文句号切分" },
  { value: "cut0", label: "不切分" },
];

export const MODEL_VERSIONS = [
  { value: "v2ProPlus", label: "v2ProPlus · 声纹旗舰（推荐，零样本/微调双优）" },
  { value: "v4", label: "v4 · 48kHz 超清人声（细腻自然）" },
  { value: "v2Pro", label: "v2Pro · 轻量声纹版" },
  { value: "v2", label: "v2 · 经典兼容版" },
];

async function request(path, options = {}) {
  const res = await fetch(path, {
    credentials: "include",
    ...options,
  });
  const text = await res.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!res.ok) {
    const err = new Error(data?.detail || `请求失败 (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

export const api = {
  // 认证
  authStatus: () => request("/api/auth/status"),
  login: (password) =>
    request("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password }),
    }),
  logout: () => request("/api/auth/logout", { method: "POST" }),
  changePassword: (current_password, new_password) =>
    request("/api/auth/password", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ current_password, new_password }),
    }),

  // 声音库
  listVoices: (q = "", lang = "") => {
    const params = new URLSearchParams();
    if (q) params.set("q", q);
    if (lang) params.set("lang", lang);
    const qs = params.toString();
    return request(`/api/voices${qs ? `?${qs}` : ""}`);
  },
  createVoice: (formData) =>
    request("/api/voices", { method: "POST", body: formData }),
  updateVoice: (id, payload) =>
    request(`/api/voices/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteVoice: (id) =>
    request(`/api/voices/${id}`, { method: "DELETE" }),
  transcribeVoice: (id) =>
    request(`/api/voices/${id}/transcribe`, { method: "POST" }),
  trainVoice: (id, formData) =>
    request(`/api/voices/${id}/train`, { method: "POST", body: formData }),
  listTrainingJobs: (voiceId = "") =>
    request(`/api/training-jobs${voiceId ? `?voice_id=${encodeURIComponent(voiceId)}` : ""}`),
  getTrainingJob: (jobId) =>
    request(`/api/training-jobs/${encodeURIComponent(jobId)}`),

  // 任务与历史
  listTasks: (status = "", limit = 80, project = null, favorite = false) => {
    const params = new URLSearchParams({ limit: String(limit) });
    if (status) params.set("status", status);
    if (project !== null && project !== undefined && project !== "") {
      params.set("project", project);
    }
    if (favorite) params.set("favorite", "true");
    return request(`/api/tasks?${params.toString()}`);
  },
  createTask: (formData) =>
    request("/api/tasks", { method: "POST", body: formData }),
  createBatchTasks: (payload) =>
    request("/api/tasks/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  patchTaskMeta: (id, payload) =>
    request(`/api/tasks/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  downloadTasksZip: async (taskIds) => {
    const res = await fetch("/api/tasks/batch-zip", {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ task_ids: taskIds }),
    });
    if (!res.ok) {
      const txt = await res.text();
      let msg = `打包下载失败 (${res.status})`;
      try {
        msg = JSON.parse(txt).detail || msg;
      } catch {}
      throw new Error(msg);
    }
    return res.blob();
  },
  listTextHistory: () => request("/api/texts/history"),
  listProjects: () => request("/api/projects"),
  createProject: (name) =>
    request("/api/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  deleteProject: (id) =>
    request(`/api/projects/${id}`, { method: "DELETE" }),
  listPresets: () => request("/api/presets"),
  savePreset: (name, params) =>
    request("/api/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, params }),
    }),
  deletePreset: (id) =>
    request(`/api/presets/${id}`, { method: "DELETE" }),
  pruneLocalStorage: () =>
    request("/api/storage/prune-local", { method: "POST" }),
  retryTask: (id) =>
    request(`/api/tasks/${id}/retry`, { method: "POST" }),
  cancelTask: (id) =>
    request(`/api/tasks/${id}/cancel`, { method: "POST" }),
  deleteTask: (id) =>
    request(`/api/tasks/${id}`, { method: "DELETE" }),

  // Google Colab 机器与额度（第一公民体验）
  colabStatus: (refresh = false) =>
    request(`/api/colab/status${refresh ? "?refresh=true" : ""}`),
  colabGpus: (account_id = "") =>
    request(`/api/colab/gpus${account_id ? `?account_id=${encodeURIComponent(account_id)}` : ""}`),
  colabStart: (payload) =>
    request("/api/colab/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  colabStop: () => request("/api/colab/stop", { method: "POST" }),
  colabReset: () => request("/api/colab/reset", { method: "POST" }),
  colabRestart: () => request("/api/colab/restart", { method: "POST" }),
  colabSwitchModelVersion: (model_version, reload_if_running = true) =>
    request("/api/colab/model-version", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_version, reload_if_running }),
    }),

  // 统一多槽位 Google Colab & Google Drive 账号授权
  oauthStatus: () => request("/api/oauth/status"),
  createColabAccount: (payload) =>
    request("/api/oauth/colab/accounts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteColabAccount: (accountId) =>
    request(`/api/oauth/colab/accounts/${encodeURIComponent(accountId)}`, {
      method: "DELETE",
    }),
  setActiveColabAccount: (account_id) =>
    request("/api/oauth/colab/active", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ account_id }),
    }),
  oauthStart: (purpose, payload) =>
    request(`/api/oauth/${purpose}/start`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  oauthExchange: (purpose, payload) =>
    request(`/api/oauth/${purpose}/exchange`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  oauthImport: (purpose, payload) =>
    request(`/api/oauth/${purpose}/import`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  oauthTest: (purpose, account_id = "") =>
    request(
      `/api/oauth/${purpose}/test${account_id ? `?account_id=${encodeURIComponent(account_id)}` : ""}`,
      { method: "POST" }
    ),
  oauthDisconnect: (purpose, account_id = "") =>
    request(
      `/api/oauth/${purpose}${account_id ? `?account_id=${encodeURIComponent(account_id)}` : ""}`,
      { method: "DELETE" }
    ),

  // 第三方算力与模型扫描
  computeStatus: (refresh = false) =>
    request(`/api/compute/status${refresh ? "?refresh=true" : ""}`),
  computeStart: () => request("/api/compute/start", { method: "POST" }),
  computeStop: () => request("/api/compute/stop", { method: "POST" }),
  computeMode: (payload) =>
    request("/api/compute/mode", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  computeTest: () => request("/api/compute/test", { method: "POST" }),
  listModels: () => request("/api/models"),
  scanModels: () => request("/api/models/scan", { method: "POST" }),
  testStorage: () => request("/api/storage/test", { method: "POST" }),

  // 系统设置与密钥
  getSettings: () => request("/api/settings"),
  patchSettings: (payload) =>
    request("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listApiKeys: () => request("/api/api-keys"),
  createApiKey: (name) =>
    request("/api/api-keys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  revokeApiKey: (id) =>
    request(`/api/api-keys/${id}`, { method: "DELETE" }),
  listRequestLogs: () => request("/api/request-logs"),
  getWorkerToken: () => request("/api/worker-token"),
  rotateWorkerToken: () =>
    request("/api/worker-token/rotate", { method: "POST" }),
};

export function formatBytes(bytes = 0) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = Number(bytes);
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}

export function formatDurationClock(seconds = 0) {
  const s = Math.max(0, Math.floor(Number(seconds) || 0));
  if (s === 0) return "未运行";
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h} 时 ${m} 分`;
  if (m > 0) return `${m} 分 ${sec} 秒`;
  return `${sec} 秒`;
}

export function formatTime(isoStr) {
  if (!isoStr) return "-";
  try {
    const d = typeof isoStr === "number" ? new Date(isoStr * 1000) : new Date(isoStr);
    return d.toLocaleString("zh-CN", {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    });
  } catch {
    return String(isoStr);
  }
}
