import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BookmarkPlus,
  ChevronDown,
  ChevronUp,
  Clock,
  Download,
  FolderPlus,
  Layers,
  Play,
  Power,
  RefreshCw,
  Save,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Upload,
  Volume2,
  X,
} from "lucide-react";
import { api, formatBytes, LANGUAGES, MODEL_VERSIONS, SPLIT_METHODS } from "../api";
import { AudioRecorderButton } from "../components/AudioRecorderButton";
import { TaskStatusBadge } from "../components/StatusBadge";

/**
 * 语音合成主工作台（Studio）：
 * - 归属项目选择与一键新建项目
 * - 单条模式 / 批量台词一键拆分入队
 * - 历史文案一键回填、参数预设保存与载入、参考音频与切分智能预警
 * - 底部常驻悬浮操作栏（左：GPU 状态点此开机，右：一键生成/批量生成）
 */
export function StudioPage({
  voices,
  models,
  tasks,
  projects,
  presets = [],
  colab,
  compute,
  prefill,
  onClearPrefill,
  onTaskCreated,
  onBatchCreated,
  onVoiceCreated,
  onRefreshProjects,
  onRefreshPresets,
  onRefreshColab,
  onOpenCompute,
  onOpenLibrary,
  notify,
}) {
  const [sourceMode, setSourceMode] = useState("library");
  const [selectedVoiceId, setSelectedVoiceId] = useState(voices[0]?.id || "");
  const [userPickedUpload, setUserPickedUpload] = useState(false);
  const [tempAudioFile, setTempAudioFile] = useState(null);
  const [tempAudioPreviewUrl, setTempAudioPreviewUrl] = useState("");
  const [promptText, setPromptText] = useState("");
  const [promptLang, setPromptLang] = useState("zh");
  const [saveAsVoice, setSaveAsVoice] = useState(false);
  const [saveVoiceName, setSaveVoiceName] = useState("");

  // 归属项目
  const [projectName, setProjectName] = useState("");
  const [creatingProject, setCreatingProject] = useState(false);
  const [newProjectInput, setNewProjectInput] = useState("");

  // 合成文本与批量台词模式
  const [batchMode, setBatchMode] = useState(false);
  const [text, setText] = useState("");
  const [textLang, setTextLang] = useState("zh");
  const [speed, setSpeed] = useState(1.0);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [topK, setTopK] = useState(15);
  const [topP, setTopP] = useState(1.0);
  const [temperature, setTemperature] = useState(1.0);
  const [repetitionPenalty, setRepetitionPenalty] = useState(1.35);
  const [sampleSteps, setSampleSteps] = useState(16);
  const [autoCleanText, setAutoCleanText] = useState(true);
  const [tempDenoise, setTempDenoise] = useState(false);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [splitMethod, setSplitMethod] = useState("cut5");
  const [seed, setSeed] = useState(-1);
  const [gptWeightsKey, setGptWeightsKey] = useState("");
  const [sovitsWeightsKey, setSovitsWeightsKey] = useState("");

  // 参数预设与历史文本弹窗
  const [showPresetsBox, setShowPresetsBox] = useState(false);
  const [presetNameInput, setPresetNameInput] = useState("");
  const [showRecentDrawer, setShowRecentDrawer] = useState(true);
  const [showTextHistory, setShowTextHistory] = useState(false);
  const [textHistory, setTextHistory] = useState([]);

  const [submitting, setSubmitting] = useState(false);
  const [latestTaskId, setLatestTaskId] = useState("");
  const fileInputRef = useRef(null);

  const selectedVoice = useMemo(
    () => voices.find((v) => v.id === selectedVoiceId) || null,
    [voices, selectedVoiceId]
  );

  useEffect(() => {
    if (voices.length > 0) {
      if (!selectedVoiceId) setSelectedVoiceId(voices[0].id);
      if (sourceMode === "upload" && !userPickedUpload && !tempAudioFile) {
        setSourceMode("library");
      }
    } else if (sourceMode === "library") {
      setSourceMode("upload");
    }
  }, [voices, selectedVoiceId, sourceMode, userPickedUpload, tempAudioFile]);

  useEffect(() => {
    if (sourceMode === "library" && selectedVoice) {
      setPromptText(selectedVoice.prompt_text || "");
      setPromptLang(selectedVoice.prompt_lang || "zh");
      setTextLang(selectedVoice.default_text_lang || "zh");
      setSpeed(selectedVoice.default_speed || 1.0);
      setGptWeightsKey(selectedVoice.gpt_weights_key || "");
      setSovitsWeightsKey(selectedVoice.sovits_weights_key || "");
    }
  }, [sourceMode, selectedVoice]);

  useEffect(() => {
    if (!prefill) return;
    if (prefill.voice_id) {
      setUserPickedUpload(false);
      setSourceMode("library");
      setSelectedVoiceId(prefill.voice_id);
    }
    if (prefill.text !== undefined) setText(prefill.text);
    if (prefill.text_lang) setTextLang(prefill.text_lang);
    if (prefill.prompt_text) setPromptText(prefill.prompt_text);
    if (prefill.prompt_lang) setPromptLang(prefill.prompt_lang);
    if (prefill.project_name !== undefined) setProjectName(prefill.project_name);
    if (prefill.speed_factor) setSpeed(Number(prefill.speed_factor));
    if (prefill.top_k !== undefined) setTopK(Number(prefill.top_k));
    if (prefill.top_p !== undefined) setTopP(Number(prefill.top_p));
    if (prefill.temperature !== undefined) setTemperature(Number(prefill.temperature));
    if (prefill.repetition_penalty !== undefined) setRepetitionPenalty(Number(prefill.repetition_penalty));
    if (prefill.sample_steps !== undefined) setSampleSteps(Number(prefill.sample_steps));
    if (prefill.text_split_method) setSplitMethod(prefill.text_split_method);
    if (prefill.seed !== undefined) setSeed(Number(prefill.seed));
    if (prefill.gpt_weights_key !== undefined) setGptWeightsKey(prefill.gpt_weights_key);
    if (prefill.sovits_weights_key !== undefined) setSovitsWeightsKey(prefill.sovits_weights_key);
    onClearPrefill?.();
  }, [prefill, onClearPrefill]);

  useEffect(() => {
    if (!tempAudioFile) {
      setTempAudioPreviewUrl("");
      return;
    }
    const url = URL.createObjectURL(tempAudioFile);
    setTempAudioPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [tempAudioFile]);

  const gptModels = useMemo(() => models.filter((m) => m.kind === "gpt"), [models]);
  const sovitsModels = useMemo(() => models.filter((m) => m.kind === "sovits"), [models]);

  const parsedBatchLines = useMemo(() => {
    if (!batchMode) return [];
    return text
      .split(/\r?\n/)
      .map((line) => line.replace(/^\s*[-*\d]+[.)、\s]+/, "").trim())
      .filter(Boolean);
  }, [batchMode, text]);

  // 智能参数预警规则（借鉴 Drawing Studio 的参数健康检查 + 一键套用推荐）
  const warningHint = useMemo(() => {
    if (text.length > 80 && splitMethod === "cut0") {
      return {
        message: "当前合成文本超过 80 字但关闭了切分（cut0），在 8GB 显存下容易爆显存或尾音失真",
        apply: () => setSplitMethod("cut5"),
        actionText: "一键开启按标点智能切分",
      };
    }
    if (temperature > 1.35 || temperature < 0.4) {
      return {
        message: `当前 Temperature=${temperature} 偏离常规区间（建议 0.8~1.1），可能导致口齿不清或吞字`,
        apply: () => {
          setTemperature(1.0);
          setTopK(15);
          setTopP(1.0);
          setRepetitionPenalty(1.35);
        },
        actionText: "一键套用 GPT-SoVITS 推荐采样参数",
      };
    }
    return null;
  }, [text.length, splitMethod, temperature]);

  async function handleSwitchModelVersion(nextVer) {
    if (!nextVer || switchingModel) return;
    setSwitchingModel(true);
    try {
      const res = await api.colabSwitchModelVersion(nextVer, true);
      onRefreshColab?.(false);
      notify(
        res.reloading
          ? `已切换底模为 ${nextVer}，正在在线 GPU 上热重载引擎（约 25 秒）...`
          : `已切换默认底模为 ${nextVer}，下次开机自动生效`
      );
    } catch (err) {
      notify(err.message || "切换底模失败", "error");
    } finally {
      setSwitchingModel(false);
    }
  }

  const latestTask = useMemo(() => {
    if (latestTaskId) {
      return tasks.find((t) => t.id === latestTaskId) || tasks[0] || null;
    }
    return tasks[0] || null;
  }, [tasks, latestTaskId]);

  async function handleQuickCreateProject(e) {
    e.preventDefault();
    if (!newProjectInput.trim()) return;
    try {
      const created = await api.createProject(newProjectInput.trim());
      setProjectName(created.name);
      setNewProjectInput("");
      setCreatingProject(false);
      onRefreshProjects?.();
      notify(`已创建项目「${created.name}」`);
    } catch (err) {
      notify(err.message, "error");
    }
  }

  async function handleSavePreset() {
    if (!presetNameInput.trim()) {
      notify("请先输入预设名称", "error");
      return;
    }
    try {
      await api.savePreset(presetNameInput.trim(), {
        text_lang: textLang,
        speed_factor: speed,
        top_k: topK,
        top_p: topP,
        temperature,
        text_split_method: splitMethod,
        seed,
      });
      setPresetNameInput("");
      onRefreshPresets?.();
      notify("参数预设已保存");
    } catch (err) {
      notify(err.message, "error");
    }
  }

  function applyPresetById(presetId) {
    const found = presets.find((p) => p.id === presetId);
    if (!found) return;
    const p = found.params || {};
    if (p.text_lang) setTextLang(p.text_lang);
    if (p.speed_factor !== undefined) setSpeed(Number(p.speed_factor));
    if (p.top_k !== undefined) setTopK(Number(p.top_k));
    if (p.top_p !== undefined) setTopP(Number(p.top_p));
    if (p.temperature !== undefined) setTemperature(Number(p.temperature));
    if (p.text_split_method) setSplitMethod(p.text_split_method);
    if (p.seed !== undefined) setSeed(Number(p.seed));
    notify(`已载入预设「${found.name}」`);
  }

  async function openHistoryModal() {
    setShowTextHistory(true);
    try {
      const res = await api.listTextHistory();
      setTextHistory(res.items || []);
    } catch {}
  }

  async function handleSubmit(e) {
    e?.preventDefault();
    if (batchMode) {
      if (parsedBatchLines.length === 0) {
        notify("请在文本框中按行输入至少一条台词", "error");
        return;
      }
      if (!selectedVoiceId) {
        notify("批量台词模式请先从个人声音库选择一个音色", "error");
        return;
      }
      setSubmitting(true);
      try {
        const res = await api.createBatchTasks({
          lines: parsedBatchLines,
          voice_id: selectedVoiceId,
          text_lang: textLang,
          speed_factor: speed,
          top_k: topK,
          top_p: topP,
          temperature,
          repetition_penalty: repetitionPenalty,
          sample_steps: sampleSteps,
          auto_clean_text: autoCleanText,
          text_split_method: splitMethod,
          seed,
          gpt_weights_key: gptWeightsKey,
          sovits_weights_key: sovitsWeightsKey,
          project_name: projectName,
        });
        if (res.items?.[0]) setLatestTaskId(res.items[0].id);
        onBatchCreated?.();
        notify(`已批量提交 ${res.count} 条语音任务到队列`);
      } catch (err) {
        notify(err.message || "批量提交失败", "error");
      } finally {
        setSubmitting(false);
      }
      return;
    }

    if (!text.trim()) {
      notify("请输入需要合成的文字内容", "error");
      return;
    }
    if (sourceMode === "library" && !selectedVoiceId) {
      notify("请先选择一个个人声音，或切换到「临时上传 / 录音」", "error");
      return;
    }
    if (sourceMode === "upload") {
      if (!tempAudioFile) {
        notify("请上传或录制一段参考音频（支持 3 秒 ~ 15 分钟）", "error");
        return;
      }
      if (saveAsVoice && !saveVoiceName.trim()) {
        notify("已勾选保存到声音库，请填写声音名称", "error");
        return;
      }
    }

    const fd = new FormData();
    fd.append("text", text.trim());
    fd.append("text_lang", textLang);
    fd.append("prompt_text", promptText.trim());
    fd.append("prompt_lang", promptLang);
    fd.append("speed_factor", String(speed));
    fd.append("top_k", String(topK));
    fd.append("top_p", String(topP));
    fd.append("temperature", String(temperature));
    fd.append("repetition_penalty", String(repetitionPenalty));
    fd.append("sample_steps", String(sampleSteps));
    fd.append("auto_clean_text", String(autoCleanText));
    fd.append("denoise", String(tempDenoise));
    fd.append("text_split_method", splitMethod);
    fd.append("seed", String(seed));
    fd.append("gpt_weights_key", gptWeightsKey);
    fd.append("sovits_weights_key", sovitsWeightsKey);
    fd.append("project_name", projectName);

    if (sourceMode === "library") {
      fd.append("voice_id", selectedVoiceId);
    } else {
      fd.append("ref_audio", tempAudioFile);
      if (saveAsVoice && saveVoiceName.trim()) {
        fd.append("save_as_voice_name", saveVoiceName.trim());
      }
    }

    setSubmitting(true);
    try {
      const created = await api.createTask(fd);
      setLatestTaskId(created.id);
      onTaskCreated?.(created);
      if (saveAsVoice && saveVoiceName.trim()) {
        onVoiceCreated?.();
        setSaveAsVoice(false);
        setSaveVoiceName("");
      }
      notify(
        created.status === "starting_gpu"
          ? "任务已入队，正在按需启动云端 GPU..."
          : "语音生成任务已提交至队列"
      );
    } catch (err) {
      notify(err.message || "提交任务失败", "error");
    } finally {
      setSubmitting(false);
    }
  }

  const onlineWorkers = compute?.online_worker_count || 0;
  const colabReady = colab?.state === "ready";
  const gpuReady = colabReady || onlineWorkers > 0;
  const projectList = projects?.items || [];

  return (
    <div className="space-y-4 pb-20">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 items-start">
        {/* 左侧主创作表单（7 列） */}
        <form onSubmit={handleSubmit} className="space-y-4 lg:col-span-7">
          {/* 卡片 1：音色与归属项目 */}
          <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-4 sm:p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-bold flex items-center gap-2">
                <Volume2 className="h-4 w-4 text-studio-accent" />
                <span>音色与归属项目</span>
              </h2>
              <div className="inline-flex rounded-xl border border-studio-border dark:border-neutral-700 bg-neutral-100/70 dark:bg-neutral-800 p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    setUserPickedUpload(false);
                    setSourceMode("library");
                  }}
                  disabled={voices.length === 0}
                  className={`rounded-lg px-2.5 py-1 font-medium transition ${
                    sourceMode === "library"
                      ? "bg-studio-card text-studio-ink shadow-sm"
                      : "text-studio-muted disabled:opacity-40"
                  }`}
                >
                  个人声音库 ({voices.length})
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setUserPickedUpload(true);
                    setSourceMode("upload");
                  }}
                  className={`rounded-lg px-2.5 py-1 font-medium transition ${
                    sourceMode === "upload"
                      ? "bg-studio-card text-studio-ink shadow-sm"
                      : "text-studio-muted"
                  }`}
                >
                  临时上传 / 录音
                </button>
              </div>
            </div>

            {/* 归属项目选择器（对标 Drawing Studio） */}
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs text-studio-muted shrink-0">归属项目</span>
              <select
                value={projectName}
                onChange={(e) => setProjectName(e.target.value)}
                className="flex-1 min-w-[160px] rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs"
              >
                <option value="">未分类（按月份归档）</option>
                {projectList.map((p) => (
                  <option key={p.id} value={p.name}>
                    {p.name}（{p.count}）
                  </option>
                ))}
              </select>
              {!creatingProject ? (
                <button
                  type="button"
                  onClick={() => setCreatingProject(true)}
                  title="新建项目"
                  className="inline-flex items-center gap-1 rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800"
                >
                  <FolderPlus className="h-3.5 w-3.5" />
                  <span>新建项目</span>
                </button>
              ) : (
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    autoFocus
                    value={newProjectInput}
                    onChange={(e) => setNewProjectInput(e.target.value)}
                    placeholder="输入项目名"
                    className="w-32 rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1 text-xs"
                  />
                  <button
                    type="button"
                    onClick={handleQuickCreateProject}
                    className="rounded-lg bg-neutral-900 dark:bg-neutral-100 px-2.5 py-1 text-xs font-medium text-white dark:text-neutral-950"
                  >
                    确定
                  </button>
                  <button
                    type="button"
                    onClick={() => setCreatingProject(false)}
                    className="rounded-lg p-1 text-studio-muted"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              )}
            </div>

            {/* 旗舰底模版本切换 */}
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-xs text-studio-muted shrink-0">底模引擎</span>
              <select
                disabled={switchingModel}
                value={colab?.model_version || "v2ProPlus"}
                onChange={(e) => handleSwitchModelVersion(e.target.value)}
                className="flex-1 min-w-[200px] rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs font-medium disabled:opacity-60"
              >
                {MODEL_VERSIONS.map((mv) => (
                  <option key={mv.value} value={mv.value}>
                    {mv.label}
                  </option>
                ))}
              </select>
            </div>

            {sourceMode === "library" && voices.length > 0 ? (
              <div className="space-y-3">
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  {voices.map((v) => {
                    const active = v.id === selectedVoiceId;
                    return (
                      <button
                        type="button"
                        key={v.id}
                        onClick={() => setSelectedVoiceId(v.id)}
                        className={`text-left rounded-xl border p-3 transition ${
                          active
                            ? "border-neutral-900 dark:border-neutral-100 bg-neutral-50 dark:bg-neutral-800/80"
                            : "border-studio-border dark:border-neutral-800 bg-studio-card hover:bg-neutral-50/70 dark:hover:bg-neutral-800/40"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-sm truncate flex items-center gap-1.5">
                            <span className="truncate">{v.name}</span>
                            {(v.gpt_weights_key || v.sovits_weights_key) && (
                              <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-300 shrink-0">
                                专属微调
                              </span>
                            )}
                            {(v.aux_ref_audio_keys?.length || 0) > 0 && (
                              <span className="rounded bg-sky-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-sky-700 dark:text-sky-300 shrink-0">
                                多参考 {1 + v.aux_ref_audio_keys.length}段
                              </span>
                            )}
                          </span>
                          <span className="text-[11px] font-mono uppercase text-studio-muted shrink-0">
                            {v.prompt_lang} · {v.ref_audio_duration ? `${v.ref_audio_duration}s` : "WAV"}
                          </span>
                        </div>
                        <p className="mt-1 text-xs text-studio-muted line-clamp-1">
                          {v.prompt_text || "（未填参考文字，可在声音库一键自动识别）"}
                        </p>
                      </button>
                    );
                  })}
                </div>

                {selectedVoice && (
                  <div className="rounded-xl border border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950/40 p-3 space-y-2">
                    <div className="flex items-center justify-between text-xs text-studio-muted">
                      <span>参考音频试听 · {selectedVoice.name}</span>
                      {selectedVoice.gpt_weights_key && (
                        <span className="rounded bg-studio-card px-1.5 py-0.5 border border-studio-border font-mono text-[11px]">
                          已绑定自定义模型
                        </span>
                      )}
                    </div>
                    <audio
                      key={selectedVoice.id}
                      controls
                      preload="metadata"
                      src={`/api/voices/${selectedVoice.id}/ref-audio`}
                      className="w-full"
                    />
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center gap-2">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.webm"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) setTempAudioFile(f);
                    }}
                  />
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-dashed border-neutral-300 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3.5 py-2 text-xs font-medium hover:border-neutral-900"
                  >
                    <Upload className="h-3.5 w-3.5 text-studio-accent" />
                    <span>{tempAudioFile ? "更换参考音频" : "上传参考音频（支持 3 秒 ~ 15 分钟，超 10 秒自动智能切片融合）"}</span>
                  </button>
                  <AudioRecorderButton
                    onRecorded={(file) => {
                      setTempAudioFile(file);
                      notify("录音完成，已加载为参考音频");
                    }}
                    onError={(msg) => notify(msg, "error")}
                  />
                  {tempAudioFile && (
                    <span className="text-xs text-studio-muted truncate max-w-[200px]">
                      {tempAudioFile.name} ({formatBytes(tempAudioFile.size)})
                    </span>
                  )}
                </div>

                {tempAudioPreviewUrl && (
                  <audio controls src={tempAudioPreviewUrl} className="w-full" />
                )}

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <div className="sm:col-span-2">
                    <label className="block text-xs text-studio-muted mb-1">
                      参考音频对应的文字
                    </label>
                    <input
                      type="text"
                      value={promptText}
                      onChange={(e) => setPromptText(e.target.value)}
                      placeholder="准确填写参考音频中所说的话..."
                      className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-sm"
                    />
                  </div>
                  <div>
                    <label className="block text-xs text-studio-muted mb-1">参考语言</label>
                    <select
                      value={promptLang}
                      onChange={(e) => setPromptLang(e.target.value)}
                      className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-sm"
                    >
                      {LANGUAGES.map((l) => (
                        <option key={l.value} value={l.value}>
                          {l.label}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                <div className="rounded-xl border border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950/40 p-3 space-y-2">
                  <label className="flex items-center gap-2 text-xs font-medium cursor-pointer">
                    <input
                      type="checkbox"
                      checked={tempDenoise}
                      onChange={(e) => setTempDenoise(e.target.checked)}
                      className="rounded accent-neutral-900"
                    />
                    <span>自动人声降噪与响度均衡（祛除房间底噪/混响，减少电音感）</span>
                  </label>
                  <label className="flex items-center gap-2 text-xs font-medium cursor-pointer">
                    <input
                      type="checkbox"
                      checked={saveAsVoice}
                      onChange={(e) => setSaveAsVoice(e.target.checked)}
                      className="rounded accent-neutral-900"
                    />
                    <BookmarkPlus className="h-3.5 w-3.5 text-studio-accent" />
                    <span>生成时顺便保存为「个人声音库」音色</span>
                  </label>
                  {saveAsVoice && (
                    <input
                      type="text"
                      value={saveVoiceName}
                      onChange={(e) => setSaveVoiceName(e.target.value)}
                      placeholder="声音名称（如：温柔旁白 / 我的克隆声）"
                      className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs"
                    />
                  )}
                </div>
              </div>
            )}
          </section>

          {/* 卡片 2：合成台词（支持批量拆分 + 文本历史）与参数 */}
          <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-4 sm:p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-bold flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-studio-accent" />
                <span>{batchMode ? "批量台词文本（每行拆成一条语音）" : "合成文本与参数"}</span>
              </h2>
              <div className="flex items-center gap-1.5 text-xs">
                <button
                  type="button"
                  onClick={() => setBatchMode((v) => !v)}
                  className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 font-medium transition ${
                    batchMode
                      ? "border-neutral-900 bg-neutral-900 text-white dark:border-neutral-100 dark:bg-neutral-100 dark:text-neutral-950"
                      : "border-studio-border dark:border-neutral-700 hover:bg-neutral-50 dark:hover:bg-neutral-800"
                  }`}
                >
                  <Layers className="h-3.5 w-3.5" />
                  <span>{batchMode ? "批量台词中" : "批量台词"}</span>
                </button>
                <button
                  type="button"
                  onClick={openHistoryModal}
                  title="历史合成文本"
                  className="inline-flex items-center gap-1 rounded-lg border border-studio-border dark:border-neutral-700 px-2.5 py-1 text-studio-muted hover:text-studio-ink hover:bg-neutral-50 dark:hover:bg-neutral-800"
                >
                  <Clock className="h-3.5 w-3.5" />
                  <span>历史文案</span>
                </button>
              </div>
            </div>

            <textarea
              rows={batchMode ? 6 : 4}
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder={
                batchMode
                  ? "每行粘贴一句台词（自动过滤行首序号 1. / 2.），例如：\n1. 欢迎收听本期的科技早报。\n2. 今天我们聊聊本地部署语音克隆的最佳实践。\n3. 感谢收听，下期再见！"
                  : "输入需要合成语音的文字内容。支持中/英/日/粤/韩混合，长文本将按标点自动切分以适配 8GB 显存..."
              }
              className="w-full resize-y rounded-xl border border-studio-border dark:border-neutral-700 bg-neutral-50/50 dark:bg-neutral-950/40 p-3.5 text-sm leading-relaxed outline-none focus:border-neutral-900 dark:focus:border-neutral-200 focus:bg-studio-card"
            />

            <div className="flex items-center justify-between text-[11px] text-studio-muted font-mono tabular-nums">
              <span>
                {batchMode
                  ? `已识别 ${parsedBatchLines.length} 条台词，将按顺序批量生成 WAV`
                  : `共 ${text.length} 字`}
              </span>
              {text && (
                <button
                  type="button"
                  onClick={() => setText("")}
                  className="hover:text-studio-ink underline"
                >
                  清空
                </button>
              )}
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs text-studio-muted mb-1.5">合成语言</label>
                <select
                  value={textLang}
                  onChange={(e) => setTextLang(e.target.value)}
                  className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-sm"
                >
                  {LANGUAGES.map((l) => (
                    <option key={l.value} value={l.value}>
                      {l.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1.5">
                  <span className="text-studio-muted">语速倍率</span>
                  <span className="font-mono font-semibold tabular-nums">
                    {Number(speed).toFixed(2)}x
                  </span>
                </div>
                <input
                  type="range"
                  min="0.5"
                  max="2.0"
                  step="0.05"
                  value={speed}
                  onChange={(e) => setSpeed(Number(e.target.value))}
                  className="studio-range w-full mt-1"
                />
                <div className="flex justify-between text-[11px] text-studio-muted mt-0.5">
                  <span>0.5x 偏慢</span>
                  <span>1.0x 标准</span>
                  <span>2.0x 快速</span>
                </div>
              </div>
            </div>

            {/* 智能参数预警条 */}
            {warningHint && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-200 dark:border-amber-900 bg-amber-50/70 dark:bg-amber-950/30 px-3.5 py-2.5 text-xs text-amber-900 dark:text-amber-200">
                <span className="flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 shrink-0 text-amber-600" />
                  <span>{warningHint.message}</span>
                </span>
                {warningHint.apply && (
                  <button
                    type="button"
                    onClick={() => {
                      warningHint.apply();
                      notify("已套用推荐参数");
                    }}
                    className="rounded-lg bg-amber-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-700"
                  >
                    {warningHint.actionText}
                  </button>
                )}
              </div>
            )}

            {/* 折叠：高级参数与模型覆写 */}
            <div className="border-t border-studio-border dark:border-neutral-800 pt-3 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={() => setShowAdvanced((v) => !v)}
                  className="flex items-center gap-1.5 text-xs font-medium text-studio-muted hover:text-studio-ink"
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  <span>高级推理参数与模型覆写</span>
                  {showAdvanced ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                </button>
                <button
                  type="button"
                  onClick={() => setShowPresetsBox((v) => !v)}
                  className="flex items-center gap-1 text-xs font-medium text-studio-muted hover:text-studio-ink"
                >
                  <Save className="h-3.5 w-3.5" />
                  <span>参数预设 ({presets.length})</span>
                </button>
              </div>

              {showAdvanced && (
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">Top-K</label>
                    <input type="number" min="1" max="100" value={topK} onChange={(e) => setTopK(Number(e.target.value))} className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 font-mono" />
                  </div>
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">Top-P</label>
                    <input type="number" min="0.1" max="1" step="0.05" value={topP} onChange={(e) => setTopP(Number(e.target.value))} className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 font-mono" />
                  </div>
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">Temperature</label>
                    <input type="number" min="0.1" max="2" step="0.05" value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 font-mono" />
                  </div>
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">Seed (-1 随机)</label>
                    <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 font-mono" />
                  </div>
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">Repetition Penalty</label>
                    <input type="number" min="1.0" max="2.0" step="0.05" value={repetitionPenalty} onChange={(e) => setRepetitionPenalty(Number(e.target.value))} className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 font-mono" />
                  </div>
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">v4 采样步数</label>
                    <input type="number" min="4" max="32" step="2" value={sampleSteps} onChange={(e) => setSampleSteps(Number(e.target.value))} className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 font-mono" />
                  </div>
                  <div className="col-span-2 flex items-center pt-4">
                    <label className="flex items-center gap-2 text-xs cursor-pointer">
                      <input type="checkbox" checked={autoCleanText} onChange={(e) => setAutoCleanText(e.target.checked)} className="rounded accent-neutral-900" />
                      <span>自动清洗台词中的 Markdown 符号（`**` / `#` / 列表编号）</span>
                    </label>
                  </div>
                  <div className="col-span-2">
                    <label className="block text-[11px] text-studio-muted mb-1">长文本切分方式</label>
                    <select value={splitMethod} onChange={(e) => setSplitMethod(e.target.value)} className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5">
                      {SPLIT_METHODS.map((m) => (
                        <option key={m.value} value={m.value}>{m.label}</option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">GPT 权重 (.ckpt)</label>
                    <select value={gptWeightsKey} onChange={(e) => setGptWeightsKey(e.target.value)} className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2 py-1.5">
                      <option value="">默认预训练</option>
                      {gptModels.map((m) => <option key={m.key} value={m.key}>{m.name}</option>)}
                    </select>
                  </div>
                  <div>
                    <label className="block text-[11px] text-studio-muted mb-1">SoVITS 权重 (.pth)</label>
                    <select value={sovitsWeightsKey} onChange={(e) => setSovitsWeightsKey(e.target.value)} className="w-full rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2 py-1.5">
                      <option value="">默认预训练</option>
                      {sovitsModels.map((m) => <option key={m.key} value={m.key}>{m.name}</option>)}
                    </select>
                  </div>
                </div>
              )}

              {/* 参数组合预设面板 */}
              {showPresetsBox && (
                <div className="rounded-xl border border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950/40 p-3 space-y-2.5 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      defaultValue=""
                      onChange={(e) => {
                        if (e.target.value) applyPresetById(e.target.value);
                        e.target.value = "";
                      }}
                      className="flex-1 min-w-[140px] rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5"
                    >
                      <option value="">载入已保存的参数预设...</option>
                      {presets.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}（{p.params?.speed_factor || 1}x / T={p.params?.temperature || 1}）
                        </option>
                      ))}
                    </select>
                    <input
                      type="text"
                      value={presetNameInput}
                      onChange={(e) => setPresetNameInput(e.target.value)}
                      placeholder="例如：沉稳旁白 / 轻快解说"
                      className="flex-1 min-w-[140px] rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5"
                    />
                    <button
                      type="button"
                      onClick={handleSavePreset}
                      className="rounded-lg bg-neutral-900 dark:bg-neutral-100 px-3 py-1.5 font-semibold text-white dark:text-neutral-950"
                    >
                      保存当前参数
                    </button>
                  </div>
                  {presets.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {presets.map((p) => (
                        <span
                          key={p.id}
                          className="inline-flex items-center gap-1 rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2 py-0.5 text-[11px]"
                        >
                          <button type="button" onClick={() => applyPresetById(p.id)} className="hover:underline">
                            {p.name}
                          </button>
                          <button
                            type="button"
                            onClick={async () => {
                              await api.deletePreset(p.id);
                              onRefreshPresets?.();
                              notify("已删除预设");
                            }}
                            className="text-neutral-400 hover:text-red-600"
                          >
                            <Trash2 className="h-3 w-3" />
                          </button>
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
        </form>

        {/* 右侧输出试听与最近 3 条任务抽屉（5 列） */}
        <div className="space-y-4 lg:col-span-5">
          <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-4 sm:p-5 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-bold">最新合成输出</h2>
              {latestTask && <TaskStatusBadge status={latestTask.status} />}
            </div>

            {!latestTask ? (
              <div className="rounded-xl border border-dashed border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950/40 px-4 py-10 text-center text-xs text-studio-muted">
                尚未提交合成任务。在左侧选好音色并输入台词，点击底部按钮即可生成 WAV 音频。
              </div>
            ) : (
              <div className="space-y-3">
                <div className="rounded-xl border border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-950/40 p-3">
                  <div className="flex items-center justify-between text-xs text-studio-muted mb-1">
                    <span className="font-semibold text-studio-ink">
                      {latestTask.voice_name || "临时音色"}
                      {latestTask.project_name ? ` · ${latestTask.project_name}` : ""}
                    </span>
                    <span className="font-mono text-[11px]">{latestTask.id}</span>
                  </div>
                  <p className="text-sm leading-relaxed line-clamp-3">{latestTask.text}</p>
                </div>

                {latestTask.status === "succeeded" && (
                  <div className="space-y-3 rounded-xl border border-emerald-200/70 dark:border-emerald-900 bg-emerald-50/40 dark:bg-emerald-950/20 p-3.5">
                    <audio
                      key={`${latestTask.id}-${latestTask.updated_at}`}
                      controls
                      src={`/api/tasks/${latestTask.id}/audio`}
                      className="w-full"
                    />
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-studio-muted">
                      <span className="font-mono tabular-nums">
                        {latestTask.output_duration?.toFixed(2) || "-"}s ·{" "}
                        {formatBytes(latestTask.output_size)}
                        {latestTask.gpu_name ? ` · ${latestTask.gpu_name}` : ""}
                      </span>
                      <a
                        href={`/api/tasks/${latestTask.id}/audio?download=true`}
                        download={`${latestTask.id}.wav`}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-neutral-900 dark:bg-neutral-100 px-3 py-1.5 text-xs font-semibold text-white dark:text-neutral-950"
                      >
                        <Download className="h-3.5 w-3.5" />
                        <span>下载 WAV</span>
                      </a>
                    </div>
                  </div>
                )}

                {["queued", "starting_gpu", "running"].includes(latestTask.status) && (
                  <div className="rounded-xl border border-amber-200/80 dark:border-amber-900 bg-amber-50/50 dark:bg-amber-950/20 p-3.5 text-xs text-amber-900 dark:text-amber-200">
                    {latestTask.status === "starting_gpu"
                      ? "正在按需唤醒 GPU，就绪后自动开始语音推理..."
                      : latestTask.status === "running"
                      ? `正在 ${latestTask.gpu_name || "GPU"} 上执行 FP16 推理合成...`
                      : "任务已入队，等待可用 GPU 领取（如未开机请点底部左下角申请开机）"}
                  </div>
                )}

                {latestTask.status === "failed" && (
                  <div className="rounded-xl border border-red-200 dark:border-red-900 bg-red-50 dark:bg-red-950/30 p-3.5 space-y-2">
                    <p className="text-xs text-red-700 dark:text-red-300 break-all">
                      {latestTask.error_message || "任务失败"}
                    </p>
                    <button
                      type="button"
                      onClick={async () => {
                        await api.retryTask(latestTask.id);
                        notify("已重新提交至队列");
                      }}
                      className="inline-flex items-center gap-1 rounded-lg border border-red-300 bg-white px-3 py-1 text-xs font-medium text-red-700"
                    >
                      <RefreshCw className="h-3.5 w-3.5" /> 一键重试
                    </button>
                  </div>
                )}
              </div>
            )}
          </section>

          {/* 最近任务 · 最多 3 条（可折叠抽屉） */}
          <section className="rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-4">
            <button
              type="button"
              onClick={() => setShowRecentDrawer((v) => !v)}
              className="w-full flex items-center justify-between text-xs font-semibold text-studio-muted"
            >
              <span>最近任务 · 最多 3 条</span>
              {showRecentDrawer ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
            </button>
            {showRecentDrawer && (
              <div className="mt-3 space-y-2">
                {tasks.length === 0 ? (
                  <p className="text-xs text-studio-muted">暂无历史记录</p>
                ) : (
                  <>
                    {tasks.slice(0, 3).map((t) => (
                      <button
                        key={t.id}
                        type="button"
                        onClick={() => setLatestTaskId(t.id)}
                        className={`w-full text-left rounded-xl border p-2.5 transition ${
                          latestTask?.id === t.id
                            ? "border-neutral-900 dark:border-neutral-100 bg-neutral-50 dark:bg-neutral-800"
                            : "border-studio-border dark:border-neutral-800 hover:bg-neutral-50 dark:hover:bg-neutral-800/50"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-medium truncate">
                            {t.voice_name || "临时音色"}
                          </span>
                          <TaskStatusBadge status={t.status} />
                        </div>
                        <p className="mt-1 text-xs text-studio-muted line-clamp-1">{t.text}</p>
                      </button>
                    ))}
                    <button
                      type="button"
                      onClick={onOpenLibrary}
                      className="w-full rounded-xl border border-studio-border dark:border-neutral-800 py-2 text-xs font-medium text-studio-muted hover:text-studio-ink hover:bg-neutral-50 dark:hover:bg-neutral-800"
                    >
                      查看全部音频与任务
                    </button>
                  </>
                )}
              </div>
            )}
          </section>
        </div>
      </div>

      {/* 底部常驻悬浮操作栏（借鉴 Drawing Studio：左点开机、右点一键生成） */}
      <div className="fixed bottom-16 md:bottom-4 inset-x-0 z-20 px-4 pointer-events-none">
        <div className="mx-auto max-w-6xl pointer-events-auto flex items-center justify-between gap-3 rounded-2xl border border-studio-border dark:border-neutral-700 bg-studio-card/95 backdrop-blur px-4 py-2.5 shadow-lg">
          <button
            type="button"
            onClick={onOpenCompute}
            className="inline-flex items-center gap-2 rounded-xl border border-studio-border dark:border-neutral-700 px-3 py-2 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800 transition"
          >
            <Power className={`h-3.5 w-3.5 ${gpuReady ? "text-emerald-600" : "text-studio-muted"}`} />
            <span>
              {gpuReady
                ? `GPU 已就绪 (${colabReady ? colab?.actual_gpu || colab?.gpu : "在线节点"})`
                : "GPU 未启动 · 点此开机"}
            </span>
          </button>

          <button
            type="button"
            disabled={submitting}
            onClick={handleSubmit}
            className="inline-flex min-h-[40px] items-center justify-center gap-2 rounded-xl bg-neutral-900 dark:bg-neutral-100 px-6 py-2 text-sm font-semibold text-white dark:text-neutral-950 shadow-sm hover:opacity-90 disabled:opacity-50"
          >
            <Play className="h-4 w-4 fill-current" />
            <span>
              {submitting
                ? "提交中..."
                : batchMode
                ? `批量生成（${parsedBatchLines.length} 条）`
                : "一键生成语音"}
            </span>
          </button>
        </div>
      </div>

      {/* 弹窗：历史文案回填 */}
      {showTextHistory && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4"
          onClick={(e) => {
            if (e.target === e.currentTarget) setShowTextHistory(false);
          }}
        >
          <div className="w-full max-w-lg rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-5 shadow-xl space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold">历史合成文案（点击即可回填）</h3>
              <button type="button" onClick={() => setShowTextHistory(false)} className="rounded-lg p-1 text-studio-muted">
                <X className="h-4 w-4" />
              </button>
            </div>
            {textHistory.length === 0 ? (
              <p className="py-6 text-center text-xs text-studio-muted">暂无历史合成文本</p>
            ) : (
              <div className="max-h-80 overflow-y-auto space-y-2">
                {textHistory.map((item, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      setText(item.text);
                      if (item.text_lang) setTextLang(item.text_lang);
                      setShowTextHistory(false);
                      notify("已回填历史文案");
                    }}
                    className="w-full text-left rounded-xl border border-studio-border dark:border-neutral-800 p-3 text-xs hover:bg-neutral-50 dark:hover:bg-neutral-800"
                  >
                    <div className="text-[11px] text-studio-muted mb-1">
                      {item.voice_name || "音色"} · {item.text_lang?.toUpperCase()}
                    </div>
                    <p className="line-clamp-2 text-studio-ink">{item.text}</p>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
