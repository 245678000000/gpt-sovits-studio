import React, { useMemo, useRef, useState } from "react";
import {
  Plus,
  Search,
  Trash2,
  Wand2,
  X,
  Upload,
  Cpu,
  Edit3,
  Sparkles,
  Flame,
  Loader2,
  CheckCircle2,
  AlertCircle,
  Mic,
} from "lucide-react";
import { api, formatBytes, LANGUAGES } from "../api";
import { AudioRecorderButton } from "../components/AudioRecorderButton";

const TRAIN_VERSIONS = [
  { value: "v2ProPlus", label: "v2ProPlus · 声纹旗舰微调（推荐，还原度最高）" },
  { value: "v2Pro", label: "v2Pro · 轻量声纹微调" },
  { value: "v2", label: "v2 · 经典微调" },
];

export function VoicesPage({
  voices,
  models,
  colab,
  trainingJobs = [],
  onRefresh,
  onRefreshTraining,
  onOpenCompute,
  onUseVoice,
  notify,
}) {
  const [query, setQuery] = useState("");
  const [langFilter, setLangFilter] = useState("");
  const [showModal, setShowModal] = useState(false);
  const [editingVoice, setEditingVoice] = useState(null);

  // 新建/编辑表单状态
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [tags, setTags] = useState("");
  const [promptText, setPromptText] = useState("");
  const [promptLang, setPromptLang] = useState("zh");
  const [defaultTextLang, setDefaultTextLang] = useState("zh");
  const [defaultSpeed, setDefaultSpeed] = useState(1.0);
  const [gptWeightsKey, setGptWeightsKey] = useState("");
  const [sovitsWeightsKey, setSovitsWeightsKey] = useState("");
  const [audioFile, setAudioFile] = useState(null);
  const [denoise, setDenoise] = useState(true);
  const [saving, setSaving] = useState(false);
  const [transcribingId, setTranscribingId] = useState("");
  const fileRef = useRef(null);

  // 一键专属微调训练弹窗状态
  const [trainVoice, setTrainVoice] = useState(null);
  const [trainAudioFile, setTrainAudioFile] = useState(null);
  const [trainVersion, setTrainVersion] = useState("v2ProPlus");
  const [sovitsEpochs, setSovitsEpochs] = useState(8);
  const [gptEpochs, setGptEpochs] = useState(15);
  const [trainDenoise, setTrainDenoise] = useState(true);
  const [startingTrain, setStartingTrain] = useState(false);
  const trainFileRef = useRef(null);

  const gptModels = useMemo(() => models.filter((m) => m.kind === "gpt"), [models]);
  const sovitsModels = useMemo(() => models.filter((m) => m.kind === "sovits"), [models]);
  const colabReady = colab?.state === "ready";

  const activeJobByVoice = useMemo(() => {
    const map = {};
    for (const j of trainingJobs) {
      if (!map[j.voice_id]) map[j.voice_id] = j;
    }
    return map;
  }, [trainingJobs]);

  const activeModalJob = useMemo(() => {
    if (!trainVoice) return null;
    return activeJobByVoice[trainVoice.id] || null;
  }, [trainVoice, activeJobByVoice]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return voices.filter((v) => {
      if (langFilter && v.prompt_lang !== langFilter && v.default_text_lang !== langFilter) {
        return false;
      }
      if (!q) return true;
      return (
        v.name.toLowerCase().includes(q) ||
        (v.description || "").toLowerCase().includes(q) ||
        (v.prompt_text || "").toLowerCase().includes(q) ||
        (v.tags || []).some((t) => t.toLowerCase().includes(q))
      );
    });
  }, [voices, query, langFilter]);

  function openCreate() {
    setEditingVoice(null);
    setName("");
    setDescription("");
    setTags("");
    setPromptText("");
    setPromptLang("zh");
    setDefaultTextLang("zh");
    setDefaultSpeed(1.0);
    setGptWeightsKey("");
    setSovitsWeightsKey("");
    setAudioFile(null);
    setDenoise(true);
    setShowModal(true);
  }

  function openEdit(v) {
    setEditingVoice(v);
    setName(v.name || "");
    setDescription(v.description || "");
    setTags((v.tags || []).join(", "));
    setPromptText(v.prompt_text || "");
    setPromptLang(v.prompt_lang || "zh");
    setDefaultTextLang(v.default_text_lang || "zh");
    setDefaultSpeed(v.default_speed || 1.0);
    setGptWeightsKey(v.gpt_weights_key || "");
    setSovitsWeightsKey(v.sovits_weights_key || "");
    setAudioFile(null);
    setDenoise(Boolean(v.denoise_applied));
    setShowModal(true);
  }

  function openTrainModal(v) {
    setTrainVoice(v);
    setTrainAudioFile(null);
    setTrainVersion("v2ProPlus");
    setSovitsEpochs(8);
    setGptEpochs(15);
    setTrainDenoise(true);
    onRefreshTraining?.();
  }

  async function handleSave(e) {
    e.preventDefault();
    setSaving(true);
    try {
      if (editingVoice) {
        await api.updateVoice(editingVoice.id, {
          name: name.trim(),
          description: description.trim(),
          tags: tags
            .replace(/，/g, ",")
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean),
          prompt_text: promptText.trim(),
          prompt_lang: promptLang,
          default_text_lang: defaultTextLang,
          default_speed: Number(defaultSpeed),
          gpt_weights_key: gptWeightsKey,
          sovits_weights_key: sovitsWeightsKey,
        });
        notify("声音配置已更新");
      } else {
        if (!audioFile) {
          notify("请上传或录制一段人声音频（支持 3 秒 ~ 15 分钟）", "error");
          setSaving(false);
          return;
        }
        const fd = new FormData();
        fd.append("name", name.trim());
        fd.append("description", description.trim());
        fd.append("tags", tags);
        fd.append("prompt_text", promptText.trim());
        fd.append("prompt_lang", promptLang);
        fd.append("default_text_lang", defaultTextLang);
        fd.append("default_speed", String(defaultSpeed));
        fd.append("gpt_weights_key", gptWeightsKey);
        fd.append("sovits_weights_key", sovitsWeightsKey);
        fd.append("denoise", String(denoise));
        fd.append("ref_audio", audioFile);
        const created = await api.createVoice(fd);
        const auxCount = created.aux_ref_audio_keys?.length || 0;
        notify(
          auxCount > 0
            ? `已自动智能切片并提取主参考 + ${auxCount} 段辅助融合音色，完整长音频已保留可用于微调`
            : "声音已保存至个人声音库与云端存储"
        );
      }
      setShowModal(false);
      onRefresh();
    } catch (err) {
      notify(err.message || "保存声音失败", "error");
    } finally {
      setSaving(false);
    }
  }

  async function handleAutoTranscribe(v) {
    if (!colabReady) {
      notify("请先前往「机器额度」启动 Colab GPU 后再使用自动语音识别", "error");
      onOpenCompute?.();
      return;
    }
    setTranscribingId(v.id);
    try {
      await api.transcribeVoice(v.id);
      notify(`已完成「${v.name}」参考音频的精准语音识别并保存`);
      onRefresh();
    } catch (err) {
      notify(err.message || "自动识别失败", "error");
    } finally {
      setTranscribingId("");
    }
  }

  async function handleStartTrain(e) {
    e.preventDefault();
    if (!trainVoice) return;
    if (!colabReady) {
      notify("请先前往「机器额度」启动 Colab GPU 并在就绪后发起微调", "error");
      onOpenCompute?.();
      return;
    }
    setStartingTrain(true);
    try {
      const fd = new FormData();
      fd.append("model_version", trainVersion);
      fd.append("sovits_epochs", String(sovitsEpochs));
      fd.append("gpt_epochs", String(gptEpochs));
      fd.append("denoise", String(trainDenoise));
      if (trainAudioFile) {
        fd.append("train_audio", trainAudioFile);
      }
      await api.trainVoice(trainVoice.id, fd);
      notify(`已启动「${trainVoice.name}」云端 GPU 微调训练，正在实时同步进度...`);
      onRefreshTraining?.();
    } catch (err) {
      notify(err.message || "启动微调失败", "error");
    } finally {
      setStartingTrain(false);
    }
  }

  async function handleDelete(v) {
    if (!window.confirm(`确定删除声音「${v.name}」吗？对应的参考音频与切片也将清理。`)) {
      return;
    }
    try {
      await api.deleteVoice(v.id);
      notify("声音已删除");
      onRefresh();
    } catch (err) {
      notify(err.message, "error");
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-1 flex-wrap items-center gap-2">
          <div className="relative flex-1 min-w-[200px] max-w-sm">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-stone-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索声音名称、标签或参考文本..."
              className="w-full rounded-xl border border-studio-border bg-studio-card py-2 pl-9 pr-3 text-sm outline-none focus:border-studio-accent"
            />
          </div>
          <select
            value={langFilter}
            onChange={(e) => setLangFilter(e.target.value)}
            className="rounded-xl border border-studio-border bg-studio-card px-3 py-2 text-sm outline-none focus:border-studio-accent"
          >
            <option value="">全部语言</option>
            {LANGUAGES.map((l) => (
              <option key={l.value} value={l.value}>
                {l.label}
              </option>
            ))}
          </select>
        </div>

        <button
          type="button"
          onClick={openCreate}
          className="inline-flex min-h-[42px] items-center justify-center gap-1.5 rounded-xl bg-studio-accent px-4 py-2 text-sm font-semibold text-white hover:bg-studio-accentHover transition"
        >
          <Plus className="h-4 w-4" />
          <span>新建声音配置</span>
        </button>
      </div>

      {filtered.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-studio-border bg-studio-card px-6 py-14 text-center">
          <p className="text-sm font-medium text-studio-ink">个人声音库还是空的</p>
          <p className="mt-1 text-xs text-studio-muted">
            支持上传 3 秒 ~ 15 分钟任意人声：短音频直接参考，超 10 秒自动按停顿静音切片做多参考融合，30 秒以上还可一键微调专属模型。
          </p>
          <button
            type="button"
            onClick={openCreate}
            className="mt-4 inline-flex items-center gap-1.5 rounded-xl bg-studio-accent px-4 py-2 text-xs font-semibold text-white hover:bg-studio-accentHover"
          >
            <Plus className="h-4 w-4" />
            <span>立即添加第一个声音</span>
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
          {filtered.map((v) => {
            const job = activeJobByVoice[v.id];
            const isTraining = job && (job.status === "queued" || job.status === "running");
            const auxCount = v.aux_ref_audio_keys?.length || 0;
            const hasTrained = Boolean(v.gpt_weights_key || v.sovits_weights_key);

            return (
              <div
                key={v.id}
                className="flex flex-col justify-between rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-4 space-y-3"
              >
                <div className="space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h3 className="font-semibold text-sm truncate">{v.name}</h3>
                      <p className="text-[11px] font-mono text-studio-muted">
                        ID: {v.id} · {v.prompt_lang.toUpperCase()} · {v.default_speed}x
                      </p>
                    </div>
                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        onClick={() => openEdit(v)}
                        title="编辑声音"
                        className="rounded-lg p-1.5 text-stone-500 hover:bg-stone-100 dark:hover:bg-neutral-800 hover:text-studio-ink"
                      >
                        <Edit3 className="h-4 w-4" />
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDelete(v)}
                        title="删除声音"
                        className="rounded-lg p-1.5 text-stone-500 hover:bg-red-50 hover:text-red-600"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  </div>

                  {/* 能力徽章区 */}
                  <div className="flex flex-wrap gap-1.5">
                    {hasTrained && (
                      <span className="inline-flex items-center gap-1 rounded-md bg-emerald-500/15 px-2 py-0.5 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
                        <Cpu className="h-3 w-3" />
                        <span>专属微调模型{v.trained_model_version ? ` (${v.trained_model_version})` : ""}</span>
                      </span>
                    )}
                    {auxCount > 0 && (
                      <span className="inline-flex items-center gap-1 rounded-md bg-sky-500/15 px-2 py-0.5 text-[11px] font-medium text-sky-700 dark:text-sky-300">
                        <Sparkles className="h-3 w-3" />
                        <span>多参考融合（主 + {auxCount} 辅）</span>
                      </span>
                    )}
                    {v.denoise_applied && (
                      <span className="rounded-md bg-neutral-100 dark:bg-neutral-800 px-2 py-0.5 text-[11px] text-studio-muted">
                        已人声降噪
                      </span>
                    )}
                    {v.source_audio_duration > 10 && (
                      <span className="rounded-md bg-amber-500/15 px-2 py-0.5 text-[11px] text-amber-700 dark:text-amber-300">
                        完整素材 {Math.round(v.source_audio_duration)}s
                      </span>
                    )}
                  </div>

                  {v.description && (
                    <p className="text-xs text-studio-muted">{v.description}</p>
                  )}

                  {v.tags?.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {v.tags.map((tag) => (
                        <span
                          key={tag}
                          className="rounded-md bg-stone-100 dark:bg-neutral-800 px-2 py-0.5 text-[11px] text-stone-700 dark:text-neutral-300"
                        >
                          #{tag}
                        </span>
                      ))}
                    </div>
                  )}

                  <div className="rounded-xl bg-stone-50 dark:bg-neutral-900/70 border border-stone-200/70 dark:border-neutral-800 p-2.5 text-xs text-stone-700 dark:text-neutral-300">
                    <div className="flex items-center justify-between text-[11px] text-studio-muted mb-1">
                      <span>主参考文本：</span>
                      <button
                        type="button"
                        disabled={transcribingId === v.id}
                        onClick={() => handleAutoTranscribe(v)}
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-studio-accent hover:underline disabled:opacity-50"
                      >
                        {transcribingId === v.id ? (
                          <Loader2 className="h-3 w-3 animate-spin" />
                        ) : (
                          <Mic className="h-3 w-3" />
                        )}
                        <span>{transcribingId === v.id ? "识别中..." : "GPU 自动精准识别"}</span>
                      </button>
                    </div>
                    <p className="line-clamp-2">
                      {v.prompt_text || "（暂未填写，点击右上角「GPU 自动精准识别」自动对齐文字）"}
                    </p>
                  </div>

                  {isTraining && (
                    <div className="rounded-xl border border-amber-300/70 dark:border-amber-800 bg-amber-50/70 dark:bg-amber-950/30 p-2.5 space-y-1.5">
                      <div className="flex items-center justify-between text-[11px] font-medium text-amber-800 dark:text-amber-300">
                        <span className="inline-flex items-center gap-1">
                          <Loader2 className="h-3 w-3 animate-spin" />
                          <span>专属微调训练中...</span>
                        </span>
                        <span className="font-mono tabular-nums">{job.progress || 0}%</span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-amber-200/70 dark:bg-amber-900 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-amber-600 transition-all"
                          style={{ width: `${job.progress || 0}%` }}
                        />
                      </div>
                    </div>
                  )}

                  <audio
                    controls
                    preload="metadata"
                    src={`/api/voices/${v.id}/ref-audio`}
                    className="w-full"
                  />
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-stone-100 dark:border-neutral-800">
                  <span className="text-[11px] font-mono text-studio-muted tabular-nums">
                    主参考 {v.ref_audio_duration ? `${v.ref_audio_duration}s` : ""} · {formatBytes(v.ref_audio_size)}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => openTrainModal(v)}
                      className="inline-flex items-center gap-1 rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-1.5 text-xs font-medium hover:bg-neutral-50 dark:hover:bg-neutral-800 transition"
                    >
                      <Flame className="h-3.5 w-3.5 text-amber-500" />
                      <span>{isTraining ? "查看进度" : hasTrained ? "重新微调" : "微调模型"}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => onUseVoice(v)}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-studio-ink dark:bg-neutral-100 px-3 py-1.5 text-xs font-medium text-white dark:text-neutral-950 hover:opacity-90 transition"
                    >
                      <Wand2 className="h-3.5 w-3.5" />
                      <span>合成</span>
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* 新建 / 编辑弹窗 */}
      {showModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4 overflow-y-auto">
          <div className="w-full max-w-lg rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-5 shadow-xl my-auto">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-base font-semibold">
                {editingVoice ? `编辑声音 · ${editingVoice.name}` : "新建个人声音配置"}
              </h3>
              <button
                type="button"
                onClick={() => setShowModal(false)}
                className="rounded-lg p-1 text-stone-400 hover:bg-stone-100 dark:hover:bg-neutral-800 hover:text-studio-ink"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            <form onSubmit={handleSave} className="space-y-3.5">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="block text-xs font-medium text-studio-muted mb-1">
                    声音名称 *
                  </label>
                  <input
                    required
                    type="text"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="如：我的专属声音 / 角色A"
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-sm outline-none focus:border-studio-accent"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-studio-muted mb-1">
                    标签（逗号分隔）
                  </label>
                  <input
                    type="text"
                    value={tags}
                    onChange={(e) => setTags(e.target.value)}
                    placeholder="旁白, 自然, 中文"
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-sm outline-none focus:border-studio-accent"
                  />
                </div>
              </div>

              {!editingVoice && (
                <div className="rounded-xl border border-studio-border dark:border-neutral-800 bg-stone-50 dark:bg-neutral-900/60 p-3 space-y-2.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <input
                      ref={fileRef}
                      type="file"
                      accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.webm"
                      className="hidden"
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) setAudioFile(f);
                      }}
                    />
                    <button
                      type="button"
                      onClick={() => fileRef.current?.click()}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs font-medium hover:border-studio-accent"
                    >
                      <Upload className="h-3.5 w-3.5 text-studio-accent" />
                      <span>{audioFile ? "重新选择音频" : "上传人声音频（3 秒 ~ 15 分钟）*"}</span>
                    </button>
                    <AudioRecorderButton
                      onRecorded={(f) => setAudioFile(f)}
                      onError={(msg) => notify(msg, "error")}
                    />
                    {audioFile && (
                      <span className="text-xs text-studio-muted truncate max-w-[220px]">
                        {audioFile.name} ({formatBytes(audioFile.size)})
                      </span>
                    )}
                  </div>
                  <p className="text-[11px] text-studio-muted leading-relaxed">
                    已解除 10 秒限制：超过 10 秒的长音频将自动按静音停顿智能切片，挑出最优 5–8 秒主参考 + 最多 4 段辅助参考做声纹融合，并保留完整原始音频供后续一键微调！
                  </p>
                  <label className="flex items-center gap-2 text-xs font-medium cursor-pointer">
                    <input
                      type="checkbox"
                      checked={denoise}
                      onChange={(e) => setDenoise(e.target.checked)}
                      className="rounded accent-neutral-900"
                    />
                    <span>开启人声降噪与响度均衡（推荐：祛除环境底噪、防电音）</span>
                  </label>
                </div>
              )}

              <div>
                <label className="block text-xs font-medium text-studio-muted mb-1">
                  参考音频对应的文字（可选：上传超过 10 秒长音频建议留空，保存后点「GPU 自动精准识别」）
                </label>
                <textarea
                  rows={2}
                  value={promptText}
                  onChange={(e) => setPromptText(e.target.value)}
                  placeholder="≤10 秒短音频可准确填写对应原话；超 10 秒音频可留空后自动识别..."
                  className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-sm outline-none focus:border-studio-accent"
                />
              </div>

              <div className="grid grid-cols-3 gap-2.5">
                <div>
                  <label className="block text-xs text-studio-muted mb-1">参考语言</label>
                  <select
                    value={promptLang}
                    onChange={(e) => setPromptLang(e.target.value)}
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-2 text-xs"
                  >
                    {LANGUAGES.map((l) => (
                      <option key={l.value} value={l.value}>
                        {l.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-xs text-studio-muted mb-1">默认合成语言</label>
                  <select
                    value={defaultTextLang}
                    onChange={(e) => setDefaultTextLang(e.target.value)}
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-2 text-xs"
                  >
                    {LANGUAGES.map((l) => (
                      <option key={l.value} value={l.value}>
                        {l.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-xs text-studio-muted mb-1">默认语速</label>
                  <input
                    type="number"
                    min="0.5"
                    max="2.0"
                    step="0.05"
                    value={defaultSpeed}
                    onChange={(e) => setDefaultSpeed(e.target.value)}
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-2 text-xs font-mono"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                <div>
                  <label className="block text-xs text-studio-muted mb-1">
                    绑定云端 GPT 模型（可选）
                  </label>
                  <select
                    value={gptWeightsKey}
                    onChange={(e) => setGptWeightsKey(e.target.value)}
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-2 text-xs"
                  >
                    <option value="">使用官方默认零样本权重</option>
                    {gptModels.map((m) => (
                      <option key={m.key} value={m.key}>
                        {m.key}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-xs text-studio-muted mb-1">
                    绑定云端 SoVITS 模型（可选）
                  </label>
                  <select
                    value={sovitsWeightsKey}
                    onChange={(e) => setSovitsWeightsKey(e.target.value)}
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-2.5 py-2 text-xs"
                  >
                    <option value="">使用官方默认零样本权重</option>
                    {sovitsModels.map((m) => (
                      <option key={m.key} value={m.key}>
                        {m.key}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div>
                <label className="block text-xs text-studio-muted mb-1">备注说明（可选）</label>
                <input
                  type="text"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="用途说明、推荐情感或录制环境..."
                  className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-sm outline-none focus:border-studio-accent"
                />
              </div>

              <div className="flex justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setShowModal(false)}
                  className="rounded-xl border border-studio-border px-4 py-2 text-xs font-medium text-studio-muted hover:bg-stone-50 dark:hover:bg-neutral-800"
                >
                  取消
                </button>
                <button
                  type="submit"
                  disabled={saving}
                  className="rounded-xl bg-studio-accent px-5 py-2 text-xs font-semibold text-white hover:bg-studio-accentHover disabled:opacity-50"
                >
                  {saving ? "智能处理并保存中..." : "保存配置"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* 一键微调专属声音模型弹窗 */}
      {trainVoice && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4 overflow-y-auto">
          <div className="w-full max-w-xl rounded-2xl border border-studio-border dark:border-neutral-800 bg-studio-card p-5 shadow-2xl my-auto space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Flame className="h-5 w-5 text-amber-500" />
                <div>
                  <h3 className="text-base font-bold">一键微调专属模型 · {trainVoice.name}</h3>
                  <p className="text-[11px] text-studio-muted">
                    在你的在线 Colab GPU 上全自动完成：降噪切片 → Whisper 打标 → 特征提取 → 双阶段微调 → 自动绑定并存入云盘
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setTrainVoice(null)}
                className="rounded-lg p-1 text-stone-400 hover:bg-stone-100 dark:hover:bg-neutral-800"
              >
                <X className="h-5 w-5" />
              </button>
            </div>

            {!colabReady && (
              <div className="flex items-center justify-between gap-2 rounded-xl border border-amber-300 bg-amber-50 dark:bg-amber-950/30 dark:border-amber-800 px-3.5 py-2.5 text-xs text-amber-900 dark:text-amber-200">
                <span>需要先启动 Colab GPU 并等待就绪才能运行微调训练。</span>
                <button
                  type="button"
                  onClick={() => {
                    setTrainVoice(null);
                    onOpenCompute?.();
                  }}
                  className="rounded-lg bg-amber-600 px-2.5 py-1 font-semibold text-white shrink-0"
                >
                  去开机
                </button>
              </div>
            )}

            <form onSubmit={handleStartTrain} className="space-y-3.5">
              <div className="rounded-xl border border-studio-border dark:border-neutral-800 bg-neutral-50/70 dark:bg-neutral-900/60 p-3 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-medium">
                    训练人声素材（推荐 30 秒 ~ 5 分钟清晰干声，越干净越像真人）
                  </span>
                  <span className="text-[11px] font-mono text-studio-muted">
                    当前已存：{Math.round(trainVoice.source_audio_duration || trainVoice.ref_audio_duration || 0)}s
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <input
                    ref={trainFileRef}
                    type="file"
                    accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.webm"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) setTrainAudioFile(f);
                    }}
                  />
                  <button
                    type="button"
                    onClick={() => trainFileRef.current?.click()}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 text-xs font-medium hover:border-studio-accent"
                  >
                    <Upload className="h-3.5 w-3.5 text-studio-accent" />
                    <span>
                      {trainAudioFile
                        ? `已选新素材：${trainAudioFile.name}`
                        : "上传更长干声素材（可选，不传则直接使用当前已存音频）"}
                    </span>
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
                <div className="sm:col-span-3">
                  <label className="block text-studio-muted mb-1">微调底模版本</label>
                  <select
                    value={trainVersion}
                    onChange={(e) => setTrainVersion(e.target.value)}
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-2 text-xs"
                  >
                    {TRAIN_VERSIONS.map((tv) => (
                      <option key={tv.value} value={tv.value}>
                        {tv.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-studio-muted mb-1">SoVITS 轮数（推荐 8）</label>
                  <input
                    type="number"
                    min="2"
                    max="25"
                    value={sovitsEpochs}
                    onChange={(e) => setSovitsEpochs(Number(e.target.value))}
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 font-mono"
                  />
                </div>
                <div>
                  <label className="block text-studio-muted mb-1">GPT 轮数（推荐 15）</label>
                  <input
                    type="number"
                    min="3"
                    max="30"
                    value={gptEpochs}
                    onChange={(e) => setGptEpochs(Number(e.target.value))}
                    className="w-full rounded-xl border border-studio-border dark:border-neutral-700 bg-studio-card px-3 py-1.5 font-mono"
                  />
                </div>
                <div className="flex items-end pb-1.5">
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={trainDenoise}
                      onChange={(e) => setTrainDenoise(e.target.checked)}
                      className="rounded accent-neutral-900"
                    />
                    <span>自动人声降噪</span>
                  </label>
                </div>
              </div>

              {activeModalJob && (
                <div className="rounded-xl border border-studio-border dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-950/60 p-3 space-y-2">
                  <div className="flex items-center justify-between text-xs font-medium">
                    <span className="inline-flex items-center gap-1.5">
                      {activeModalJob.status === "succeeded" ? (
                        <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                      ) : activeModalJob.status === "failed" ? (
                        <AlertCircle className="h-4 w-4 text-red-500" />
                      ) : (
                        <Loader2 className="h-4 w-4 animate-spin text-amber-500" />
                      )}
                      <span>
                        最近训练：{activeModalJob.status === "succeeded" ? "已完成并自动绑定" : activeModalJob.status === "failed" ? "失败" : "进行中"}（{activeModalJob.stage}）
                      </span>
                    </span>
                    <span className="font-mono tabular-nums">{activeModalJob.progress || 0}%</span>
                  </div>
                  <div className="h-2 w-full rounded-full bg-neutral-200 dark:bg-neutral-800 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all ${
                        activeModalJob.status === "failed"
                          ? "bg-red-500"
                          : activeModalJob.status === "succeeded"
                          ? "bg-emerald-500"
                          : "bg-neutral-900 dark:bg-white"
                      }`}
                      style={{ width: `${activeModalJob.progress || 0}%` }}
                    />
                  </div>
                  {activeModalJob.logs?.length > 0 && (
                    <div className="max-h-40 overflow-y-auto rounded-lg bg-neutral-900 text-neutral-100 p-2.5 font-mono text-[11px] space-y-1">
                      {activeModalJob.logs.slice(-25).map((item, idx) => (
                        <div key={idx} className="break-all">
                          {item.message}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div className="flex items-center justify-between pt-1">
                <span className="text-[11px] text-studio-muted">
                  预计耗时 2–5 分钟，训练期间将自动暂停推理释放显存，结束后自动恢复。
                </span>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => setTrainVoice(null)}
                    className="rounded-xl border border-studio-border px-3.5 py-2 text-xs font-medium text-studio-muted"
                  >
                    关闭
                  </button>
                  <button
                    type="submit"
                    disabled={
                      startingTrain ||
                      !colabReady ||
                      activeModalJob?.status === "running" ||
                      activeModalJob?.status === "queued"
                    }
                    className="inline-flex items-center gap-1.5 rounded-xl bg-neutral-900 dark:bg-white px-4 py-2 text-xs font-semibold text-white dark:text-neutral-950 hover:opacity-90 disabled:opacity-50"
                  >
                    <Flame className="h-3.5 w-3.5" />
                    <span>{startingTrain ? "提交中..." : "开始云端 GPU 微调"}</span>
                  </button>
                </div>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
