import React, { useEffect, useRef, useState } from "react";
import { Mic, Square } from "lucide-react";

/**
 * 浏览器麦克风一键录音组件：
 * 录制 3~10 秒参考音频并输出 File 对象，兼容桌面与手机现代浏览器。
 */
export function AudioRecorderButton({ onRecorded, onError }) {
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const mediaRecorderRef = useRef(null);
  const chunksRef = useRef([]);
  const timerRef = useRef(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
        mediaRecorderRef.current.stop();
      }
    };
  }, []);

  async function toggleRecord() {
    if (recording) {
      mediaRecorderRef.current?.stop();
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      onError?.("当前浏览器不支持在线录音（请使用 HTTPS 访问或直接上传音频文件）");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = MediaRecorder.isTypeSupported("audio/webm")
        ? "audio/webm"
        : MediaRecorder.isTypeSupported("audio/mp4")
        ? "audio/mp4"
        : "";
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      chunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      recorder.onstop = () => {
        if (timerRef.current) clearInterval(timerRef.current);
        stream.getTracks().forEach((t) => t.stop());
        setRecording(false);
        const type = recorder.mimeType || "audio/webm";
        const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
        const blob = new Blob(chunksRef.current, { type });
        const file = new File([blob], `mic-record-${Date.now()}.${ext}`, { type });
        onRecorded?.(file);
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setSeconds(0);
      setRecording(true);
      timerRef.current = setInterval(() => {
        setSeconds((s) => s + 1);
      }, 1000);
    } catch (err) {
      onError?.(`无法启动麦克风：${err.message}`);
    }
  }

  return (
    <button
      type="button"
      onClick={toggleRecord}
      className={`inline-flex items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition ${
        recording
          ? "border-red-300 bg-red-50 text-red-700 hover:bg-red-100"
          : "border-studio-border bg-white text-studio-ink hover:bg-stone-50"
      }`}
    >
      {recording ? (
        <>
          <Square className="h-3.5 w-3.5 fill-current" />
          <span className="tabular-nums">停止录音 ({seconds}s)</span>
        </>
      ) : (
        <>
          <Mic className="h-3.5 w-3.5 text-studio-accent" />
          <span>在线录音</span>
        </>
      )}
    </button>
  );
}
