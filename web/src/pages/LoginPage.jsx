import React, { useState } from "react";
import { AudioLines, Lock, ArrowRight } from "lucide-react";
import { api } from "../api";

export function LoginPage({ hasInitialPasswordFile, onLoggedIn }) {
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(e) {
    e.preventDefault();
    if (!password.trim()) return;
    setLoading(true);
    setError("");
    try {
      await api.login(password);
      onLoggedIn();
    } catch (err) {
      setError(err.message || "登录失败");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center px-4 py-10 bg-studio-bg">
      <div className="w-full max-w-sm rounded-2xl border border-studio-border bg-studio-card p-7 shadow-sm">
        <div className="flex items-center gap-3 mb-6">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-studio-accent text-white shadow-sm">
            <AudioLines className="h-6 w-6" />
          </div>
          <div>
            <h1 className="text-lg font-semibold tracking-tight">GPT-SoVITS Studio</h1>
            <p className="text-xs text-studio-muted">个人私有语音克隆与按需算力工作台</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-xs font-medium text-studio-muted mb-1.5">
              管理员密码
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-stone-400" />
              <input
                type="password"
                autoFocus
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="请输入管理员密码"
                className="w-full rounded-xl border border-studio-border bg-stone-50/70 py-2.5 pl-9 pr-3 text-sm outline-none transition focus:border-studio-accent focus:bg-white"
              />
            </div>
          </div>

          {error && (
            <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading || !password.trim()}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-studio-accent py-2.5 text-sm font-medium text-white transition hover:bg-studio-accentHover disabled:opacity-50"
          >
            <span>{loading ? "正在验证..." : "进入工作台"}</span>
            <ArrowRight className="h-4 w-4" />
          </button>
        </form>

        {hasInitialPasswordFile && (
          <div className="mt-5 rounded-xl border border-stone-200 bg-stone-50 p-3 text-xs leading-relaxed text-studio-muted">
            首次启动未设置 <code className="font-mono text-studio-ink">ADMIN_PASSWORD</code> 时，系统已自动生成随机密码并保存在服务器{" "}
            <code className="font-mono text-studio-ink">data/admin-password</code>（权限 0600）。
          </div>
        )}
      </div>
    </div>
  );
}
