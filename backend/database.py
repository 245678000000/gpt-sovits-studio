"""SQLite WAL 持久化层：表初始化、配置存取、原子任务领取与租约回收。"""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from backend.config import DEFAULT_SETTINGS


def utc_now() -> datetime:
    """返回当前 UTC 时间。"""
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    """返回 ISO8601 UTC 字符串。"""
    return utc_now().isoformat()


def deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """递归合并配置字典，不修改原始对象。"""
    merged = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS admin_sessions (
    token_hash TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    user_agent TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT UNIQUE NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0,
    call_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS voices (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    ref_audio_key TEXT NOT NULL,
    ref_audio_filename TEXT NOT NULL DEFAULT '',
    ref_audio_duration REAL NOT NULL DEFAULT 0.0,
    ref_audio_size INTEGER NOT NULL DEFAULT 0,
    prompt_text TEXT NOT NULL,
    prompt_lang TEXT NOT NULL DEFAULT 'zh',
    default_text_lang TEXT NOT NULL DEFAULT 'zh',
    default_speed REAL NOT NULL DEFAULT 1.0,
    default_params_json TEXT NOT NULL DEFAULT '{}',
    gpt_weights_key TEXT NOT NULL DEFAULT '',
    sovits_weights_key TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL DEFAULT 'tts',
    status TEXT NOT NULL,
    voice_id TEXT DEFAULT '',
    voice_name TEXT DEFAULT '',
    text TEXT NOT NULL,
    text_lang TEXT NOT NULL DEFAULT 'zh',
    snapshot_json TEXT NOT NULL,
    worker_id TEXT DEFAULT '',
    gpu_name TEXT DEFAULT '',
    lease_expires_at TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 2,
    output_audio_key TEXT DEFAULT '',
    output_duration REAL NOT NULL DEFAULT 0.0,
    output_size INTEGER NOT NULL DEFAULT 0,
    error_message TEXT DEFAULT '',
    source TEXT NOT NULL DEFAULT 'web',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tasks_status_created ON tasks(status, created_at);
CREATE INDEX IF NOT EXISTS idx_tasks_created ON tasks(created_at DESC);

CREATE TABLE IF NOT EXISTS workers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    provider TEXT NOT NULL DEFAULT 'manual',
    instance_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'online',
    gpu_name TEXT NOT NULL DEFAULT 'Unknown GPU',
    vram_total_mb INTEGER NOT NULL DEFAULT 0,
    vram_free_mb INTEGER NOT NULL DEFAULT 0,
    fp16_enabled INTEGER NOT NULL DEFAULT 1,
    max_concurrency INTEGER NOT NULL DEFAULT 1,
    active_tasks INTEGER NOT NULL DEFAULT 0,
    loaded_gpt TEXT NOT NULL DEFAULT '',
    loaded_sovits TEXT NOT NULL DEFAULT '',
    tier TEXT NOT NULL DEFAULT 'low_vram_8gb',
    ready_at TEXT NOT NULL,
    last_heartbeat_at TEXT NOT NULL,
    last_activity_at TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS request_logs (
    id TEXT PRIMARY KEY,
    api_key_id TEXT DEFAULT '',
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_request_logs_created ON request_logs(created_at DESC);

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS presets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    params_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_jobs (
    id TEXT PRIMARY KEY,
    voice_id TEXT NOT NULL,
    voice_name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',
    stage TEXT NOT NULL DEFAULT 'prepare',
    progress INTEGER NOT NULL DEFAULT 0,
    model_version TEXT NOT NULL DEFAULT 'v2ProPlus',
    config_json TEXT NOT NULL DEFAULT '{}',
    dataset_audio_key TEXT NOT NULL DEFAULT '',
    dataset_duration REAL NOT NULL DEFAULT 0.0,
    output_gpt_key TEXT NOT NULL DEFAULT '',
    output_sovits_key TEXT NOT NULL DEFAULT '',
    logs_json TEXT NOT NULL DEFAULT '[]',
    error_message TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_training_jobs_created ON training_jobs(created_at DESC);
"""


class Database:
    """线程安全的 SQLite WAL 数据库封装。"""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    @contextmanager
    def transaction(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        """提供带锁的事务上下文，immediate=True 时启用写锁避免并发抢占竞态。"""
        with self._lock:
            conn = self._connect()
            try:
                if immediate:
                    conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.transaction(immediate=True) as conn:
            conn.executescript(SCHEMA_SQL)
            # 无损增量迁移 tasks 新字段（兼容既有数据库）
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(tasks)").fetchall()}
            if "project_name" not in cols:
                conn.execute("ALTER TABLE tasks ADD COLUMN project_name TEXT NOT NULL DEFAULT ''")
            if "is_favorite" not in cols:
                conn.execute("ALTER TABLE tasks ADD COLUMN is_favorite INTEGER NOT NULL DEFAULT 0")
            # 无损增量迁移 voices 多参考与训练素材字段
            vcols = {r["name"] for r in conn.execute("PRAGMA table_info(voices)").fetchall()}
            if "aux_ref_audio_keys_json" not in vcols:
                conn.execute("ALTER TABLE voices ADD COLUMN aux_ref_audio_keys_json TEXT NOT NULL DEFAULT '[]'")
            if "source_audio_key" not in vcols:
                conn.execute("ALTER TABLE voices ADD COLUMN source_audio_key TEXT NOT NULL DEFAULT ''")
            if "source_audio_duration" not in vcols:
                conn.execute("ALTER TABLE voices ADD COLUMN source_audio_duration REAL NOT NULL DEFAULT 0.0")
            if "denoise_applied" not in vcols:
                conn.execute("ALTER TABLE voices ADD COLUMN denoise_applied INTEGER NOT NULL DEFAULT 0")
            if "trained_model_version" not in vcols:
                conn.execute("ALTER TABLE voices ADD COLUMN trained_model_version TEXT NOT NULL DEFAULT ''")

    # ---------------- 系统配置 ----------------

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self.transaction() as conn:
            row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (key,)).fetchone()
            if not row:
                return default
            return json.loads(row["value_json"])

    def set_setting(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        serialized = json.dumps(value, ensure_ascii=False)
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO settings(key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (key, serialized, now),
            )

    def get_app_settings(self) -> dict[str, Any]:
        """获取完整的非敏感应用配置（自动与默认结构深度合并）。"""
        saved = self.get_setting("app_settings", {})
        if not isinstance(saved, dict):
            saved = {}
        return deep_merge(DEFAULT_SETTINGS, saved)

    def update_app_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        """增量更新非敏感应用配置并返回合并结果。"""
        current = self.get_app_settings()
        updated = deep_merge(current, patch)
        self.set_setting("app_settings", updated)
        return updated

    # ---------------- 声音库 CRUD ----------------

    @staticmethod
    def _row_to_voice(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
        d["default_params"] = json.loads(d.pop("default_params_json", "{}") or "{}")
        d["aux_ref_audio_keys"] = json.loads(d.pop("aux_ref_audio_keys_json", "[]") or "[]")
        d["source_audio_key"] = d.get("source_audio_key") or ""
        d["source_audio_duration"] = float(d.get("source_audio_duration") or 0.0)
        d["denoise_applied"] = bool(d.get("denoise_applied", 0))
        d["trained_model_version"] = d.get("trained_model_version") or ""
        return d

    def create_voice(self, data: dict[str, Any]) -> dict[str, Any]:
        voice_id = data.get("id") or f"v_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO voices (
                    id, name, description, tags_json, ref_audio_key, ref_audio_filename,
                    ref_audio_duration, ref_audio_size, aux_ref_audio_keys_json,
                    source_audio_key, source_audio_duration, denoise_applied,
                    prompt_text, prompt_lang, default_text_lang, default_speed,
                    default_params_json, gpt_weights_key, sovits_weights_key,
                    trained_model_version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    voice_id,
                    data["name"],
                    data.get("description", ""),
                    json.dumps(data.get("tags", []), ensure_ascii=False),
                    data["ref_audio_key"],
                    data.get("ref_audio_filename", ""),
                    float(data.get("ref_audio_duration", 0.0)),
                    int(data.get("ref_audio_size", 0)),
                    json.dumps(data.get("aux_ref_audio_keys", []), ensure_ascii=False),
                    data.get("source_audio_key", ""),
                    float(data.get("source_audio_duration", 0.0)),
                    1 if data.get("denoise_applied") else 0,
                    data["prompt_text"],
                    data.get("prompt_lang", "zh"),
                    data.get("default_text_lang", "zh"),
                    float(data.get("default_speed", 1.0)),
                    json.dumps(data.get("default_params", {}), ensure_ascii=False),
                    data.get("gpt_weights_key", ""),
                    data.get("sovits_weights_key", ""),
                    data.get("trained_model_version", ""),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM voices WHERE id = ?", (voice_id,)).fetchone()
            return self._row_to_voice(row)

    def list_voices(self, query: str = "", lang: str = "") -> list[dict[str, Any]]:
        sql = "SELECT * FROM voices WHERE 1=1"
        params: list[Any] = []
        if query:
            sql += " AND (name LIKE ? OR description LIKE ? OR tags_json LIKE ? OR prompt_text LIKE ?)"
            like = f"%{query}%"
            params.extend([like, like, like, like])
        if lang:
            sql += " AND (prompt_lang = ? OR default_text_lang = ?)"
            params.extend([lang, lang])
        sql += " ORDER BY updated_at DESC"
        with self.transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_voice(r) for r in rows]

    def get_voice(self, voice_id: str) -> dict[str, Any] | None:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM voices WHERE id = ?", (voice_id,)).fetchone()
            return self._row_to_voice(row) if row else None

    def find_voice_by_id_or_name(self, identifier: str) -> dict[str, Any] | None:
        """兼容 OpenAI /v1/audio/speech 通过 voice_id 或名称查找音色。"""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM voices WHERE id = ? OR lower(name) = lower(?) LIMIT 1",
                (identifier, identifier),
            ).fetchone()
            return self._row_to_voice(row) if row else None

    def update_voice(self, voice_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        allowed = {
            "name",
            "description",
            "ref_audio_key",
            "ref_audio_filename",
            "ref_audio_duration",
            "ref_audio_size",
            "prompt_text",
            "prompt_lang",
            "default_text_lang",
            "default_speed",
            "gpt_weights_key",
            "sovits_weights_key",
            "source_audio_key",
            "source_audio_duration",
            "trained_model_version",
        }
        fields: list[str] = []
        params: list[Any] = []
        for k, v in patch.items():
            if k in allowed and v is not None:
                fields.append(f"{k} = ?")
                params.append(v)
            elif k == "denoise_applied" and v is not None:
                fields.append("denoise_applied = ?")
                params.append(1 if v else 0)
            elif k == "aux_ref_audio_keys" and v is not None:
                fields.append("aux_ref_audio_keys_json = ?")
                params.append(json.dumps(v, ensure_ascii=False))
            elif k == "tags" and v is not None:
                fields.append("tags_json = ?")
                params.append(json.dumps(v, ensure_ascii=False))
            elif k == "default_params" and v is not None:
                fields.append("default_params_json = ?")
                params.append(json.dumps(v, ensure_ascii=False))
        if not fields:
            return self.get_voice(voice_id)

        fields.append("updated_at = ?")
        params.append(utc_now_iso())
        params.append(voice_id)
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(f"UPDATE voices SET {', '.join(fields)} WHERE id = ?", params)
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM voices WHERE id = ?", (voice_id,)).fetchone()
            return self._row_to_voice(row) if row else None

    def delete_voice(self, voice_id: str) -> dict[str, Any] | None:
        with self.transaction(immediate=True) as conn:
            row = conn.execute("SELECT * FROM voices WHERE id = ?", (voice_id,)).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM voices WHERE id = ?", (voice_id,))
            return self._row_to_voice(row)

    # ---------------- 任务队列与租约机制 ----------------

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["snapshot"] = json.loads(d.pop("snapshot_json", "{}") or "{}")
        d["is_favorite"] = bool(d.get("is_favorite", 0))
        d["project_name"] = d.get("project_name") or ""
        return d

    def create_task(
        self,
        *,
        text: str,
        text_lang: str,
        snapshot: dict[str, Any],
        voice_id: str = "",
        voice_name: str = "",
        project_name: str = "",
        status: str = "queued",
        max_retries: int = 2,
        source: str = "web",
        task_type: str = "tts",
    ) -> dict[str, Any]:
        task_id = f"t_{uuid.uuid4().hex[:14]}"
        now = utc_now_iso()
        clean_proj = (project_name or "").strip()
        with self.transaction(immediate=True) as conn:
            if clean_proj:
                conn.execute(
                    "INSERT OR IGNORE INTO projects(id, name, created_at) VALUES (?, ?, ?)",
                    (f"prj_{uuid.uuid4().hex[:10]}", clean_proj, now),
                )
            conn.execute(
                """
                INSERT INTO tasks (
                    id, task_type, status, voice_id, voice_name, project_name, is_favorite,
                    text, text_lang, snapshot_json, max_retries, source, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    task_type,
                    status,
                    voice_id,
                    voice_name,
                    clean_proj,
                    text,
                    text_lang,
                    json.dumps(snapshot, ensure_ascii=False),
                    max_retries,
                    source,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row)

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row else None

    def list_tasks(
        self,
        *,
        status: str = "",
        voice_id: str = "",
        project_name: str | None = None,
        favorite_only: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM tasks WHERE 1=1"
        params: list[Any] = []
        if status:
            if status == "active":
                sql += " AND status IN ('queued', 'starting_gpu', 'running')"
            else:
                sql += " AND status = ?"
                params.append(status)
        if voice_id:
            sql += " AND voice_id = ?"
            params.append(voice_id)
        if project_name is not None:
            if project_name == "__unclassified__":
                sql += " AND (project_name IS NULL OR project_name = '')"
            elif project_name != "":
                sql += " AND project_name = ?"
                params.append(project_name)
        if favorite_only:
            sql += " AND is_favorite = 1"
        sql += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([max(1, min(limit, 200)), max(0, offset)])
        with self.transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_task(r) for r in rows]

    def update_task_meta(
        self,
        task_id: str,
        *,
        is_favorite: bool | None = None,
        project_name: str | None = None,
    ) -> dict[str, Any] | None:
        fields: list[str] = []
        params: list[Any] = []
        now = utc_now_iso()
        if is_favorite is not None:
            fields.append("is_favorite = ?")
            params.append(1 if is_favorite else 0)
        if project_name is not None:
            fields.append("project_name = ?")
            params.append(project_name.strip())
        if not fields:
            return self.get_task(task_id)
        fields.append("updated_at = ?")
        params.append(now)
        params.append(task_id)
        with self.transaction(immediate=True) as conn:
            if project_name and project_name.strip():
                conn.execute(
                    "INSERT OR IGNORE INTO projects(id, name, created_at) VALUES (?, ?, ?)",
                    (f"prj_{uuid.uuid4().hex[:10]}", project_name.strip(), now),
                )
            cur = conn.execute(f"UPDATE tasks SET {', '.join(fields)} WHERE id = ?", params)
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row else None

    def list_recent_texts(self, limit: int = 20) -> list[dict[str, Any]]:
        """返回去重后的最近合成文本历史，供合成页一键回填。"""
        with self.transaction() as conn:
            rows = conn.execute(
                """
                SELECT text, text_lang, voice_id, voice_name, MAX(created_at) AS last_used_at
                FROM tasks
                WHERE text IS NOT NULL AND trim(text) != ''
                GROUP BY text
                ORDER BY last_used_at DESC
                LIMIT ?
                """,
                (max(1, min(limit, 50)),),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------------- 项目归档管理 ----------------

    def list_projects(self) -> dict[str, Any]:
        with self.transaction() as conn:
            total = int(conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"])
            unclassified = int(
                conn.execute(
                    "SELECT COUNT(*) AS c FROM tasks WHERE project_name IS NULL OR project_name = ''"
                ).fetchone()["c"]
            )
            favorites = int(
                conn.execute("SELECT COUNT(*) AS c FROM tasks WHERE is_favorite = 1").fetchone()["c"]
            )
            rows = conn.execute(
                """
                SELECT p.id, p.name, p.created_at,
                       (SELECT COUNT(*) FROM tasks t WHERE t.project_name = p.name) AS count
                FROM projects p
                ORDER BY p.created_at DESC
                """
            ).fetchall()
            return {
                "total": total,
                "unclassified": unclassified,
                "favorites": favorites,
                "items": [dict(r) for r in rows],
            }

    def create_project(self, name: str) -> dict[str, Any]:
        clean = (name or "").strip()
        if not clean:
            raise ValueError("项目名称不能为空")
        if len(clean) > 48:
            raise ValueError("项目名称长度不能超过 48 字")
        now = utc_now_iso()
        pid = f"prj_{uuid.uuid4().hex[:10]}"
        with self.transaction(immediate=True) as conn:
            existing = conn.execute("SELECT * FROM projects WHERE name = ?", (clean,)).fetchone()
            if existing:
                return dict(existing)
            conn.execute(
                "INSERT INTO projects(id, name, created_at) VALUES (?, ?, ?)",
                (pid, clean, now),
            )
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
            return dict(row)

    def delete_project(self, project_id: str) -> bool:
        with self.transaction(immediate=True) as conn:
            row = conn.execute("SELECT name FROM projects WHERE id = ?", (project_id,)).fetchone()
            if not row:
                return False
            conn.execute("UPDATE tasks SET project_name = '' WHERE project_name = ?", (row["name"],))
            conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return True

    # ---------------- 参数预设管理 ----------------

    def list_presets(self) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute("SELECT * FROM presets ORDER BY updated_at DESC").fetchall()
            return [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "params": json.loads(r["params_json"] or "{}"),
                    "created_at": r["created_at"],
                    "updated_at": r["updated_at"],
                }
                for r in rows
            ]

    def save_preset(self, name: str, params: dict[str, Any]) -> dict[str, Any]:
        clean = (name or "").strip()
        if not clean:
            raise ValueError("预设名称不能为空")
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            existing = conn.execute("SELECT id FROM presets WHERE name = ?", (clean,)).fetchone()
            if existing:
                pid = existing["id"]
                conn.execute(
                    "UPDATE presets SET params_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(params, ensure_ascii=False), now, pid),
                )
            else:
                pid = f"pre_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    "INSERT INTO presets(id, name, params_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (pid, clean, json.dumps(params, ensure_ascii=False), now, now),
                )
            row = conn.execute("SELECT * FROM presets WHERE id = ?", (pid,)).fetchone()
            return {
                "id": row["id"],
                "name": row["name"],
                "params": json.loads(row["params_json"] or "{}"),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    def delete_preset(self, preset_id: str) -> bool:
        with self.transaction(immediate=True) as conn:
            cur = conn.execute("DELETE FROM presets WHERE id = ?", (preset_id,))
            return cur.rowcount > 0

    def count_active_tasks(self) -> int:
        """统计当前队列中未完结任务数量（用于空闲看门狗复核）。"""
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM tasks WHERE status IN ('queued', 'starting_gpu', 'running')"
            ).fetchone()
            return int(row["cnt"])

    def update_task_status_to_starting(self, task_id: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE tasks SET status = 'starting_gpu', updated_at = ? WHERE id = ? AND status = 'queued'",
                (now, task_id),
            )
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row else None

    def claim_next_task(
        self,
        *,
        worker_id: str,
        gpu_name: str,
        lease_seconds: int = 90,
    ) -> dict[str, Any] | None:
        """原子领取队列中最早的一条待执行任务，并签发租约过期时间。"""
        now = utc_now()
        now_iso = now.isoformat()
        lease_iso = (now + timedelta(seconds=lease_seconds)).isoformat()
        with self.transaction(immediate=True) as conn:
            row = conn.execute(
                """
                SELECT id FROM tasks
                WHERE status IN ('queued', 'starting_gpu')
                ORDER BY created_at ASC
                LIMIT 1
                """
            ).fetchone()
            if not row:
                return None
            task_id = row["id"]
            conn.execute(
                """
                UPDATE tasks
                SET status = 'running',
                    worker_id = ?,
                    gpu_name = ?,
                    lease_expires_at = ?,
                    started_at = COALESCE(started_at, ?),
                    error_message = '',
                    updated_at = ?
                WHERE id = ? AND status IN ('queued', 'starting_gpu')
                """,
                (worker_id, gpu_name, lease_iso, now_iso, now_iso, task_id),
            )
            claimed = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(claimed) if claimed else None

    def renew_task_lease(self, task_id: str, worker_id: str, lease_seconds: int = 90) -> bool:
        """Worker 心跳续租，仅当任务仍由该 Worker 持有且处于 running 时生效。"""
        now = utc_now()
        lease_iso = (now + timedelta(seconds=lease_seconds)).isoformat()
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(
                """
                UPDATE tasks
                SET lease_expires_at = ?, updated_at = ?
                WHERE id = ? AND worker_id = ? AND status = 'running'
                """,
                (lease_iso, now.isoformat(), task_id, worker_id),
            )
            return cur.rowcount > 0

    def complete_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        output_audio_key: str,
        output_duration: float,
        output_size: int,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = 'succeeded',
                    output_audio_key = ?,
                    output_duration = ?,
                    output_size = ?,
                    lease_expires_at = NULL,
                    error_message = '',
                    finished_at = ?,
                    updated_at = ?
                WHERE id = ? AND worker_id = ? AND status = 'running'
                """,
                (output_audio_key, output_duration, output_size, now, now, task_id, worker_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row else None

    def fail_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        error_message: str,
        retryable: bool = False,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ? AND worker_id = ? AND status = 'running'",
                (task_id, worker_id),
            ).fetchone()
            if not row:
                return None
            retry_count = int(row["retry_count"])
            max_retries = int(row["max_retries"])
            if retryable and retry_count < max_retries:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'queued',
                        worker_id = '',
                        lease_expires_at = NULL,
                        retry_count = ?,
                        error_message = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (retry_count + 1, error_message, now, task_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE tasks
                    SET status = 'failed',
                        lease_expires_at = NULL,
                        error_message = ?,
                        finished_at = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (error_message, now, now, task_id),
                )
            updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(updated) if updated else None

    def retry_task(self, task_id: str) -> dict[str, Any] | None:
        """管理员手动恢复/重新提交失败或已取消的任务。"""
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                return None
            if row["status"] not in ("failed", "cancelled", "succeeded"):
                return self._row_to_task(row)
            conn.execute(
                """
                UPDATE tasks
                SET status = 'queued',
                    worker_id = '',
                    lease_expires_at = NULL,
                    retry_count = 0,
                    error_message = '',
                    started_at = NULL,
                    finished_at = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (now, task_id),
            )
            updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(updated) if updated else None

    def cancel_task(self, task_id: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            cur = conn.execute(
                """
                UPDATE tasks
                SET status = 'cancelled',
                    lease_expires_at = NULL,
                    finished_at = ?,
                    updated_at = ?
                WHERE id = ? AND status IN ('queued', 'starting_gpu', 'running')
                """,
                (now, now, task_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return self._row_to_task(row) if row else None

    def delete_task(self, task_id: str) -> dict[str, Any] | None:
        with self.transaction(immediate=True) as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return self._row_to_task(row)

    def reclaim_expired_tasks(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """扫描租约过期的 running 任务，自动退回队列重试或标记中断失败。"""
        current = now or utc_now()
        now_iso = current.isoformat()
        affected: list[dict[str, Any]] = []
        with self.transaction(immediate=True) as conn:
            rows = conn.execute(
                """
                SELECT * FROM tasks
                WHERE status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?
                """,
                (now_iso,),
            ).fetchall()
            for row in rows:
                task_id = row["id"]
                retry_count = int(row["retry_count"])
                max_retries = int(row["max_retries"])
                if retry_count < max_retries:
                    conn.execute(
                        """
                        UPDATE tasks
                        SET status = 'queued',
                            worker_id = '',
                            lease_expires_at = NULL,
                            retry_count = ?,
                            error_message = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            retry_count + 1,
                            f"Worker 心跳超时，已自动回收并重新入队（第 {retry_count + 1} 次重试）",
                            now_iso,
                            task_id,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE tasks
                        SET status = 'failed',
                            lease_expires_at = NULL,
                            error_message = 'GPU Worker 意外断线且超过自动重试上限，请点击重试恢复任务',
                            finished_at = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (now_iso, now_iso, task_id),
                    )
                updated = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
                if updated:
                    affected.append(self._row_to_task(updated))
        return affected

    # ---------------- Worker 注册与心跳 ----------------

    def upsert_worker(self, data: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        worker_id = data["id"]
        with self.transaction(immediate=True) as conn:
            existing = conn.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
            if existing:
                # 若此前离线后重新上线，重置 ready_at 以防止看门狗误用过期时间
                ready_at = now if existing["status"] == "offline" else existing["ready_at"]
                last_activity_at = data.get("last_activity_at") or (
                    now if existing["status"] == "offline" else existing["last_activity_at"]
                )
                conn.execute(
                    """
                    UPDATE workers
                    SET name = ?, provider = ?, instance_id = ?, status = ?,
                        gpu_name = ?, vram_total_mb = ?, vram_free_mb = ?,
                        fp16_enabled = ?, max_concurrency = ?, active_tasks = ?,
                        loaded_gpt = ?, loaded_sovits = ?, tier = ?,
                        ready_at = ?, last_heartbeat_at = ?, last_activity_at = ?
                    WHERE id = ?
                    """,
                    (
                        data.get("name", existing["name"]),
                        data.get("provider", existing["provider"]),
                        data.get("instance_id", existing["instance_id"]),
                        data.get("status", "online"),
                        data.get("gpu_name", existing["gpu_name"]),
                        int(data.get("vram_total_mb", existing["vram_total_mb"])),
                        int(data.get("vram_free_mb", existing["vram_free_mb"])),
                        1 if data.get("fp16_enabled", bool(existing["fp16_enabled"])) else 0,
                        int(data.get("max_concurrency", existing["max_concurrency"])),
                        int(data.get("active_tasks", existing["active_tasks"])),
                        data.get("loaded_gpt", existing["loaded_gpt"]),
                        data.get("loaded_sovits", existing["loaded_sovits"]),
                        data.get("tier", existing["tier"]),
                        ready_at,
                        now,
                        last_activity_at,
                        worker_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO workers (
                        id, name, provider, instance_id, status, gpu_name,
                        vram_total_mb, vram_free_mb, fp16_enabled, max_concurrency,
                        active_tasks, loaded_gpt, loaded_sovits, tier,
                        ready_at, last_heartbeat_at, last_activity_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        worker_id,
                        data.get("name") or worker_id,
                        data.get("provider", "manual"),
                        data.get("instance_id", ""),
                        data.get("status", "online"),
                        data.get("gpu_name", "Unknown GPU"),
                        int(data.get("vram_total_mb", 0)),
                        int(data.get("vram_free_mb", 0)),
                        1 if data.get("fp16_enabled", True) else 0,
                        int(data.get("max_concurrency", 1)),
                        int(data.get("active_tasks", 0)),
                        data.get("loaded_gpt", ""),
                        data.get("loaded_sovits", ""),
                        data.get("tier", "low_vram_8gb"),
                        now,
                        now,
                        now,
                        now,
                    ),
                )
            row = conn.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
            return dict(row)

    def touch_worker_activity(self, worker_id: str, when: datetime | None = None) -> None:
        ts = (when or utc_now()).isoformat()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE workers SET last_activity_at = ?, last_heartbeat_at = ? WHERE id = ?",
                (ts, ts, worker_id),
            )

    def list_workers(self) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute("SELECT * FROM workers ORDER BY last_heartbeat_at DESC").fetchall()
            result = []
            for r in rows:
                d = dict(r)
                d["fp16_enabled"] = bool(d["fp16_enabled"])
                result.append(d)
            return result

    def list_online_workers(self) -> list[dict[str, Any]]:
        return [w for w in self.list_workers() if w["status"] in ("online", "busy")]

    def mark_stale_workers_offline(self, stale_seconds: int = 45, now: datetime | None = None) -> list[str]:
        cutoff = ((now or utc_now()) - timedelta(seconds=stale_seconds)).isoformat()
        with self.transaction(immediate=True) as conn:
            rows = conn.execute(
                """
                SELECT id FROM workers
                WHERE status IN ('online', 'busy') AND last_heartbeat_at < ?
                """,
                (cutoff,),
            ).fetchall()
            ids = [r["id"] for r in rows]
            if ids:
                conn.execute(
                    """
                    UPDATE workers
                    SET status = 'offline', active_tasks = 0, vram_free_mb = 0
                    WHERE status IN ('online', 'busy') AND last_heartbeat_at < ?
                    """,
                    (cutoff,),
                )
            return ids

    def mark_all_workers_offline(self) -> None:
        with self.transaction(immediate=True) as conn:
            conn.execute("UPDATE workers SET status = 'offline', active_tasks = 0, vram_free_mb = 0")

    # ---------------- 请求审计日志 ----------------

    def log_api_request(
        self,
        *,
        api_key_id: str,
        method: str,
        path: str,
        status_code: int,
        duration_ms: int,
    ) -> None:
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO request_logs(id, api_key_id, method, path, status_code, duration_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"req_{uuid.uuid4().hex[:12]}",
                    api_key_id,
                    method,
                    path,
                    int(status_code),
                    int(duration_ms),
                    utc_now_iso(),
                ),
            )
            # 仅保留最近 500 条审计记录，控制单机 SQLite 体积
            conn.execute(
                """
                DELETE FROM request_logs
                WHERE id NOT IN (SELECT id FROM request_logs ORDER BY created_at DESC LIMIT 500)
                """
            )

    def list_request_logs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM request_logs ORDER BY created_at DESC LIMIT ?",
                (max(1, min(limit, 200)),),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------------- 专属声音微调训练任务 ----------------

    @staticmethod
    def _row_to_training_job(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json", "{}") or "{}")
        d["logs"] = json.loads(d.pop("logs_json", "[]") or "[]")
        return d

    def create_training_job(
        self,
        *,
        voice_id: str,
        voice_name: str,
        model_version: str = "v2ProPlus",
        config: dict[str, Any] | None = None,
        dataset_audio_key: str = "",
        dataset_duration: float = 0.0,
    ) -> dict[str, Any]:
        job_id = f"trn_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO training_jobs (
                    id, voice_id, voice_name, status, stage, progress, model_version,
                    config_json, dataset_audio_key, dataset_duration,
                    logs_json, error_message, created_at, updated_at
                ) VALUES (?, ?, ?, 'queued', 'prepare', 0, ?, ?, ?, ?, '[]', '', ?, ?)
                """,
                (
                    job_id,
                    voice_id,
                    voice_name,
                    model_version,
                    json.dumps(config or {}, ensure_ascii=False),
                    dataset_audio_key,
                    float(dataset_duration or 0.0),
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_training_job(row)

    def get_training_job(self, job_id: str) -> dict[str, Any] | None:
        with self.transaction() as conn:
            row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_training_job(row) if row else None

    def list_training_jobs(self, voice_id: str = "", limit: int = 30) -> list[dict[str, Any]]:
        sql = "SELECT * FROM training_jobs WHERE 1=1"
        params: list[Any] = []
        if voice_id:
            sql += " AND voice_id = ?"
            params.append(voice_id)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(limit, 100)))
        with self.transaction() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._row_to_training_job(r) for r in rows]

    def update_training_job(self, job_id: str, **patch: Any) -> dict[str, Any] | None:
        allowed = {
            "status",
            "stage",
            "progress",
            "model_version",
            "dataset_audio_key",
            "dataset_duration",
            "output_gpt_key",
            "output_sovits_key",
            "error_message",
            "started_at",
            "finished_at",
        }
        fields: list[str] = []
        params: list[Any] = []
        for k, v in patch.items():
            if k in allowed and v is not None:
                fields.append(f"{k} = ?")
                params.append(v)
        if not fields:
            return self.get_training_job(job_id)
        fields.append("updated_at = ?")
        params.append(utc_now_iso())
        params.append(job_id)
        with self.transaction(immediate=True) as conn:
            conn.execute(f"UPDATE training_jobs SET {', '.join(fields)} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_training_job(row) if row else None

    def append_training_log(self, job_id: str, message: str, *, stage: str | None = None, progress: int | None = None) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.transaction(immediate=True) as conn:
            row = conn.execute("SELECT logs_json FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            logs = json.loads(row["logs_json"] or "[]")
            logs.append({"time": now, "message": message})
            logs = logs[-200:]
            fields = ["logs_json = ?", "updated_at = ?"]
            params: list[Any] = [json.dumps(logs, ensure_ascii=False), now]
            if stage is not None:
                fields.append("stage = ?")
                params.append(stage)
            if progress is not None:
                fields.append("progress = ?")
                params.append(max(0, min(100, int(progress))))
            params.append(job_id)
            conn.execute(f"UPDATE training_jobs SET {', '.join(fields)} WHERE id = ?", params)
            updated = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._row_to_training_job(updated) if updated else None
