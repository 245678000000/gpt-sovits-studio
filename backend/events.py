"""内存异步 SSE 事件总线，负责向前端工作台与同步 API 调用方实时广播状态变更。"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator


class EventBus:
    """支持多客户端订阅与单任务完成等待的轻量事件分发器。"""

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._task_waiters: dict[str, list[asyncio.Event]] = {}

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        """非阻塞广播事件；队列满时丢弃最旧消息防止慢客户端阻塞主线程。"""
        message = {"event": event_type, "data": data}
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                pass

        if event_type == "task_updated":
            task_id = str(data.get("id") or "")
            status = str(data.get("status") or "")
            if task_id and status in ("succeeded", "failed", "cancelled"):
                for ev in self._task_waiters.get(task_id, []):
                    ev.set()

    def register_task_waiter(self, task_id: str) -> asyncio.Event:
        ev = asyncio.Event()
        self._task_waiters.setdefault(task_id, []).append(ev)
        return ev

    def unregister_task_waiter(self, task_id: str, ev: asyncio.Event) -> None:
        waiters = self._task_waiters.get(task_id)
        if not waiters:
            return
        if ev in waiters:
            waiters.remove(ev)
        if not waiters:
            self._task_waiters.pop(task_id, None)

    async def subscribe_sse(self, heartbeat_seconds: float = 20.0) -> AsyncIterator[str]:
        """生成标准 Server-Sent Events 文本流，定期发送注释保活避免反向代理断开。"""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)
        self._subscribers.add(queue)
        try:
            yield ": connected\n\n"
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                    payload = json.dumps(msg["data"], ensure_ascii=False)
                    yield f"event: {msg['event']}\ndata: {payload}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            self._subscribers.discard(queue)
