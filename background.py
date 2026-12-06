"""Bounded, loop-local ownership of detached Handoffs and their results."""

from __future__ import annotations

import asyncio
import contextvars
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from uuid import uuid4

MAX_ACTIVE = 16
MAX_PER_OWNER = 4
MAX_RESULTS = 128
RESULT_TTL = 3600
MAX_RESULT_CHARS = 12000


@dataclass(frozen=True)
class JobScope:
    umo: str
    sender_id: str
    conversation_id: str | None


@dataclass
class Job:
    scope: JobScope
    agent: str
    id: str = field(default_factory=lambda: uuid4().hex)
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    state: str = "running"
    result: str = ""
    notification: str = "pending"
    # Last few tools only, without arguments or result bodies.
    progress: list = field(default_factory=list)
    task: asyncio.Task[None] = field(init=False, repr=False)


class JobBook:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self.closed = False

    def _prune(self) -> None:
        now = time.monotonic()
        finished = [j for j in self._jobs.values() if j.task.done() and j.finished_at is not None]
        finished.sort(key=lambda job: job.finished_at or 0)
        for idx, job in enumerate(finished):
            if idx < len(finished) - MAX_RESULTS or now - (job.finished_at or now) >= RESULT_TTL:
                self._jobs.pop(job.id, None)

    def start(
        self,
        scope: JobScope,
        agent: str,
        work: Callable[[Job], Awaitable[str]],
        notify: Callable[[Job], Awaitable[None]],
        *,
        timeout: float,
    ) -> Job:
        if self.closed:
            raise RuntimeError("任务分流器正在停止。")
        self._prune()
        active = [j for j in self._jobs.values() if not j.task.done()]
        if len(active) >= MAX_ACTIVE or sum(j.scope == scope for j in active) >= MAX_PER_OWNER:
            raise RuntimeError("后台任务已达并发上限，请稍后再试。")
        job = Job(scope, agent)

        async def run() -> None:
            try:
                async with asyncio.timeout(timeout):
                    job.result = (await work(job))[:MAX_RESULT_CHARS]
                job.state = "completed"
            except TimeoutError:
                job.state = "timed_out"
            except asyncio.CancelledError:
                job.state = "cancelled"
            except Exception:
                job.state = "failed"
            finally:
                job.finished_at = time.monotonic()
            if self.closed:
                job.notification = "skipped"
                return
            try:
                async with asyncio.timeout(10):
                    await notify(job)
                job.notification = "sent"
            except asyncio.CancelledError:
                job.notification = "skipped"
                raise
            except Exception:
                job.notification = "failed"

        # Do not inherit the parent event, trace, request-scoped ContextVars or
        # the tool budget/hand-off progress scope from the foreground turn.
        job.task = asyncio.create_task(run(), name=f"sar:{job.id}", context=contextvars.Context())
        self._jobs[job.id] = job

        def finalize(task: asyncio.Task[None]) -> None:
            if task.cancelled() and job.finished_at is None:
                job.state = "cancelled"
                job.notification = "skipped"
                job.finished_at = time.monotonic()
            self._prune()

        job.task.add_done_callback(finalize)
        return job

    def get(self, scope: JobScope, task_id: str) -> Job | None:
        self._prune()
        job = self._jobs.get(task_id)
        return job if job is not None and job.scope == scope else None

    def list(self, scope: JobScope) -> list[Job]:
        self._prune()
        return [j for j in reversed(self._jobs.values()) if j.scope == scope]

    def cancel(self, scope: JobScope, task_id: str) -> bool:
        job = self.get(scope, task_id)
        if job is None or job.state != "running" or job.task.done() or job.task.cancelling():
            return False
        job.state = "cancelling"
        job.task.cancel()
        return True

    def stop(self, scope: JobScope) -> int:
        return sum(self.cancel(scope, job.id) for job in self.list(scope))

    async def close(self) -> None:
        self.closed = True
        tasks = [job.task for job in self._jobs.values() if not job.task.done()]
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._jobs.clear()
