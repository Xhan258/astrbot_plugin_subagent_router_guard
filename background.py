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
SHUTDOWN_GRACE = 3.0


@dataclass(frozen=True)
class JobScope:
    umo: str
    sender_id: str
    conversation_id: str | None

    @property
    def owner(self) -> tuple[str, str]:
        return self.umo, self.sender_id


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
    discard: bool = False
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
            result = ""
            try:
                async with asyncio.timeout(timeout) as deadline:
                    result = await work(job)
                state = "timed_out" if deadline.expired() else "completed"
            except TimeoutError:
                state = "timed_out"
            except asyncio.CancelledError:
                state = "cancelled"
            except Exception:
                state = "failed"
            job.state = "cancelled" if job.discard or job.state == "cancelling" else state
            if job.state == "completed":
                job.result = result[:MAX_RESULT_CHARS]
            job.finished_at = time.monotonic()
            if self.closed or job.discard:
                job.notification = "skipped"
                return
            try:
                async with asyncio.timeout(10):
                    await notify(job)
                if job.notification == "pending":
                    job.notification = "sent"
            except asyncio.CancelledError:
                job.notification = "skipped"
                raise
            except Exception:
                job.notification = "skipped" if job.discard else "failed"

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
        job = self._jobs.get(task_id)
        if job is None or job.scope.owner != scope.owner or job.state != "running" or job.task.done():
            return False
        job.state = "cancelling"
        if not job.task.cancelling():
            job.task.cancel()
        return True

    def stop(self, scope: JobScope) -> int:
        return sum(self.cancel(scope, job.id) for job in self._jobs.values())

    @staticmethod
    def abort(job: Job) -> None:
        """Lifecycle stop: discard unfinished work and suppress its notification."""
        if job.task.done() or job.discard:
            return
        job.discard = True
        job.notification = "skipped"
        if job.state == "running":
            job.state = "cancelling"
        if not job.task.cancelling():
            job.task.cancel()

    def abort_session(self, umo: str) -> None:
        for job in self._jobs.values():
            if job.scope.umo == umo:
                self.abort(job)

    async def close(self) -> int:
        self.closed = True
        jobs = [job for job in self._jobs.values() if not job.task.done()]
        for job in jobs:
            self.abort(job)
        # wait_for(gather(...)) still waits for cancellation to finish.
        try:
            if jobs:
                _, pending = await asyncio.wait([job.task for job in jobs], timeout=SHUTDOWN_GRACE)
                return len(pending)
            return 0
        finally:
            self._jobs.clear()
