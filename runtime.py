"""AstrBot execution-entry wrapper.

AstrBot's event hooks observe tool calls but do not provide a documented veto.
This wrapper sits at FunctionToolExecutor.execute(), before the executor reaches
the tool handler, MCP call, or Handoff implementation.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import copy
from collections.abc import AsyncGenerator, Callable
from contextlib import AsyncExitStack, aclosing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.core.agent.handoff import HandoffTool
from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner
from astrbot.core.astr_agent_tool_exec import FunctionToolExecutor
from mcp.types import CallToolResult, TextContent

from .background import Job, JobBook, JobScope
from .empty_reply import BG_ACCEPTED_EXTRA, BG_RUN_EXTRA, DETACHED_EVENT_EXTRA
from .guard import BudgetLedger, GuardConfig

PLATFORM_CHECK_INTERVAL = 0.25

_SUBAGENT_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "subagent_router_guard_depth", default=0
)
_HANDOFF_AVAILABLE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "subagent_router_guard_handoff_available", default=False
)
_HANDOFF_PROGRESS: contextvars.ContextVar["HandoffProgress | None"] = (
    contextvars.ContextVar("subagent_router_guard_handoff_progress", default=None)
)
_DETACHED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "subagent_router_guard_detached", default=False
)


@contextmanager
def detached_event_scope(event: Any):
    from astrbot.core.platform.astr_message_event import current_message_event

    # Core event_context registers by UMO alone, so a group-wide reset could
    # otherwise stop unrelated users' detached work. Own this scope locally.
    token = current_message_event.set(event)
    try:
        yield
    finally:
        try:
            event.cleanup_temporary_local_files()
        finally:
            current_message_event.reset(token)


def _handoff_context(context: Any) -> Any:
    """Use a per-job Context of the type required by AstrAgentContext."""
    child_context = copy.copy(context)
    run_child = child_context.tool_loop_agent

    async def checked_tool_loop_agent(**kwargs: Any) -> Any:
        result = await run_child(**kwargs)
        # AstrBot 4.29.4 returns role=err after retries, then native Handoff
        # wraps completion_text in a successful CallToolResult. Do not deliver
        # that text (it can contain raw provider errors) or mark it completed.
        if result.role != "assistant":
            raise RuntimeError("Child agent did not complete successfully")
        return result

    child_context.tool_loop_agent = checked_tool_loop_agent
    return child_context


@dataclass
class ToolProgress:
    """One child-tool invocation, without arguments or tool-result content."""

    name: str
    state: str = "running"


@dataclass
class HandoffProgress:
    """Minimal, privacy-preserving progress that survives a cancelled Handoff."""

    tools: list[ToolProgress] = field(default_factory=list)
    reported: bool = False

    def begin(self, tool_name: str) -> ToolProgress:
        item = ToolProgress(name=tool_name)
        self.tools.append(item)
        if len(self.tools) > 32:
            del self.tools[0]
        return item

    def report_text(self) -> str:
        completed = [item.name for item in self.tools if item.state == "completed"]
        unfinished = [item.name for item in self.tools if item.state != "completed"]
        lines = ["子代理任务已停止。"]
        if completed:
            lines.extend(["", "已完成的工具："])
            lines.extend(f"- {name}" for name in completed)
        if unfinished:
            lines.extend(["", "未完成的工具："])
            lines.extend(f"- {name}（已停止）" for name in unfinished)
        if not self.tools:
            lines.extend(["", "子代理尚未开始调用工具。"])
        return "\n".join(lines)


class GuardRuntime:
    """Owns reversible process-level wrappers for one loaded plugin instance."""

    _active: "GuardRuntime | None" = None
    _original_execute: Any = None
    _original_handle: Any = None

    def __init__(self, config_getter: Callable[[], dict[str, Any]]) -> None:
        self._config_getter = config_getter
        self._ledger = BudgetLedger()
        self.jobs = JobBook()
        self._installed = False

    def install(self) -> None:
        active = type(self)._active
        if active is not None:
            # AstrBot may construct the replacement plugin before terminating the
            # old one. Transfer ownership so the old instance cannot restore the
            # wrappers underneath the replacement during that reload window.
            type(self)._active = self
            self._installed = True
            return

        cls = type(self)
        # Keep the descriptor, rather than the bound method returned by attribute
        # access, so an unload restores the class exactly as AstrBot installed it.
        cls._original_execute = FunctionToolExecutor.__dict__["execute"]
        cls._original_handle = ToolLoopAgentRunner._handle_function_tools
        original_descriptor = cls.__dict__["_original_execute"]
        original_handle = cls._original_handle

        async def guarded_execute(
            executor_cls: type[FunctionToolExecutor],
            tool: Any,
            run_context: Any,
            **tool_args: Any,
        ) -> AsyncGenerator[Any, None]:
            runtime = GuardRuntime._active
            original = original_descriptor.__get__(None, executor_cls)
            if runtime is None:
                async for item in original(tool, run_context, **tool_args):
                    yield item
                return

            config = GuardConfig.from_mapping(runtime._config_getter())
            tool_name = str(getattr(tool, "name", ""))
            if tool_name == "sar_task_result":
                if _DETACHED.get():
                    yield CallToolResult(content=[TextContent(type="text", text="后台子代理不能读取其他任务。")], isError=True)
                    return
                async with aclosing(original(tool, run_context, **tool_args)) as results:
                    async for item in results:
                        yield item
                return
            is_handoff = runtime._is_handoff(tool, config)
            decision = await runtime._ledger.decide(
                run=run_context,
                tool_name=tool_name,
                is_subagent=_SUBAGENT_DEPTH.get() > 0,
                is_handoff=is_handoff,
                handoff_available=_HANDOFF_AVAILABLE.get(),
                config=config,
            )
            runtime._debug(
                run_context,
                "subagent" if _SUBAGENT_DEPTH.get() else "main",
                tool_name,
                decision,
            )
            if decision.action == "delegate":
                yield CallToolResult(
                    content=[TextContent(type="text", text=runtime._delegate_message())]
                )
                return

            if isinstance(tool, HandoffTool):
                if (
                    _SUBAGENT_DEPTH.get() == 0
                    and runtime._config_getter().get("handoff_mode", "async") != "sync"
                ):
                    yield await runtime._submit_background(original, tool, run_context, tool_args)
                    return
                # Explicit synchronous compatibility mode or a nested child handoff.
                handoff_args = dict(tool_args)
                handoff_args["background_task"] = False
                iterator = original(tool, run_context, **handoff_args)
                parent_progress = _HANDOFF_PROGRESS.get()
                progress = parent_progress or HandoffProgress()
                try:
                    while True:
                        # AstrBot may consume each anext(iterator) in a different
                        # asyncio Task. A ContextVar token must be reset in the
                        # exact Context where it was created, so never let it span
                        # this wrapper's yield boundary.
                        depth_token = _SUBAGENT_DEPTH.set(_SUBAGENT_DEPTH.get() + 1)
                        progress_token = _HANDOFF_PROGRESS.set(progress)
                        try:
                            item = await anext(iterator)
                        except StopAsyncIteration:
                            return
                        finally:
                            _HANDOFF_PROGRESS.reset(progress_token)
                            _SUBAGENT_DEPTH.reset(depth_token)
                        yield item
                except asyncio.CancelledError:
                    # Explicitly close the native Handoff generator before
                    # re-raising cancellation. This lets cancellation reach the
                    # nested Agent Run instead of leaving it running in the
                    # background.
                    await runtime._close_iterator(iterator)
                    if parent_progress is None:
                        await runtime._send_stop_report(run_context, progress)
                    raise
                finally:
                    await runtime._close_iterator(iterator)
                return

            activity = None
            progress = _HANDOFF_PROGRESS.get()
            if _SUBAGENT_DEPTH.get() > 0 and progress is not None:
                activity = progress.begin(tool_name)
            if _DETACHED.get() and getattr(tool, "is_background_task", False):
                # Native tool-level background jobs would outlive our deadline,
                # cancellation, and plugin unload. Keep their work in this job.
                tool = copy.copy(tool)
                tool.is_background_task = False
            try:
                async with aclosing(original(tool, run_context, **tool_args)) as results:
                    async for item in results:
                        if activity is not None and isinstance(item, CallToolResult) and item.isError:
                            activity.state = "failed"
                        yield item
            except asyncio.CancelledError:
                if activity is not None:
                    activity.state = "cancelled"
                raise
            except Exception:
                if activity is not None:
                    activity.state = "failed"
                raise
            else:
                if activity is not None and activity.state == "running":
                    activity.state = "completed"

        async def guarded_handle(
            runner: ToolLoopAgentRunner, req: Any, llm_response: Any
        ) -> AsyncGenerator[Any, None]:
            runtime = GuardRuntime._active
            if runtime is None:
                async for item in original_handle(runner, req, llm_response):
                    yield item
                return
            config = GuardConfig.from_mapping(runtime._config_getter())
            toolset = getattr(runner, "_skill_like_raw_tool_set", None) or getattr(
                req, "func_tool", None
            )
            available = bool(
                toolset and any(runtime._is_handoff(t, config) for t in toolset)
            )
            async with aclosing(original_handle(runner, req, llm_response)) as results:
                while True:
                    token = _HANDOFF_AVAILABLE.set(available)
                    try:
                        item = await anext(results)
                    except StopAsyncIteration:
                        return
                    finally:
                        _HANDOFF_AVAILABLE.reset(token)
                    yield item

        FunctionToolExecutor.execute = classmethod(guarded_execute)
        ToolLoopAgentRunner._handle_function_tools = guarded_handle
        cls._active = self
        self._installed = True
        logger.info("[SubAgentRouterGuard] execution wrapper installed")

    def uninstall(self) -> None:
        if not self._installed or type(self)._active is not self:
            return
        original_execute = type(self).__dict__.get("_original_execute")
        original_handle = type(self).__dict__.get("_original_handle")
        if original_execute is not None:
            FunctionToolExecutor.execute = original_execute
        if original_handle is not None:
            ToolLoopAgentRunner._handle_function_tools = original_handle
        type(self)._active = None
        type(self)._original_execute = None
        type(self)._original_handle = None
        self._installed = False
        logger.info("[SubAgentRouterGuard] execution wrapper restored")

    async def close(self) -> None:
        try:
            if pending := await self.jobs.close():
                logger.warning("[SubAgentRouterGuard] %d tasks did not stop within the unload grace period", pending)
        finally:
            self.uninstall()

    @staticmethod
    async def scope(ctx: Any, event: Any, conversation_id: str | None = None) -> JobScope:
        umo = event.unified_msg_origin
        if conversation_id is None:
            conversation_id = await ctx.conversation_manager.get_curr_conversation_id(umo)
        return JobScope(umo, event.get_sender_id(), conversation_id)

    @staticmethod
    def request_conversation_id(event: Any) -> str | None:
        req = event.get_extra("provider_request")
        return getattr(getattr(req, "conversation", None), "cid", None)

    @staticmethod
    def _snapshot_images(source: Any, args: dict) -> list[str]:
        from astrbot.core.message.components import Image
        from astrbot.core.utils.image_ref_utils import resolve_file_url_path

        raw = args.get("image_urls")
        explicit = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []
        refs = [x for x in explicit if isinstance(x, str)]
        refs.extend(part.url or part.file for part in source.get_messages() if isinstance(part, Image))
        # Parent-owned files disappear at PipelineScheduler cleanup. Take a
        # bounded snapshot before returning; don't download remote media here.
        owned = {str(Path(path).resolve()) for path in source._temporary_local_files}
        output = []
        remaining = 8 * 1024 * 1024
        for ref in dict.fromkeys(x for x in refs if x):
            if ref.lower().startswith(("http://", "https://", "base64://", "data:")):
                output.append(ref)
                continue
            path = Path(resolve_file_url_path(ref)).resolve()
            if str(path) not in owned:
                output.append(ref)
                continue
            if not path.is_file():
                raise ValueError("原消息的本地图片已不可用。")
            with path.open("rb") as file:
                data = file.read(remaining + 1)
            if len(data) > remaining:
                raise ValueError("原消息的临时图片超过后台委派 8 MiB 上限。")
            remaining -= len(data)
            output.append("base64://" + base64.b64encode(data).decode("ascii"))
        return output

    async def _submit_background(self, original: Any, tool: HandoffTool, parent: Any, args: dict) -> CallToolResult:
        from astrbot.core.astr_agent_context import AgentContextWrapper, AstrAgentContext
        from astrbot.core.cron.events import CronMessageEvent
        from astrbot.core.message.message_event_result import MessageChain
        from astrbot.core.platform.platform import PlatformStatus
        from astrbot.core.utils.active_event_registry import active_event_registry
        from astrbot.core.utils.media_utils import MediaResolver

        def response(text: str, error: bool = False) -> CallToolResult:
            return CallToolResult(content=[TextContent(type="text", text=text)], isError=error)

        source = parent.context.event
        ctx = parent.context.context
        if source.get_extra("agent_stop_requested") or not source.get_sender_id():
            return response("未提交：本轮已停止或缺少可识别的任务所有者。", True)
        scope = await self.scope(ctx, source, self.request_conversation_id(source))
        if source.get_extra("agent_stop_requested"):
            return response("未提交：本轮已停止。", True)
        cfg = self._config_getter()
        timeout = cfg.get("background_timeout_seconds", 900)
        timeout = max(1, min(timeout, 3600)) if type(timeout) is int else 900
        session = copy.copy(source.session)
        platform = ctx.get_platform_inst(session.platform_id)

        def platform_live() -> bool:
            return (
                platform is not None
                and platform.status != PlatformStatus.STOPPED
                and ctx.get_platform_inst(session.platform_id) is platform
            )

        if not platform_live():
            return response("未提交：来源适配器已停用。", True)
        prompt = args.get("input")
        if not isinstance(prompt, str) or not prompt.strip():
            return response("未提交：请提供非空的委派任务。", True)
        try:
            image_refs = self._snapshot_images(source, args)
        except (OSError, RuntimeError, ValueError):
            return response("未提交：无法保留原消息图片（临时附件总上限 8 MiB）。", True)
        # A fresh event preserves only trusted routing/identity and independent
        # copies of image references. Never carry the parent result, extras,
        # raw adapter event, runner, history, or temporary-file ownership.
        child_context = _handoff_context(ctx)

        async def send_child_message(target, chain):
            # Synthetic event.send goes through here; never route old output
            # through a replacement adapter with the same ID.
            if job.discard or self.jobs.closed or not platform_live():
                return False
            return await ctx.send_message(target, chain)

        child_context.send_message = send_child_message
        event = CronMessageEvent(
            context=child_context, session=session, message="", sender_name=source.get_sender_name(),
            sender_id=source.get_self_id(), message_type=session.message_type,
        )
        event.platform_meta = copy.copy(source.platform_meta)
        event.platform = event.platform_meta
        event.set_extra(DETACHED_EVENT_EXTRA, True)
        event.message_obj.sender.user_id = scope.sender_id
        event.message_obj.group_id = source.get_group_id()
        event.role = source.role
        event.plugins_name = None if source.plugins_name is None else list(source.plugins_name)
        private = event.is_private_chat() and not event.get_group_id()
        child = AgentContextWrapper(
            context=AstrAgentContext(context=child_context, event=event),
            tool_call_timeout=parent.tool_call_timeout,
        )

        async def work(job: Job) -> str:
            progress = HandoffProgress(job.progress)
            with detached_event_scope(event):
                depth_token = _SUBAGENT_DEPTH.set(1)
                progress_token = _HANDOFF_PROGRESS.set(progress)
                detached_token = _DETACHED.set(True)
                try:
                    async with AsyncExitStack() as stack:
                        images = []
                        for ref in image_refs:
                            if ref.lower().startswith(("base64://", "data:")):
                                media = await stack.enter_async_context(MediaResolver(ref, media_type="image").as_path())
                                ref = str(media.path)
                            images.append(ref)
                        results = await stack.enter_async_context(aclosing(original(
                            tool, child, input=prompt, image_urls=images, background_task=False,
                        )))
                        result = []
                        async for item in results:
                            if isinstance(item, CallToolResult):
                                if item.isError:
                                    raise RuntimeError("Child returned a tool error")
                                result.extend(part.text for part in item.content if isinstance(part, TextContent))
                        text = "\n".join(result).strip()
                        if not text:
                            raise RuntimeError("Child returned no final answer")
                        return text
                finally:
                    _DETACHED.reset(detached_token)
                    _HANDOFF_PROGRESS.reset(progress_token)
                    _SUBAGENT_DEPTH.reset(depth_token)

        async def notify(job: Job) -> None:
            if not platform_live():
                job.notification = "skipped"
                return
            if scope.conversation_id != await ctx.conversation_manager.get_curr_conversation_id(scope.umo):
                raise RuntimeError("Originating conversation is no longer selected")
            if job.discard or not platform_live():
                job.notification = "skipped"
                return
            message = f"子代理任务 {job.id}：{self._state_label(job.state)}。"
            if job.state == "cancelled" and job.progress:
                message += "\n" + HandoffProgress(job.progress).report_text()
            if private and job.result:
                message += "\n" + job.result[:1200]
            if not await ctx.send_message(session, MessageChain().message(message)):
                raise RuntimeError("No platform accepted the notification")

        try:
            job = self.jobs.start(scope, str(tool.agent.name), work, notify, timeout=timeout)
        except RuntimeError as exc:
            return response(str(exc), True)
        # Mark the exact run that accepted this background job so the
        # empty-reply repair (on_agent_done) can tell it apart from child runs.
        source.set_extra(BG_ACCEPTED_EXTRA, True)
        source.set_extra(BG_RUN_EXTRA, parent)
        self._track_lifecycle(job, event, platform_live, private, active_event_registry)
        return response(
            f"BACKGROUND_TASK_ACCEPTED task_id={job.id}。已在后台提交。"
            "请立即告知用户任务已受理，正常结束本轮；不要等待或轮询。"
            "结果可在后续轮次用 sar_task_result 查询。"
        )

    def _track_lifecycle(
        self, job: Job, event: Any, platform_live: Callable[[], bool], private: bool, registry: Any,
    ) -> None:
        # A personal session may use the core stop commands. Register a callback
        # rather than a Task: core adapter deletion waits for registered Tasks
        # with an unbounded gather. Shared group /stop must not see peer jobs.
        if private:
            registry.register(event)
            registry.register_agent_stop_callback(event, lambda: self.jobs.abort(job))
        registered = private
        loop = asyncio.get_running_loop()
        timer: asyncio.TimerHandle | None = None

        def cleanup(_task=None) -> None:
            nonlocal registered
            if timer is not None:
                timer.cancel()
            if registered:
                registry.unregister(event)
                registered = False

        def check() -> None:
            nonlocal timer
            if not platform_live():
                self.jobs.abort(job)
            if job.discard or job.task.done():
                cleanup()
            else:
                timer = loop.call_later(PLATFORM_CHECK_INTERVAL, check)

        timer = loop.call_later(PLATFORM_CHECK_INTERVAL, check)
        job.task.add_done_callback(cleanup)

    @staticmethod
    def _state_label(state: str) -> str:
        return {
            "running": "运行中", "cancelling": "正在取消", "cancelled": "已取消",
            "completed": "已完成", "timed_out": "已超时", "failed": "失败",
        }.get(state, state)

    def describe(self, job: Job) -> str:
        text = f"{job.id} {job.agent}：{self._state_label(job.state)}"
        if job.progress:
            text += "\n最近工具：" + "、".join(f"{entry.name}({self._state_label(entry.state)})" for entry in job.progress[-8:])
        if job.notification == "failed":
            text += "\n主动通知未送达，请主动查询。"
        return text

    @staticmethod
    def _is_handoff(tool: Any, config: GuardConfig) -> bool:
        if isinstance(tool, HandoffTool):
            return True
        prefix = config.handoff_prefix
        return bool(
            config.auto_detect_handoff
            and prefix
            and str(getattr(tool, "name", "")).startswith(prefix)
        )

    def _delegate_message(self) -> str:
        message = self._config_getter().get("delegate_required_message", "")
        if isinstance(message, str) and message.strip():
            return message
        return "DELEGATE_REQUIRED\n\nDelegate the remaining task using an available handoff tool."

    @staticmethod
    async def _close_iterator(iterator: AsyncGenerator[Any, None]) -> None:
        try:
            await iterator.aclose()
        except Exception:
            # Cancellation is already in progress. Cleanup must not turn a
            # requested stop into a new tool-execution failure.
            pass

    @staticmethod
    async def _send_stop_report(run_context: Any, progress: HandoffProgress) -> None:
        if progress.reported:
            return
        progress.reported = True
        event = getattr(getattr(run_context, "context", None), "event", None)
        plain_result = getattr(event, "plain_result", None)
        send = getattr(event, "send", None)
        if not callable(plain_result) or not callable(send):
            logger.warning("[SubAgentRouterGuard] cannot send subagent stop report")
            return
        try:
            await send(plain_result(progress.report_text()))
        except Exception:
            logger.exception(
                "[SubAgentRouterGuard] failed to send subagent stop report"
            )

    def _debug(
        self, run_context: Any, agent_type: str, tool_name: str, decision: Any
    ) -> None:
        if not bool(self._config_getter().get("debug_log", False)):
            return
        event = getattr(getattr(run_context, "context", None), "event", None)
        session = getattr(event, "unified_msg_origin", "unknown")
        logger.info(
            "[SubAgentRouterGuard] session=%s agent=%s tool=%s used=%s/%s action=%s reason=%s",
            session,
            agent_type,
            tool_name,
            decision.used,
            decision.budget,
            decision.action,
            decision.reason,
        )
