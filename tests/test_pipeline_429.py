"""Isolation E2E harness for the actual AstrBot 4.29.4 event pipeline.

What this exercises (real code, not mocks of the framework):

* the real ``EventBus`` consuming a real ``asyncio.Queue``,
* the real ``PipelineScheduler`` and every builtin pipeline stage
  (waking check -> preprocess -> process -> result decorate -> respond),
* the real main agent runner (``ToolLoopAgentRunner`` via
  ``build_main_agent``) with a deterministic scripted provider,
* the real native ``HandoffTool`` produced by the subagent orchestrator,
* the real plugin under test loaded through ``PluginManager.reload()``,
* a synthetic sender platform adapter that records everything AstrBot
  sends, including proactive ``Context.send_message()`` deliveries.

Scenario: one 61s child handoff plus three follow-up conversation turns,
driven with real timed ``asyncio.sleep`` waits (no fake clocks).

Contract under test (planned router-guard behaviour on 4.29.4):

* default async for a real Handoff even when ``background_task=false``,
* acknowledgement tool text ``BACKGROUND_TASK_ACCEPTED task_id=<uuid>``,
* completion delivered directly via ``Context.send_message`` containing
  ``任务 <id>`` and a bounded result preview for DMs,
* commands ``/sar_tasks``, ``/sar_status <id>``, ``/sar_cancel <id>``,
  ``/sar_stop`` handled by the plugin instead of falling through to the LLM,
* LLM-readable ``sar_task_result`` tool,
* privacy boundary: group traffic only ever sees task metadata; the raw
  child body stays inside the owning private session.

Run it with ``tests/run-429.sh`` (pinned image, ``--network none``, fresh
data, production source mounted read-only).  On any other runtime - e.g.
the 4.27.5 regression image used by ``verify.sh`` - every test here skips
itself via the runtime version guard below.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import unittest
import uuid

# Fresh, isolated data root. run-429.sh points this at a tmpfs path.
os.environ.setdefault("ASTRBOT_ROOT", "/tmp/astrbot429-e2e")
os.environ.setdefault("ASTRBOT_DISABLE_METRICS", "1")
os.environ.setdefault("TESTING", "1")

# --- runtime version guard (must stay dependency-free on old runtimes) ---


def _runtime_version() -> str:
    try:
        import astrbot  # noqa: PLC0415

        return str(getattr(astrbot, "__version__", "") or "")
    except Exception:  # pragma: no cover - defensive
        return ""


RUNTIME_VERSION = _runtime_version()
REQUIRES_429 = RUNTIME_VERSION.startswith("4.29")

# --- scenario constants (shared with the assertions below) ---

PROVIDER_ID = "fake-e2e"
ADAPTER_NAME = "synthetic"
ADAPTER_ID = "synthetic-e2e"
BOT_ID = "e2e-bot"
DM_SESSION = "e2e-dm-1"
GROUP_ID = "e2e-group-1"
SENDER_ID = "e2e-user-1"

CHILD_NAME = "worker"
CHILD_PROMPT = "E2E_CHILD_SYSTEM_PROMPT runs the long child task."
CHILD_SECONDS = 61
CHILD_TOOL_DONE = "E2E_CHILD_TOOL_DONE"
CHILD_RESULT = "E2E_CHILD_RESULT " + ("child-body " * 300)
MAIN_TURN1 = "E2E_TURN1 please start the long child task"
ACK_RE = re.compile(r"BACKGROUND_TASK_ACCEPTED\s+task_id\s*=\s*([0-9a-fA-F]{32,36})")
# Bounded preview budget asserted on the completion notification.
PREVIEW_MAX_CHARS = 1500
# turn1 must come back well before the 61s child finishes when async.
TURN1_BUDGET_S = 30.0
TURN_BUDGET_S = 25.0
CHILD_BUDGET_S = 55.0  # < CHILD_SECONDS: turns must land while child runs

if REQUIRES_429:
    from astrbot.core import LogBroker, LogManager, astrbot_config, db_helper
    from astrbot.core import logger as astrbot_logger
    from astrbot.core.agent.tool import FunctionTool
    from astrbot.core.core_lifecycle import AstrBotCoreLifecycle
    from astrbot.core.message.components import Plain
    from astrbot.core.platform.astr_message_event import AstrMessageEvent
    from astrbot.core.platform.astrbot_message import (
        AstrBotMessage,
        Group,
        MessageMember,
    )
    from astrbot.core.platform.message_type import MessageType
    from astrbot.core.platform.platform import Platform
    from astrbot.core.platform.platform_metadata import PlatformMetadata
    from astrbot.core.provider.entities import (
        LLMResponse,
        ProviderMeta,
        ProviderType,
    )
    from astrbot.core.provider.provider import Provider

    # ------------------------------------------------------------------
    # Deterministic scripted provider (external boundary #1)
    # ------------------------------------------------------------------

    class FakeProvider(Provider):
        """Chat provider whose every answer comes from a fixed script.

        The script distinguishes main-agent runs from child runs by the
        system prompt the framework passes in ``contexts[0]``, and keys the
        main run off the user markers embedded in the conversation text.
        """

        def __init__(self) -> None:
            super().__init__(
                {
                    "id": PROVIDER_ID,
                    "type": "fake_e2e",
                    "model": "fake-e2e-1",
                    "key": ["unused"],
                },
                {},
            )
            self.set_model("fake-e2e-1")
            self.calls: list[dict] = []
            self._issued: set[str] = set()

        # -- Provider API ------------------------------------------------
        def get_current_key(self) -> str:
            return "unused"

        def set_key(self, key: str) -> None:  # noqa: ARG002
            return None

        async def get_models(self) -> list[str]:
            return ["fake-e2e-1"]

        def meta(self) -> ProviderMeta:
            return ProviderMeta(
                id=PROVIDER_ID,
                model=self.get_model(),
                type="fake_e2e",
                provider_type=ProviderType.CHAT_COMPLETION,
            )

        # -- helpers ------------------------------------------------------
        @staticmethod
        def _flatten(content) -> str:
            if content is None:
                return ""
            if isinstance(content, str):
                return content
            if isinstance(content, (list, tuple)):
                parts = []
                for item in content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict):
                        parts.append(str(item.get("text", item.get("content", ""))))
                    else:
                        parts.append(str(getattr(item, "text", item)))
                return "\n".join(parts)
            return str(content)

        @classmethod
        def _messages_from_contexts(cls, contexts) -> list[tuple[str, str]]:
            out: list[tuple[str, str]] = []
            for msg in contexts or []:
                if isinstance(msg, dict):
                    role = str(msg.get("role", ""))
                    text = cls._flatten(msg.get("content"))
                else:
                    role = str(getattr(msg, "role", ""))
                    text = cls._flatten(getattr(msg, "content", msg))
                out.append((role, text))
            return out

        @classmethod
        def _blob_from_contexts(cls, contexts) -> str:
            return "\n".join(text for _, text in cls._messages_from_contexts(contexts))

        @staticmethod
        def _tool_names(func_tool) -> list[str]:
            if func_tool is None:
                return []
            names = getattr(func_tool, "names", None)
            if callable(names):
                try:
                    return list(names())
                except Exception:  # pragma: no cover - defensive
                    pass
            return [str(getattr(t, "name", t)) for t in func_tool]

        @staticmethod
        def _result_text(tool_calls_result) -> str:
            if not tool_calls_result:
                return ""
            items = (
                tool_calls_result
                if isinstance(tool_calls_result, (list, tuple))
                else [tool_calls_result]
            )
            out = []
            for item in items:
                content = getattr(item, "content", None)
                if content is None and isinstance(item, dict):
                    content = item.get("content")
                if isinstance(content, (list, tuple)):
                    for part in content:
                        out.append(str(getattr(part, "text", part)))
                else:
                    out.append(str(content if content is not None else item))
            return "\n".join(out)

        # -- the script ---------------------------------------------------
        async def text_chat(  # noqa: PLR0911, PLR0912
            self,
            prompt=None,
            contexts=None,
            func_tool=None,
            tool_calls_result=None,
            **kwargs,
        ) -> LLMResponse:
            messages = self._messages_from_contexts(contexts)
            blob = "\n".join(
                part
                for part in (
                    "\n".join(text for _, text in messages),
                    str(prompt or ""),
                    self._result_text(tool_calls_result),
                )
                if part
            )
            # The current turn: newest message carrying one of our markers.
            # History from earlier tests shares this session, so scanning the
            # whole blob for markers would answer the wrong turn.
            current = ""
            for _role, text in reversed(messages):
                if any(
                    marker in text
                    for marker in ("E2E_TURN", "E2E_SMOKE", "E2E_GROUP")
                ):
                    current = text
                    break
            call = {
                "blob": blob,
                "current": current,
                "tool_names": self._tool_names(func_tool),
                "session_id": kwargs.get("session_id"),
                "at": time.monotonic(),
            }
            self.calls.append(call)
            return self._respond(call)

        async def text_chat_stream(self, **kwargs):  # pragma: no cover
            """Streaming fallback: one chunk then the scripted answer."""
            answer = await self.text_chat(**kwargs)
            yield answer

        def _respond(self, call: dict) -> LLMResponse:
            blob = call["blob"]
            current = call["current"]

            # --- child (nested handoff) run -----------------------------
            if CHILD_PROMPT in blob:
                if CHILD_TOOL_DONE in blob:
                    return LLMResponse(role="assistant", completion_text=CHILD_RESULT)
                if "child" not in self._issued:
                    self._issued.add("child")
                    return self._tool_call("child_slow_tool", {"seconds": CHILD_SECONDS})
                return LLMResponse(
                    role="assistant", completion_text="E2E_CHILD_FALLBACK"
                )

            # --- main agent run ------------------------------------------
            if "E2E_SMOKE" in current:
                return LLMResponse(role="assistant", completion_text="E2E_SMOKE_PONG")

            if "E2E_TURN1" in current:
                if ACK_RE.search(blob):
                    return LLMResponse(
                        role="assistant", completion_text="E2E_MAIN_ACK_REPLY"
                    )
                if "transfer_to_worker" not in self._issued:
                    self._issued.add("transfer_to_worker")
                    return self._tool_call(
                        "transfer_to_worker",
                        {"input": "run the 61s child task", "background_task": False},
                    )
                # Sync/legacy path: the child result came back inline.
                return LLMResponse(
                    role="assistant", completion_text="E2E_MAIN_SYNC_DONE"
                )

            # Turn 1, second round: the tool result replaced the marker, so
            # no message in the current history carries an E2E_* marker.
            if not current and "E2E_TURN1" in blob:
                if ACK_RE.search(blob):
                    return LLMResponse(
                        role="assistant", completion_text="E2E_MAIN_ACK_REPLY"
                    )
                return LLMResponse(
                    role="assistant", completion_text="E2E_MAIN_SYNC_DONE"
                )

            for turn in (2, 3, 4):
                if f"E2E_TURN{turn}" in current:
                    return LLMResponse(
                        role="assistant", completion_text=f"E2E_TURN{turn}_OK"
                    )

            if "E2E_GROUP" in current:
                if "sar_task_result" not in self._issued:
                    self._issued.add("sar_task_result")
                    if "sar_task_result" in call["tool_names"]:
                        return self._tool_call(
                            "sar_task_result", {"task_id": "<from status reply>"}
                        )
                    # Tool missing (baseline): fall through to a plain answer.
                return LLMResponse(
                    role="assistant", completion_text="E2E_GROUP_TOOL_DONE"
                )

            return LLMResponse(role="assistant", completion_text="E2E_DEFAULT_REPLY")

        @staticmethod
        def _tool_call(name: str, args: dict) -> LLMResponse:
            return LLMResponse(
                role="assistant",
                completion_text="",
                tools_call_name=[name],
                tools_call_args=[args],
                tools_call_ids=[f"call-{uuid.uuid4().hex[:12]}"],
            )

    # ------------------------------------------------------------------
    # Synthetic sender platform (external boundary #2)
    # ------------------------------------------------------------------

    class SyntheticMessageEvent(AstrMessageEvent):
        """Message event whose ``send()`` records instead of transmitting."""

        def __init__(self, message_str, message_obj, platform_meta, session_id):
            super().__init__(message_str, message_obj, platform_meta, session_id)
            self.sent: list[str] = []
            self.sent_at: list[float] = []

        async def send(self, message) -> None:
            # Mirror the framework bookkeeping the pipeline relies on, but
            # skip Metric.upload (network is disabled in this harness).
            if message is not None and getattr(message, "chain", None):
                self.trace.record(
                    "response_sent",
                    kind="response",
                    message=self._outline_chain(message.chain),
                    component_types=[
                        str(c.type) for c in message.chain  # type: ignore[attr-defined]
                    ],
                    component_count=len(message.chain),
                    message_type=message.type,
                )
            self._has_send_oper = True
            if message is None:
                return
            text = "".join(
                getattr(component, "text", "")
                for component in getattr(message, "chain", [])
                if isinstance(component, Plain)
            )
            if text:
                self.sent.append(text)
                self.sent_at.append(time.monotonic())

    class SyntheticAdapter(Platform):
        """Registered adapter recording proactive (Context.send_message) sends."""

        def __init__(self, config: dict, event_queue: asyncio.Queue) -> None:
            super().__init__(config, event_queue)
            self.proactive: list[dict] = []
            self._meta = PlatformMetadata(
                name=ADAPTER_NAME,
                description="synthetic E2E sender",
                id=ADAPTER_ID,
                support_streaming_message=False,
                support_proactive_message=True,
            )

        def run(self):  # pragma: no cover - never started by the harness
            async def _noop() -> None:
                return None

            return _noop()

        def meta(self) -> PlatformMetadata:
            return self._meta

        async def send_by_session(self, session, message_chain) -> None:
            text = "".join(
                getattr(component, "text", "")
                for component in getattr(message_chain, "chain", [])
                if isinstance(component, Plain)
            )
            self.proactive.append(
                {
                    "session": str(session),
                    "text": text,
                    "at": time.monotonic(),
                }
            )

    # ------------------------------------------------------------------
    # Harness
    # ------------------------------------------------------------------

    class PipelineHarness:
        """Boots the real core once and drives messages through the queue."""

        def __init__(self, lifecycle: AstrBotCoreLifecycle, adapter, provider):
            self.lifecycle = lifecycle
            self.adapter = adapter
            self.provider = provider
            self.event_queue = lifecycle.event_queue
            self.dispatch_task: asyncio.Task | None = None
            self.child_started_at: float | None = None
            self.child_finished_at: float | None = None
            self.plugin = None

        # -- boot ---------------------------------------------------------
        @classmethod
        async def start(cls) -> "PipelineHarness":
            _apply_config(astrbot_config)

            log_broker = LogBroker()
            LogManager.set_queue_handler(astrbot_logger, log_broker)
            lifecycle = AstrBotCoreLifecycle(log_broker, db_helper)
            await lifecycle.initialize()

            # Re-apply after boot: the config manager may have rebuilt its
            # object graph while writing the fresh config files.
            _apply_config(astrbot_config)
            _apply_config(lifecycle.astrbot_config_mgr.default_conf)
            for conf in lifecycle.astrbot_config_mgr.confs.values():
                _apply_config(conf)

            provider = FakeProvider()
            pm = lifecycle.provider_manager
            pm.provider_insts.append(provider)
            pm.inst_map[PROVIDER_ID] = provider

            # Deterministic child tool: the 61s wait is a real timed sleep.
            harness_holder: dict = {}

            async def _child_slow_tool(_event, seconds: int = CHILD_SECONDS) -> str:
                # AstrBot invokes registered handlers as handler(event, **args).
                seconds = int(seconds)
                harness = harness_holder.get("harness")
                if harness is not None:
                    harness.child_started_at = time.monotonic()
                await asyncio.sleep(seconds)
                if harness is not None:
                    harness.child_finished_at = time.monotonic()
                return CHILD_TOOL_DONE

            pm.llm_tools.add_func(
                name="child_slow_tool",
                func_args=[
                    {
                        "name": "seconds",
                        "type": "integer",
                        "description": "seconds to sleep",
                    }
                ],
                desc="Deterministic E2E child tool that really waits.",
                handler=_child_slow_tool,
            )

            adapter = SyntheticAdapter({"id": ADAPTER_ID}, lifecycle.event_queue)
            lifecycle.platform_manager.platform_insts.append(adapter)

            harness = cls(lifecycle, adapter, provider)
            harness_holder["harness"] = harness

            # The real event bus loop.
            harness.dispatch_task = asyncio.create_task(
                lifecycle.event_bus.dispatch(), name="e2e-event-bus"
            )

            # Record which plugin instance the real loader instantiated.
            for star in lifecycle.plugin_manager.context.get_all_stars():
                if type(star).__name__ == "SubAgentRouterGuard":
                    harness.plugin = star
            return harness

        async def stop(self) -> None:
            if self.dispatch_task is not None:
                self.dispatch_task.cancel()
                try:
                    await self.dispatch_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            try:
                await self.lifecycle.stop()
            except Exception:  # noqa: BLE001 - teardown must not mask results
                pass

        # -- messages -----------------------------------------------------
        @staticmethod
        def _build_message(text: str, *, group: bool) -> AstrBotMessage:
            message = AstrBotMessage()
            message.type = (
                MessageType.GROUP_MESSAGE if group else MessageType.FRIEND_MESSAGE
            )
            message.self_id = BOT_ID
            message.session_id = GROUP_ID if group else DM_SESSION
            message.message_id = uuid.uuid4().hex
            message.sender = MessageMember(user_id=SENDER_ID, nickname="E2E User")
            message.message = [Plain(text)]
            message.message_str = text
            message.raw_message = text
            if group:
                message.group = Group(group_id=GROUP_ID)
            return message

        def make_event(self, text: str, *, group: bool = False) -> SyntheticMessageEvent:
            message = self._build_message(text, group=group)
            return SyntheticMessageEvent(
                message.message_str,
                message,
                self.adapter.meta(),
                message.session_id,
            )

        def submit(self, event: SyntheticMessageEvent) -> None:
            self.event_queue.put_nowait(event)

        @staticmethod
        async def _poll(predicate, timeout: float, interval: float = 0.05):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                found = predicate()
                if found:
                    return found
                await asyncio.sleep(interval)
            return predicate()

        async def wait_reply(
            self, event: SyntheticMessageEvent, timeout: float
        ) -> list[str]:
            await self._poll(lambda: event.sent or None, timeout)
            return list(event.sent)

        async def wait_proactive(
            self, predicate, timeout: float
        ) -> dict | None:
            def _check():
                for item in self.adapter.proactive:
                    if predicate(item):
                        return item
                return None

            return await self._poll(_check, timeout)

        async def drain(self, seconds: float) -> None:
            await asyncio.sleep(seconds)


def _apply_config(conf) -> None:
    """Force the deterministic E2E configuration onto an AstrBot config."""
    if not isinstance(conf, dict):
        return
    provider_settings = conf.setdefault("provider_settings", {})
    provider_settings["enable"] = True
    provider_settings["streaming_response"] = False

    agent_runner = conf.setdefault("agent_runner", {})
    agent_runner["runner_type"] = "local"
    model = agent_runner.setdefault("config", {}).setdefault("model", {})
    model["provider_id"] = PROVIDER_ID

    conf["subagent_orchestrator"] = {
        "main_enable": True,
        "router_system_prompt": "",
        "agents": [
            {
                "name": CHILD_NAME,
                "enabled": True,
                "system_prompt": CHILD_PROMPT,
                "public_description": "E2E long-running child agent",
                # Explicit tool list: an omitted/empty list makes
                # _build_handoff_toolset() return None and the child would run
                # with no executable tools at all.
                "tools": ["child_slow_tool"],
            }
        ],
    }
    conf["disable_metrics"] = True


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


@unittest.skipUnless(
    REQUIRES_429,
    f"test_pipeline_429 requires the AstrBot 4.29.x runtime (found {RUNTIME_VERSION or 'none'})",
)
class Pipeline429E2ETests(unittest.TestCase):
    """End-to-end assertions against the live 4.29.4 pipeline."""

    harness = None
    loop: asyncio.AbstractEventLoop | None = None
    task_id: str | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.loop = asyncio.new_event_loop()
        try:
            cls.harness = cls.loop.run_until_complete(
                asyncio.wait_for(PipelineHarness.start(), timeout=180)
            )
        except BaseException:
            cls.loop.close()
            cls.loop = None
            raise

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.loop is None:
            return
        try:
            if cls.harness is not None:
                cls.loop.run_until_complete(
                    asyncio.wait_for(cls.harness.stop(), timeout=60)
                )
        finally:
            cls.loop.close()
            cls.loop = None

    def _run(self, coro, timeout: float):
        assert self.loop is not None
        return self.loop.run_until_complete(asyncio.wait_for(coro, timeout))

    def _fresh_script(self) -> None:
        self.harness.provider.calls.clear()
        self.harness.provider._issued.clear()
        self.harness.child_started_at = None
        self.harness.child_finished_at = None

    # -- 1. harness validity --------------------------------------------
    def test_01_dm_pipeline_smoke(self) -> None:
        """A plain DM traverses queue -> scheduler -> runner -> adapter."""
        self._fresh_script()
        event = self.harness.make_event("E2E_SMOKE_PING")
        self.harness.submit(event)
        replies = self._run(self.harness.wait_reply(event, 60), 70)
        self.assertTrue(replies, "no reply reached the synthetic adapter")
        self.assertIn("E2E_SMOKE_PONG", "".join(replies))
        self.assertTrue(self.harness.provider.calls, "provider was never called")
        self.assertIn(
            "E2E_SMOKE_PING",
            self.harness.provider.calls[0]["blob"],
            "the scripted provider did not receive the user text",
        )

    # -- 2. the long reproduction: 61s child + three turns ---------------
    def test_02_handoff_61s_child_plus_three_turns(self) -> None:
        """Async handoff: ack now, three turns while the child runs, then a
        direct completion notification with a bounded preview."""
        self._fresh_script()
        harness = self.harness
        started = time.monotonic()

        # Turn 1: hand the long task to the child.
        turn1 = harness.make_event(MAIN_TURN1)
        harness.submit(turn1)
        replies = self._run(harness.wait_reply(turn1, 90), 110)
        turn1_elapsed = time.monotonic() - started
        self.assertTrue(replies, "turn 1 produced no reply")

        acks = [
            match.group(1)
            for call in harness.provider.calls
            for match in [ACK_RE.search(call["blob"])]
            if match
        ]
        self.assertTrue(
            acks,
            "no BACKGROUND_TASK_ACCEPTED task_id in any tool result seen by "
            "the main agent (handoff was not acknowledged asynchronously)",
        )
        task_id = acks[0].rstrip(".,)")
        self.assertRegex(
            task_id,
            r"^[0-9a-fA-F-]{32,36}$",
            f"acknowledgement task_id is not a uuid: {task_id!r}",
        )
        type(self).task_id = task_id

        self.assertIn(
            "E2E_MAIN_ACK_REPLY",
            "".join(replies),
            f"main turn did not continue after the ack: {replies!r}",
        )
        self.assertLess(
            turn1_elapsed,
            TURN1_BUDGET_S,
            f"turn 1 took {turn1_elapsed:.1f}s: the main turn waited for the "
            f"{CHILD_SECONDS}s child instead of returning asynchronously",
        )

        # Turns 2-4 must be answered while the child is still running.
        for turn in (2, 3, 4):
            event = harness.make_event(f"E2E_TURN{turn} status please")
            harness.submit(event)
            replies = self._run(harness.wait_reply(event, TURN_BUDGET_S + 10), 60)
            joined = "".join(replies)
            self.assertIn(
                f"E2E_TURN{turn}_OK",
                joined,
                f"turn {turn} was not answered by the runner: {joined!r}",
            )
            elapsed = time.monotonic() - started
            self.assertLess(
                elapsed,
                CHILD_BUDGET_S,
                f"turn {turn} landed at +{elapsed:.1f}s, i.e. after the "
                f"{CHILD_SECONDS}s child finished: the session was blocked",
            )
            self.assertIsNone(
                harness.child_finished_at,
                f"turn {turn} was answered only after the child finished",
            )

        # Completion: direct notification through Context.send_message.
        notification = self._run(
            harness.wait_proactive(
                lambda item: task_id in item["text"] and "任务" in item["text"],
                120,
            ),
            140,
        )
        self.assertIsNotNone(
            notification,
            "no direct completion notification carrying 任务 <id> arrived "
            f"within 120s (recorded: {[p['text'][:80] for p in harness.adapter.proactive]!r})",
        )
        text = notification["text"]
        self.assertIn(
            CHILD_RESULT.split()[1][:20],
            text,
            "notification carries no bounded preview of the child result",
        )
        self.assertLessEqual(
            len(text),
            PREVIEW_MAX_CHARS,
            f"completion notification is not bounded: {len(text)} chars",
        )
        self.assertLess(
            len(text),
            len(CHILD_RESULT),
            "completion notification is not a preview of the child result",
        )
        self.assertTrue(
            harness.child_finished_at, "the child never actually finished"
        )

    # -- 3. commands, sar_task_result, group privacy boundary ------------
    def test_03_commands_and_group_privacy(self) -> None:
        """Plugin-owned commands are answered by the plugin (not the LLM),
        and group traffic only ever sees task metadata."""
        self._fresh_script()
        harness = self.harness
        if not type(self).task_id:
            self.skipTest("no task id from test_02 (that run did not reach the ack)")

        task_id = type(self).task_id

        # /sar_tasks: plugin must intercept instead of falling to the LLM.
        listing = harness.make_event("/sar_tasks")
        harness.submit(listing)
        replies = self._run(harness.wait_reply(listing, 40), 50)
        joined = "".join(replies)
        self.assertTrue(replies, "/sar_tasks produced no reply")
        self.assertNotIn(
            "E2E_DEFAULT_REPLY",
            joined,
            "/sar_tasks fell through to the LLM instead of a plugin handler",
        )
        self.assertIn(task_id, joined, "/sar_tasks did not list the running task")

        # /sar_status <id> in DM: metadata, never the raw child body.
        status = harness.make_event(f"/sar_status {task_id}")
        harness.submit(status)
        replies = self._run(harness.wait_reply(status, 40), 50)
        joined = "".join(replies)
        self.assertNotIn("E2E_DEFAULT_REPLY", joined)
        self.assertIn(task_id, joined, "/sar_status did not echo the task id")
        self.assertNotIn("child-body", joined, "/sar_status leaked the child body")

        # /sar_cancel <id> is handled by the plugin.
        cancel = harness.make_event(f"/sar_cancel {task_id}")
        harness.submit(cancel)
        replies = self._run(harness.wait_reply(cancel, 40), 50)
        self.assertNotIn(
            "E2E_DEFAULT_REPLY",
            "".join(replies),
            "/sar_cancel fell through to the LLM",
        )

        # /sar_stop is handled by the plugin.
        stop = harness.make_event("/sar_stop")
        harness.submit(stop)
        replies = self._run(harness.wait_reply(stop, 40), 50)
        self.assertNotIn(
            "E2E_DEFAULT_REPLY",
            "".join(replies),
            "/sar_stop fell through to the LLM",
        )

        # Group: the DM task is scoped to the originating adapter session and
        # conversation, so a shared session only ever learns it is unknown —
        # never metadata or the raw child body.
        group_status = harness.make_event(f"/sar_status {task_id}", group=True)
        harness.submit(group_status)
        replies = self._run(harness.wait_reply(group_status, 40), 50)
        joined = "".join(replies)
        self.assertNotIn(
            "E2E_DEFAULT_REPLY",
            joined,
            "group /sar_status fell through to the LLM",
        )
        self.assertIn("未找到此任务", joined, "group /sar_status leaked task metadata")
        self.assertNotIn(
            task_id, joined, "group /sar_status leaked the task id"
        )
        self.assertNotIn(
            "child-body", joined, "group /sar_status leaked the child body"
        )

        group_event = harness.make_event(
            "/E2E_GROUP_FETCH the task result please", group=True
        )
        harness.submit(group_event)
        replies = self._run(harness.wait_reply(group_event, 40), 50)
        joined = "".join(replies)
        tool_names: list[str] = []
        for call in harness.provider.calls:
            if "E2E_GROUP_FETCH" in call["blob"]:
                tool_names = call["tool_names"]
        self.assertIn(
            "sar_task_result",
            tool_names,
            "sar_task_result is not offered to the LLM in the group session",
        )
        self.assertNotIn(
            "child-body",
            joined,
            "group session received the raw child result body",
        )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
