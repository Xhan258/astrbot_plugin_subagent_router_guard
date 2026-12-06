"""AstrBot 4.29.4 event bus / pipeline / real runners, with offline I/O seams."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from pathlib import Path
from uuid import uuid4

import pytest

if os.getenv("SAR_INTEGRATION_429") != "1":
    pytest.skip("Exact 4.29.4 runtime required (see run-429-isolated.sh)", allow_module_level=True)

import astrbot
from astrbot.core import astrbot_config, db_helper
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.astr_agent_tool_exec import FunctionToolExecutor
from astrbot.core.core_lifecycle import AstrBotCoreLifecycle
from astrbot.core.cron.events import CronMessageEvent
from astrbot.core.log import LogBroker
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.platform.message_session import MessageSession
from astrbot.core.platform.message_type import MessageType
from astrbot.core.platform.platform import Platform
from astrbot.core.platform.platform_metadata import PlatformMetadata
from astrbot.core.provider.entities import LLMResponse, ProviderMeta, ProviderType
from astrbot.core.provider.provider import Provider
from astrbot.core.utils.active_event_registry import active_event_registry
from astrbot.core.utils.astrbot_path import get_astrbot_plugin_path

NAME = "astrbot_plugin_subagent_router_guard"
ID = r"[a-f0-9]{32}"


class CapturePlatform(Platform):
    def __init__(self, queue):
        super().__init__({"id": "capture"}, queue)
        self.out = []

    def meta(self):
        return PlatformMetadata(name="aiocqhttp", description="offline test adapter", id="capture")

    async def run(self):
        pass

    async def send_by_session(self, session, chain):
        self.out.append((str(session), chain.get_plain_text()))


class LocalProvider(Provider):
    def __init__(self, worker=False):
        self.worker = worker
        name = "worker" if worker else "main"
        super().__init__({"id": name, "type": "sar_fixture", "model": name}, {})
        self.set_model(name)
        self.started = {}
        self.ended = {}
        self.requests = 0
        self.silent_next = False
        self.repair_calls = 0
        self.repair_fail_next = False
        self.stubborn_cancelled = asyncio.Event()
        self.stubborn_release = asyncio.Event()

    def meta(self):
        return ProviderMeta(id=self.model_name, model=self.model_name, type="sar_fixture", provider_type=ProviderType.CHAT_COMPLETION)

    def get_current_key(self):
        return ""

    def set_key(self, key):
        pass

    async def get_models(self):
        return [self.model_name]

    @staticmethod
    def call(tool, **args):
        return LLMResponse(role="assistant", tools_call_name=[tool], tools_call_args=[args], tools_call_ids=[uuid4().hex])

    @staticmethod
    def answer(text):
        return LLMResponse(role="assistant", result_chain=MessageChain().message(text))

    async def text_chat(self, *, contexts, func_tool: ToolSet | None = None, **kwargs):
        self.requests += 1
        prompt_text = kwargs.get("prompt")
        if isinstance(prompt_text, str) and prompt_text:
            # Context.llm_generate(prompt=...) 的一次性补生成请求：
            # prompt 才是最后一条用户消息，contexts 仅是历史。
            if "没有向用户输出" in prompt_text:
                self.repair_calls += 1
                if self.repair_fail_next:
                    self.repair_fail_next = False
                    return LLMResponse(role="err", completion_text="")
                return self.answer(
                    "repaired-ack" if "后台执行" in prompt_text else "repaired-general"
                )
            return self.answer("unexpected request: " + prompt_text)
        current = contexts[-1].model_dump() if hasattr(contexts[-1], "model_dump") else contexts[-1]
        text = current.get("content", "")
        if isinstance(text, list):
            text = "\n".join(part.get("text", "") for part in text if isinstance(part, dict))
        elif not isinstance(text, str):
            text = str(text)
        if self.worker:
            if current.get("role") == "tool" and text == "fixture tool finished":
                return self.answer("private-result-long")
            _, name, delay = re.search(r"WORK ([a-z]+) ([0-9.]+)", text).group().split()
            if name == "long":
                assert func_tool is not None and func_tool.get_tool("sar_fixture_wait") is not None
                return self.call("sar_fixture_wait", seconds=float(delay))
            self.started[name] = asyncio.get_running_loop().time()
            try:
                if name == "fail":
                    raise RuntimeError("synthetic provider failure")
                try:
                    await asyncio.sleep(float(delay))
                except asyncio.CancelledError:
                    if name != "stubborn":
                        raise
                    self.stubborn_cancelled.set()
                    await self.stubborn_release.wait()
                if name == "hollow":
                    # A child agent that ends with no final answer.
                    return LLMResponse(role="assistant", completion_text="")
                return self.answer(f"private-result-{name}")
            finally:
                self.ended[name] = asyncio.get_running_loop().time()
        if current.get("role") == "tool":
            if "private-result-control" in text and "round 0" in text:
                return self.answer("reply round 0")
            if match := re.search(rf"BACKGROUND_TASK_ACCEPTED task_id=({ID})", text):
                if self.silent_next:
                    # The empty-reply bug: the main agent ends this turn silently
                    # right after the delegation was accepted.
                    self.silent_next = False
                    return LLMResponse(role="assistant", completion_text="")
                return self.answer("accepted " + match[1])
            return self.answer("tool: " + text)
        if text.split("\n", 1)[0].strip() in {"/plain", "plain"}:
            # A main-agent turn that ends with no visible output and no tool call.
            # (The framework appends a <system_reminder> block to the user text.)
            return LLMResponse(role="assistant", completion_text="")
        if match := re.search(r"launch ([a-z]+) ([0-9.]+)", text):
            assert func_tool is not None and func_tool.get_tool("transfer_to_sar_worker")
            self.silent_next = match[1] in {"quiet", "solo", "flaky"}
            self.repair_fail_next = match[1] == "flaky"
            return self.call("transfer_to_sar_worker", input=f"WORK {match[1]} {match[2]}", background_task=False)
        if match := re.search(rf"read ({ID})", text):
            assert func_tool is not None and func_tool.get_tool("sar_task_result")
            return self.call("sar_task_result", task_id=match[1])
        if match := re.search(r"round ([0-9]+)", text):
            return self.answer("reply round " + match[1])
        return self.answer("unexpected request: " + text)


async def until(predicate, timeout=5):
    async with asyncio.timeout(timeout):
        while not (value := predicate()):
            await asyncio.sleep(0.01)
        return value


async def scenario(monkeypatch):
    assert astrbot.__version__ == "4.29.4"
    source = Path(__file__).resolve().parents[1]
    target = Path(get_astrbot_plugin_path()) / NAME
    archive = Path("/artifact.zip")
    rollback = Path("/rollback.zip")
    if not archive.exists():
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(".git", "tests", "__pycache__"))
    astrbot_config["subagent_orchestrator"] = {
        "main_enable": True,
        "agents": [{"name": "sar_worker", "provider_id": "worker", "tools": ["sar_fixture_wait"]}],
    }
    astrbot_config["platform"] = []
    astrbot_config["admins_id"] = ["alice"]
    astrbot_config["wake_prefix"] = ["/"]
    astrbot_config["platform_settings"]["unique_session"] = False
    astrbot_config["provider_settings"]["streaming_response"] = False
    astrbot_config["provider_ltm_settings"]["group_message_history_enable"] = False
    original_execute = FunctionToolExecutor.__dict__["execute"]
    bot = AstrBotCoreLifecycle(LogBroker(), db_helper)
    await bot.initialize()

    async def install(package):
        upload = Path("/work/upload.zip")
        shutil.copyfile(package, upload)
        await bot.plugin_manager.install_plugin_from_file(str(upload))
        return bot.star_context.get_registered_star(NAME)

    if rollback.exists():
        assert archive.exists()
        old = await install(rollback)
        assert old.version == "0.1.4"
        old.star_cls.config["enabled"] = False
        old.star_cls.config.save_config()
    if archive.exists():
        upgraded = await install(archive)
        assert upgraded.version == "0.4.0"
        if rollback.exists():
            assert upgraded.star_cls.config["enabled"] is False
            reverted = await install(rollback)
            assert reverted.version == "0.1.4" and reverted.star_cls.config["enabled"] is False
            upgraded = await install(archive)
            assert upgraded.version == "0.4.0" and upgraded.star_cls.config["enabled"] is False
            upgraded.star_cls.config["enabled"] = True
            print("4.29.4: old → candidate → old → candidate installed; existing setting preserved")
    adapter = CapturePlatform(bot.event_queue)
    bot.platform_manager.platform_insts.append(adapter)
    bot.platform_manager._inst_map["capture"] = {"inst": adapter, "client_id": adapter.client_self_id}
    main, worker = LocalProvider(), LocalProvider(worker=True)

    class WaitTool(FunctionTool):
        async def call(self, context, *, seconds):
            worker.started["long"] = asyncio.get_running_loop().time()
            try:
                await asyncio.sleep(seconds)
            finally:
                worker.ended["long"] = asyncio.get_running_loop().time()
            return "fixture tool finished"

    bot.star_context.add_llm_tools(WaitTool(
        name="sar_fixture_wait", description="Wait for a deterministic integration test interval",
        parameters={"type": "object", "properties": {"seconds": {"type": "number"}}, "required": ["seconds"]},
    ))

    async def get_provider(provider_id):
        return {"main": main, "worker": worker}.get(provider_id)

    async def using_provider(provider_type=ProviderType.CHAT_COMPLETION, **kwargs):
        return main if provider_type == ProviderType.CHAT_COMPLETION else None

    monkeypatch.setattr(bot.provider_manager, "get_provider_by_id", get_provider)
    monkeypatch.setattr(bot.provider_manager, "get_using_provider_async", using_provider)
    monkeypatch.setattr(bot.provider_manager, "curr_provider_inst", main)
    bot.provider_manager.provider_insts.append(main)

    async def current_provider(umo):
        return "main"

    monkeypatch.setattr(bot.star_context, "get_current_chat_provider_id", current_provider)

    plugin = bot.star_context.get_registered_star(NAME).star_cls
    dispatch = asyncio.create_task(bot.event_bus.dispatch())

    async def send(text, *, sender="alice", group="", wait=True, expected=None, timeout=5):
        message_type = MessageType.GROUP_MESSAGE if group else MessageType.FRIEND_MESSAGE
        session = MessageSession("capture", message_type, group or sender)
        event = CronMessageEvent(context=bot.star_context, session=session, message=text, sender_name=sender, message_type=message_type)
        event.platform_meta = adapter.meta()
        event.message_obj.sender.user_id = sender
        event.message_obj.group_id = group
        before = len(adapter.out)
        adapter.commit_event(event)
        if not wait:
            return event

        def output():
            return next((body for dest, body in adapter.out[before:] if dest == str(session) and (expected is None or expected in body)), "")

        return await until(output, timeout)

    async def launch(name, delay, **scope):
        reply = await send(f"/launch {name} {delay}", expected="accepted ", **scope)
        match = re.search(ID, reply)
        assert match is not None
        return match[0]

    try:
        # A regular member's /stop must not stop another group member's job.
        reset_id = await launch("reset", 30, sender="bob", group="group-1")
        await until(lambda: "reset" in worker.started)
        await send("/stop", sender="carol", group="group-1", expected="running tasks")
        assert "reset" not in worker.ended
        assert "context has been cleared" in await send("/reset", group="group-1", expected="context has been cleared")
        await until(lambda: "reset" in worker.ended)
        assert not any(reset_id in body and "子代理任务" in body for _, body in adapter.out)

        # The dashboard's disable path reloads with enable=False. Even if the
        # same platform ID returns, its new instance must not receive old work.
        offline_id = await launch("offline", 30, group="group-1")
        await until(lambda: "offline" in worker.started)
        previous = adapter
        await bot.platform_manager.reload({"id": "capture", "enable": False})
        assert bot.star_context.get_platform_inst("capture") is None
        adapter = CapturePlatform(bot.event_queue)
        bot.platform_manager.platform_insts.append(adapter)
        bot.platform_manager._inst_map["capture"] = {"inst": adapter, "client_id": adapter.client_self_id}
        await until(lambda: "offline" in worker.ended)
        assert not any(offline_id in body and "子代理任务" in body for _, body in [*previous.out, *adapter.out])

        # A direct foreground timing control on the unmodified synchronous path.
        plugin.config["handoff_mode"] = "sync"
        blocked = await send("/launch control 0.4", wait=False)
        await until(lambda: "control" in worker.started)
        follow_up = await send("/round 0", wait=False)
        await asyncio.sleep(0.10)
        assert not any("reply round 0" in body for _, body in adapter.out)
        await until(lambda: any("reply round 0" in body for _, body in adapter.out))
        assert "control" in worker.ended
        assert blocked is not follow_up
        plugin.config["handoff_mode"] = "async"

        long_id = await launch("long", 61)
        short_id = await launch("short", 0.6)
        await until(lambda: "long" in worker.started and "short" in worker.started)
        for turn in range(1, 4):
            assert await send(f"/round {turn}", expected=f"reply round {turn}") == f"reply round {turn}"
            assert "long" not in worker.ended
        status = await send(f"/sar_status {long_id}", expected=long_id)
        assert "运行中" in status and "sar_fixture_wait(运行中)" in status
        assert long_id in await send("/sar_tasks", expected=long_id)
        await until(lambda: any(short_id in text and "private-result-short" in text for _, text in adapter.out))
        assert "private-result-short" in await send(f"/read {short_id}", expected="tool:")
        assert "未找到此任务" in await send(f"/read {short_id}", sender="bob", expected="tool:")
        umo = str(MessageSession("capture", MessageType.FRIEND_MESSAGE, "alice"))
        conv_mgr = bot.star_context.conversation_manager
        original_conv = await conv_mgr.get_curr_conversation_id(umo)
        assert original_conv
        old_id = await launch("old", 30)
        await until(lambda: "old" in worker.started)
        assert await conv_mgr.new_conversation(umo) != original_conv
        assert "未找到此任务" in await send(f"/read {short_id}", expected="tool:")
        assert "已请求停止" in await send(f"/sar_cancel {old_id}", expected="已请求停止")
        await until(lambda: "old" in worker.ended)
        assert "long" not in worker.ended
        await conv_mgr.switch_conversation(umo, original_conv)

        group_id = await launch("group", 0.2, group="group-1")
        await until(lambda: any(group_id in text and "已完成" in text for _, text in adapter.out))
        assert not any("private-result-group" in text for _, text in adapter.out)
        assert "不回填结果正文" in await send(f"/read {group_id}", group="group-1", expected="tool:")
        assert "未找到此任务" in await send(f"/sar_status {group_id}", group="group-1", sender="bob", expected="未找到")
        assert "未找到此任务" in await send(f"/sar_status {group_id}", group="group-2", expected="未找到")

        cancel_id = await launch("cancel", 30)
        await until(lambda: "cancel" in worker.started)
        assert "已请求停止" in await send(f"/sar_cancel {cancel_id}", expected="已请求停止")
        await until(lambda: "cancel" in worker.ended)
        await until(lambda: any(cancel_id in body and "已取消" in body for _, body in adapter.out))
        assert "long" not in worker.ended

        plugin.config["background_timeout_seconds"] = 1
        timed_id = await launch("timed", 30)
        plugin.config["background_timeout_seconds"] = 30
        fail_id = await launch("fail", 0)
        await until(lambda: any(timed_id in body and "已超时" in body for _, body in adapter.out))
        await until(lambda: any(fail_id in body and "失败" in body for _, body in adapter.out), timeout=20)
        assert not any("synthetic provider failure" in body for _, body in adapter.out)
        assert await send("/round 4", expected="reply round 4") == "reply round 4"
        plugin.config["background_timeout_seconds"] = 900

        await until(lambda: any(long_id in body and "private-result-long" in body for _, body in adapter.out), timeout=65)
        duration = worker.ended["long"] - worker.started["long"]
        assert duration >= 60
        assert "sar_fixture_wait(已完成)" in await send(f"/sar_status {long_id}", expected=long_id)
        assert "private-result-long" in await send(f"/read {long_id}", expected="tool:")

        # Empty-reply repair: default off keeps 0.2.0 silent behaviour.
        assert not plugin.config.get("empty_reply_repair")
        before = len(adapter.out)
        await send("/launch mute 0.2", wait=False)
        await until(lambda: any("private-result-mute" in body for _, body in adapter.out), timeout=8)
        turn = [body for _, body in adapter.out[before:]]
        assert turn and all("repaired-ack" not in body for body in turn)
        assert len([body for body in turn if "子代理任务" in body]) == 1

        # Enabled: a silent main-agent turn after delegation is repaired once.
        plugin.config["empty_reply_repair"] = True
        before = len(adapter.out)
        assert "repaired-ack" in await send("/launch quiet 0.2", expected="repaired-ack", timeout=8)
        await until(lambda: any("private-result-quiet" in body for _, body in adapter.out), timeout=8)
        turn = [body for _, body in adapter.out[before:]]
        assert sum("repaired-ack" in body for body in turn) == 1
        # The completion notification is delivered exactly once, with no
        # repair-generated message following it.
        assert sum("子代理任务" in body for body in turn) == 1
        await asyncio.sleep(0.3)
        assert sum("repaired-ack" in body for _, body in adapter.out) == 1

        # A normal immediate acknowledgment is valid output: never overwritten.
        before = len(adapter.out)
        assert "accepted " in await send("/launch ack 0.2", expected="accepted ")
        await until(lambda: any("private-result-ack" in body for _, body in adapter.out), timeout=8)
        turn = [body for _, body in adapter.out[before:]]
        assert sum("repaired-ack" in body for body in turn) == 0
        assert sum("子代理任务" in body for body in turn) == 1

        # A child agent ending empty fails its job; the repair never fires for
        # detached background events, so no extra reply accompanies the notice.
        before = len(adapter.out)
        assert "accepted " in await send("/launch hollow 0.2", expected="accepted ")
        await until(lambda: any("失败" in body for _, body in adapter.out[before:]), timeout=8)
        turn = [body for _, body in adapter.out[before:]]
        assert sum("repaired-ack" in body for body in turn) == 0
        assert sum("子代理任务" in body for body in turn) == 1
        assert sum("repaired-ack" in body for _, body in adapter.out) == 1
        plugin.config["empty_reply_repair"] = False

        # General scope (merged from astrbot_plugin_empty_reply_repair): any
        # main-agent empty reply is repaired, with its own switch.
        assert not plugin.config.get("general_empty_reply_repair")
        plugin.config["general_empty_reply_repair"] = True
        before = len(adapter.out)
        assert "repaired-general" in await send("/plain", expected="repaired-general", timeout=8)
        turn = [body for _, body in adapter.out[before:]]
        assert sum("repaired-general" in body for body in turn) == 1

        # Background switch off, general on: delegation silence is still
        # covered (by the general scope) and repaired exactly once.
        before = len(adapter.out)
        assert "repaired-ack" in await send("/launch solo 0.2", expected="repaired-ack", timeout=8)
        await until(lambda: any("private-result-solo" in body for _, body in adapter.out), timeout=8)
        turn = [body for _, body in adapter.out[before:]]
        assert sum("repaired-ack" in body for body in turn) == 1
        assert sum("repaired-general" in body for body in turn) == 0
        assert sum("子代理任务" in body for body in turn) == 1

        # Repair failure: exactly one model request, one numbered notice,
        # never a retry and never a second message.
        plugin.config["empty_reply_repair"] = True
        calls_before = main.repair_calls
        before = len(adapter.out)
        # flaky stays silent, so its only turn output is the numbered notice.
        await send("/launch flaky 0.2", wait=False)
        await until(lambda: any("编号" in body for _, body in adapter.out[before:]), timeout=8)
        turn = [body for _, body in adapter.out[before:]]
        assert sum("编号" in body for body in turn) == 1
        assert main.repair_calls == calls_before + 1
        await asyncio.sleep(0.3)
        assert sum("编号" in body for _, body in adapter.out) == 1
        assert main.repair_calls == calls_before + 1
        plugin.config["empty_reply_repair"] = False
        plugin.config["general_empty_reply_repair"] = False

        one = await launch("one", 30, group="group-1")
        two = await launch("two", 30, group="group-1")
        await launch("peer", 30, group="group-1", sender="bob")
        await until(lambda: {"one", "two", "peer"}.issubset(worker.started))
        assert "2 个后台任务" in await send("/sar_stop", group="group-1", expected="2 个后台任务")
        await until(lambda: {"one", "two"}.issubset(worker.ended))
        assert "peer" not in worker.ended
        await until(lambda: all(any(task_id in body and "已取消" in body for _, body in adapter.out) for task_id in (one, two)))
        old_book = plugin._runtime.jobs
        success, _ = await bot.plugin_manager.reload(NAME)
        assert success and old_book.closed and "peer" in worker.ended
        plugin = bot.star_context.get_registered_star(NAME).star_cls
        assert await send("/sar_tasks", expected="没有后台") == "没有后台子代理任务。"
        await launch("unload", 30)
        await until(lambda: "unload" in worker.started)
        stubborn_id = await launch("stubborn", 30)
        stubborn = plugin._runtime.jobs._jobs[stubborn_id]
        await until(lambda: "stubborn" in worker.started)
        removal = asyncio.create_task(bot.plugin_manager.uninstall_plugin(NAME))
        try:
            await asyncio.wait_for(worker.stubborn_cancelled.wait(), timeout=2)
            done, _ = await asyncio.wait({removal}, timeout=5)
            assert removal in done and not stubborn.task.done()
            removal.result()
            assert FunctionToolExecutor.__dict__["execute"] is original_execute
            assert await send("/round 5", expected="reply round 5") == "reply round 5"
        finally:
            worker.stubborn_release.set()
            await removal
            await stubborn.task
        assert "unload" in worker.ended
        assert stubborn.state == "cancelled" and not stubborn.result
        assert not any(stubborn_id in body and "子代理任务" in body for _, body in adapter.out)
        assert not any(t.get_name().startswith("sar:") for t in asyncio.all_tasks())
        assert not active_event_registry._background_tasks
        # The reply can reach the adapter before the foreground runner exits.
        # Check the detached callbacks, not the in-flight /round 5 callback.
        assert not any(not event.message_str for event in active_event_registry._agent_stop_callbacks)
        print(f"4.29.4: child tool ran {duration:.2f}s; 3 independent foreground turns completed before it finished")
        print("4.29.4: reset, adapter replacement, cross-conversation cancel and bounded uninstall checks passed")
    finally:
        dispatch.cancel()
        await asyncio.gather(dispatch, return_exceptions=True)
        await bot.stop()


def test_real_429_pipeline(monkeypatch):
    asyncio.run(scenario(monkeypatch))
