"""Unit tests for the merged empty-reply repair (general + background scopes).

判定与执行逻辑均不依赖 AstrBot 可导入（真实 TextPart/Plain 在隔离容器中参与校验，
离线环境自动降级），可直接 pytest 运行。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from empty_reply import (  # noqa: E402
    BACKGROUND_REPAIR_PROMPT,
    BG_ACCEPTED_EXTRA,
    BG_RUN_EXTRA,
    DEFAULT_TIMEOUT,
    DETACHED_EVENT_EXTRA,
    GENERAL_REPAIR_PROMPT,
    REPAIR_FLAG_EXTRA,
    EmptyReplyRepair,
    decide,
    is_background_turn,
    repair_timeout,
    visible_output,
)

# 两种范围都开启（0.4.0 生产等价配置）
ON = {"empty_reply_repair": True, "general_empty_reply_repair": True}
BG_ONLY = {"empty_reply_repair": True}
GENERAL_ONLY = {"general_empty_reply_repair": True}


class FakeEvent:
    _has_send_oper = False

    def __init__(self, **extras):
        self.extras = dict(extras)
        self.stopped = False
        self.unified_msg_origin = "test:dm:1"

    def get_extra(self, key):
        return self.extras.get(key)

    def set_extra(self, key, value):
        self.extras[key] = value

    def is_stopped(self):
        return self.stopped


class FakeComponent:
    def __init__(self, kind="plain", text=""):
        self.type = kind
        self.text = text


class FakeChain:
    def __init__(self, chain):
        self.chain = chain


class FakeResponse:
    def __init__(self, role="assistant", text="", chain=None, tools=None):
        self.role = role
        self.completion_text = text
        self.result_chain = FakeChain(chain) if chain is not None else None
        self.tools_call_name = tools or []


class FakeStarContext:
    """捕获 llm_generate 调用次数与 prompt 的替身（含成功/失败模式）。"""

    def __init__(self, reply_text="generated-reply", role="assistant"):
        self.calls = []
        self.reply_text = reply_text
        self.role = role

    async def get_current_chat_provider_id(self, umo):
        return "main"

    async def llm_generate(self, *, chat_provider_id, prompt, contexts):
        self.calls.append({"provider": chat_provider_id, "prompt": prompt, "contexts": contexts})
        return FakeResponse(role=self.role, text=self.reply_text)


class FakeRun:
    def __init__(self, star_ctx=None):
        self.messages = []
        self.context = SimpleNamespace(context=star_ctx) if star_ctx is not None else None


def background_event(run, **extras):
    return FakeEvent(
        **{BG_ACCEPTED_EXTRA: True, BG_RUN_EXTRA: run, **extras}
    )


# ===================== 判定范围 =====================

def test_disabled_skips():
    run = FakeRun()
    assert decide({}, background_event(run), run, FakeResponse(text="")) == "disabled"
    assert decide({}, FakeEvent(), run, FakeResponse(text="")) == "disabled"


def test_general_scope_covers_plain_empty_reply():
    run = FakeRun()
    assert decide(GENERAL_ONLY, FakeEvent(), run, FakeResponse(text="")) == ""
    assert decide(ON, FakeEvent(), run, FakeResponse(text="")) == ""


def test_background_scope_requires_delegation():
    run = FakeRun()
    assert decide(BG_ONLY, FakeEvent(), run, FakeResponse(text="")) == "no_background_accept"


def test_general_scope_covers_mismatched_background_run():
    run, other = FakeRun(), FakeRun()
    event = background_event(run)
    assert decide(GENERAL_ONLY, event, other, FakeResponse(text="")) == ""


def test_background_scope_requires_same_run():
    run, other = FakeRun(), FakeRun()
    event = background_event(run)
    assert decide(BG_ONLY, event, other, FakeResponse(text="")) == "run_mismatch"


def test_either_scope_covers_delegation_turn_once():
    run = FakeRun()
    assert decide(BG_ONLY, background_event(run), run, FakeResponse(text="")) == ""
    assert decide(GENERAL_ONLY, background_event(run), run, FakeResponse(text="")) == ""
    assert decide(ON, background_event(run), run, FakeResponse(text="")) == ""


def test_is_background_turn_identity():
    run, other = FakeRun(), FakeRun()
    assert is_background_turn(background_event(run), run) is True
    assert is_background_turn(background_event(run), other) is False
    assert is_background_turn(FakeEvent(), run) is False


def test_no_response_or_wrong_role_or_pending_tools():
    run = FakeRun()
    event = background_event(run)
    assert decide(ON, event, run, None) == "no_response"
    assert decide(ON, event, run, FakeResponse(role="err")) == "not_assistant"
    assert decide(ON, event, run, FakeResponse(tools=["t"])) == "pending_tools"


def test_already_repaired_once_per_event():
    run = FakeRun()
    event = background_event(run)
    event.set_extra(REPAIR_FLAG_EXTRA, True)
    assert decide(ON, event, run, FakeResponse(text="")) == "already_repaired"


def test_abort_paths_skip():
    run = FakeRun()
    for extras in ({}, {"agent_stop_requested": True}, {"agent_user_aborted": True}):
        event = background_event(run, **extras)
        if not extras:
            event.stopped = True
        assert decide(ON, event, run, FakeResponse(text="")) == "aborted"


def test_detached_child_never_repairs():
    run = FakeRun()
    event = background_event(run, **{DETACHED_EVENT_EXTRA: True})
    assert decide(ON, event, run, FakeResponse(text="")) == "detached_child"


def test_any_visible_output_is_never_overwritten():
    run = FakeRun()
    event = background_event(run)
    assert decide(ON, event, run, FakeResponse(text="已受理")) == "has_output"
    # 委派即时应答（BACKGROUND_TASK_ACCEPTED 回执）也算有效回复
    assert (
        decide(ON, event, run, FakeResponse(text="BACKGROUND_TASK_ACCEPTED task_id=1"))
        == "has_output"
    )
    media = FakeResponse(text="", chain=[FakeComponent("image")])
    assert decide(ON, event, run, media) == "has_media"


def test_plain_only_empty_chain_is_still_empty():
    run = FakeRun()
    event = background_event(run)
    empty_plain = FakeResponse(text="", chain=[FakeComponent("plain", text="  ")])
    assert decide(ON, event, run, empty_plain) == ""
    assert visible_output(empty_plain) == ""


def test_already_delivered_skip():
    run = FakeRun()
    event = background_event(run)
    event.extras["_send_message_to_user_current_session_plain_texts"] = ["hi"]
    assert decide(ON, event, run, FakeResponse(text="")) == "already_delivered"
    delivered = background_event(run)
    delivered._has_send_oper = True
    assert decide(ON, delivered, run, FakeResponse(text="")) == "already_delivered"


# ===================== 超时配置 =====================

def test_repair_timeout_config():
    assert repair_timeout({}) == DEFAULT_TIMEOUT
    assert repair_timeout({"empty_reply_repair_timeout": 30}) == 30
    assert repair_timeout({"empty_reply_repair_timeout": 5}) == 10
    assert repair_timeout({"empty_reply_repair_timeout": 9999}) == 300
    assert repair_timeout({"empty_reply_repair_timeout": "abc"}) == DEFAULT_TIMEOUT
    assert repair_timeout({"empty_reply_repair_timeout": None}) == DEFAULT_TIMEOUT


# ===================== 执行：单次补生成、失败不重试 =====================

def test_general_prompt_and_single_model_request():
    star_ctx = FakeStarContext()
    run = FakeRun(star_ctx)
    event = FakeEvent()
    resp = FakeResponse(text="")
    repair = EmptyReplyRepair(lambda: dict(GENERAL_ONLY))
    asyncio.run(repair.handle(event, run, resp))
    assert resp.completion_text == "generated-reply"
    assert len(star_ctx.calls) == 1
    assert star_ctx.calls[0]["prompt"] == GENERAL_REPAIR_PROMPT


def test_background_prompt_selected_for_delegation_turn():
    star_ctx = FakeStarContext()
    run = FakeRun(star_ctx)
    event = background_event(run)
    resp = FakeResponse(text="")
    repair = EmptyReplyRepair(lambda: dict(BG_ONLY))
    asyncio.run(repair.handle(event, run, resp))
    assert resp.completion_text == "generated-reply"
    assert len(star_ctx.calls) == 1
    assert star_ctx.calls[0]["prompt"] == BACKGROUND_REPAIR_PROMPT


def test_both_scopes_on_delegation_turn_still_one_request():
    star_ctx = FakeStarContext()
    run = FakeRun(star_ctx)
    event = background_event(run)
    resp = FakeResponse(text="")
    repair = EmptyReplyRepair(lambda: dict(ON))
    asyncio.run(repair.handle(event, run, resp))
    assert len(star_ctx.calls) == 1
    assert resp.completion_text == "generated-reply"


def test_failure_no_retry_and_failure_notice():
    star_ctx = FakeStarContext(reply_text="", role="err")
    run = FakeRun(star_ctx)
    event = background_event(run)
    resp = FakeResponse(text="")
    repair = EmptyReplyRepair(lambda: dict(ON))
    asyncio.run(repair.handle(event, run, resp))
    assert len(star_ctx.calls) == 1  # 失败只请求一次，绝不自动重试
    assert "编号" in resp.completion_text
    # 同一事件再次进入（如同钩子重复派发）也不再请求模型
    asyncio.run(repair.handle(event, run, resp))
    assert len(star_ctx.calls) == 1
    assert event.get_extra(REPAIR_FLAG_EXTRA) is True


def test_failure_text_variants():
    background = EmptyReplyRepair._failure_text(True)
    general = EmptyReplyRepair._failure_text(False)
    assert "任务已受理" in background and "编号" in background and "/sar_tasks" in background
    assert "任务已结束" in general and "编号" in general and "重试" in general
    assert background != general


def test_no_context_writes_failure_without_model_request():
    run = FakeRun(star_ctx=None)
    event = background_event(run)
    resp = FakeResponse(text="")
    repair = EmptyReplyRepair(lambda: dict(ON))
    asyncio.run(repair.handle(event, run, resp))
    assert "编号" in resp.completion_text


def test_handle_disabled_touches_nothing():
    star_ctx = FakeStarContext()
    run = FakeRun(star_ctx)
    event = background_event(run)
    resp = FakeResponse(text="")
    repair = EmptyReplyRepair(lambda: {})
    asyncio.run(repair.handle(event, run, resp))
    assert resp.completion_text == ""
    assert star_ctx.calls == []
    assert event.get_extra(REPAIR_FLAG_EXTRA) is None
