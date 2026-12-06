"""Offline unit tests for the empty-reply repair decision logic (no AstrBot)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from empty_reply import (  # noqa: E402
    BG_ACCEPTED_EXTRA,
    BG_RUN_EXTRA,
    DETACHED_EVENT_EXTRA,
    REPAIR_FLAG_EXTRA,
    EmptyReplyRepair,
    decide,
    visible_output,
)

ON = {"empty_reply_repair": True}


class FakeEvent:
    _has_send_oper = False

    def __init__(self, **extras):
        self.extras = dict(extras)
        self.stopped = False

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


class FakeRun:
    def __init__(self):
        self.messages = []
        self.context = None


def background_event(run, **extras):
    return FakeEvent(
        **{BG_ACCEPTED_EXTRA: True, BG_RUN_EXTRA: run, **extras}
    )


def test_disabled_skips():
    run = FakeRun()
    assert decide({}, background_event(run), run, FakeResponse(text="")) == "disabled"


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


def test_requires_background_accept():
    run = FakeRun()
    assert decide(ON, FakeEvent(), run, FakeResponse(text="")) == "no_background_accept"


def test_requires_same_run():
    run, other = FakeRun(), FakeRun()
    event = background_event(run)
    assert decide(ON, event, other, FakeResponse(text="")) == "run_mismatch"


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


def test_full_trigger_condition():
    run = FakeRun()
    assert decide(ON, background_event(run), run, FakeResponse(text="")) == ""


def test_handle_repair_failure_writes_failure_text():
    run = FakeRun()
    event = background_event(run)
    resp = FakeResponse(text="")
    repair = EmptyReplyRepair(lambda: dict(ON))
    asyncio.run(repair.handle(event, run, resp))
    assert "编号" in resp.completion_text
    assert event.get_extra(REPAIR_FLAG_EXTRA) is True


def test_handle_disabled_touches_nothing():
    run = FakeRun()
    event = background_event(run)
    resp = FakeResponse(text="")
    repair = EmptyReplyRepair(lambda: {})
    asyncio.run(repair.handle(event, run, resp))
    assert resp.completion_text == ""
    assert event.get_extra(REPAIR_FLAG_EXTRA) is None
