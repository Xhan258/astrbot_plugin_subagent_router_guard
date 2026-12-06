"""主代理空回复补生成（通用 + 转交子任务两种范围，共用一套补生成机制）。

两种独立开关：
- ``general_empty_reply_repair``：通用范围，主代理任何空回复都补生成一次
  （原 astrbot_plugin_empty_reply_repair 的全部有效功能）；
- ``empty_reply_repair``：转交子任务范围，仅本轮已通过本插件提交后台子代理任务、
  主代理结束却没有任何可见输出时补生成（沿用 0.3.0 的语义与生产配置）。

两种范围共用同一套判定、补生成与写回逻辑，任一空回复至多补生成一次、
至多一次模型请求，不会重复处理。

触发条件（全部满足才补生成一次）：
1. 对应范围的开关开启（均默认关闭）；
2. 主代理以 role=assistant 正常结束，且没有任何用户可见输出
   （completion_text 为空、结果链无非 Plain 媒体组件）；
3. 本轮没有通过 send_message_to_user 等途径发送过内容；
4. 用户未取消/中止，本事件未补救过；
5. 转交子任务范围还要求：本轮运行确实接受了后台委派（run_context 身份标记一致）。

委派时的即时应答（BACKGROUND_TASK_ACCEPTED 及其后续模型回复）算作有效输出，
不触发补生成。后台子代理自身的运行事件（分离事件）永不触发补生成，
避免在完成通知之外重复发送。

补生成使用 Context.llm_generate（不携带任何工具，不会重复执行任何任务），
每个消息事件最多一次，失败即写入唯一编号的失败提示，绝不自动重试。
补生成不把后台任务结果重新注入会话——任务结果仍只经完成通知或 sar_task_result 交付。

判定逻辑（decide/visible_output/is_background_turn/repair_timeout）无 AstrBot 依赖，
可离线单测。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any

try:  # 运行期从 astrbot.api 获取日志器（插件市场规范）
    from astrbot.api import logger
except Exception:  # 离线单测
    import logging

    logger = logging.getLogger("astrbot_plugin_subagent_router_guard.empty_reply")

# 本轮已补救标志（event 级，防止重复触发）
REPAIR_FLAG_EXTRA = "_sar_empty_reply_repair_attempted"
# send_message_to_user 发送到当前会话时写入的 extra（框架既定约定）
SENT_TEXTS_EXTRA = "_send_message_to_user_current_session_plain_texts"
# 本轮提交了后台委派的运行上下文（run_context 身份标记）与受理标记
BG_RUN_EXTRA = "_sar_background_run"
BG_ACCEPTED_EXTRA = "_sar_background_accepted"
# 后台子代理使用的分离事件标记（其 on_agent_done 不得触发补生成）
DETACHED_EVENT_EXTRA = "_sar_detached_child"

DEFAULT_TIMEOUT = 120
TIMEOUT_MIN = 10
TIMEOUT_MAX = 300

GENERAL_REPAIR_PROMPT = (
    "上一轮结束时没有向用户输出任何可见内容。"
    "请根据上面的对话记录和已经完成的任务结果，"
    "直接面向用户输出一条完整、简洁的最终回复：说明任务结果、结论或当前状态。"
    "不要调用任何工具，不要重复执行任何任务，不要解释这条消息的由来，直接输出回复正文。"
)

BACKGROUND_REPAIR_PROMPT = (
    "本轮已经把任务提交给子代理在后台执行，但你在结束前没有向用户输出任何可见内容。"
    "请根据上面的对话记录，直接面向用户输出一条简短的最终回复，"
    "告知用户任务已受理以及当前状态。"
    "不要调用任何工具，不要等待任务结果，不要解释这条消息的由来，直接输出回复正文。"
)


def _has_visible_text(message: Any) -> bool:
    """消息中是否存在用户可见文本（TextPart / str）。"""
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return bool(content.strip())
    if not content:
        return False
    for part in content:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text.strip():
            return True
    return False


def _is_plain(component: Any) -> bool:
    try:
        from astrbot.core.message.components import Plain

        if isinstance(component, Plain):
            return True
    except Exception:
        pass
    # 离线单测的替身组件走类型字段判定。
    return getattr(component, "type", None) == "plain"


def visible_output(llm_response: Any) -> str:
    """llm_response 已含用户可见输出时返回跳过原因，否则返回空串。"""
    text = (getattr(llm_response, "completion_text", "") or "").strip()
    if text:
        return "has_output"
    chain = getattr(llm_response, "result_chain", None)
    for comp in getattr(chain, "chain", []) or []:
        if not _is_plain(comp):
            return "has_media"
    return ""


def is_background_turn(event: Any, run_context: Any) -> bool:
    """本轮运行是否接受了后台委派（转交子任务范围的空回复）。"""
    return bool(event.get_extra(BG_ACCEPTED_EXTRA)) and (
        event.get_extra(BG_RUN_EXTRA) is run_context
    )


def _already_delivered(event: Any) -> bool:
    if getattr(event, "_has_send_oper", False):
        return True
    try:
        sent = event.get_extra(SENT_TEXTS_EXTRA)
    except Exception:
        sent = None
    return bool(sent)


def _aborted(event: Any) -> bool:
    try:
        if event.is_stopped():
            return True
        return bool(
            event.get_extra("agent_stop_requested")
            or event.get_extra("agent_user_aborted")
        )
    except Exception:
        return False


def repair_timeout(config: Mapping[str, Any]) -> int:
    """补生成超时（秒），两种范围共用；越界自动收敛到 10–300。"""
    try:
        raw = config.get("empty_reply_repair_timeout", DEFAULT_TIMEOUT)
        timeout = int(raw if raw else DEFAULT_TIMEOUT)
    except (TypeError, ValueError):
        timeout = DEFAULT_TIMEOUT
    return max(TIMEOUT_MIN, min(timeout, TIMEOUT_MAX))


def decide(
    config: Mapping[str, Any], event: Any, run_context: Any, llm_response: Any
) -> str:
    """返回空串表示应当补生成；否则返回跳过原因（供日志与单测使用）。"""
    general = bool(config.get("general_empty_reply_repair", False))
    background = bool(config.get("empty_reply_repair", False))
    if not (general or background):
        return "disabled"
    if llm_response is None:
        return "no_response"
    if getattr(llm_response, "role", "") != "assistant":
        return "not_assistant"
    if getattr(llm_response, "tools_call_name", None):
        return "pending_tools"
    if event.get_extra(REPAIR_FLAG_EXTRA):
        return "already_repaired"
    if _aborted(event):
        return "aborted"
    if event.get_extra(DETACHED_EVENT_EXTRA):
        return "detached_child"
    if is_background_turn(event, run_context):
        # 转交子任务场景：任一范围开启即覆盖，仍只补生成一次。
        pass
    elif general:
        # 通用范围覆盖非委派场景的主代理空回复。
        pass
    elif event.get_extra(BG_ACCEPTED_EXTRA):
        return "run_mismatch"
    else:
        return "no_background_accept"
    if (reason := visible_output(llm_response)) != "":
        return reason
    if _already_delivered(event):
        return "already_delivered"
    return ""


class EmptyReplyRepair:
    """on_agent_done 钩子入口；异常一律吞掉，不影响主管道。"""

    def __init__(self, config_getter: Callable[[], Mapping[str, Any]]) -> None:
        self._config_getter = config_getter

    async def handle(self, event: Any, run_context: Any, llm_response: Any) -> None:
        try:
            reason = decide(self._config_getter(), event, run_context, llm_response)
            if reason != "":
                if reason not in ("disabled", "no_response", "not_assistant"):
                    logger.debug("[SubAgentRouterGuard] empty-reply repair skipped: %s", reason)
                return
            # 先置位：补生成过程中（含失败兜底）绝不二次进入，失败也不重试。
            event.set_extra(REPAIR_FLAG_EXTRA, True)
            await self._repair(event, run_context, llm_response)
        except Exception:
            logger.exception("[SubAgentRouterGuard] empty-reply repair failed (ignored)")

    # ===================== 补生成 =====================

    @staticmethod
    def _build_contexts(run_context: Any) -> list:
        messages = list(getattr(run_context, "messages", None) or [])
        if messages:
            last = messages[-1]
            if getattr(last, "role", "") == "assistant" and not _has_visible_text(last):
                messages = messages[:-1]
        return messages

    @staticmethod
    def _sync_history(run_context: Any, text: str) -> bool:
        """把补生成正文追加到本轮末尾的空 assistant 消息，历史与实际回复保持一致。"""
        try:
            from astrbot.core.agent.message import TextPart
        except Exception:
            logger.debug("[SubAgentRouterGuard] 历史同步跳过：TextPart 不可用")
            return False
        messages = getattr(run_context, "messages", None)
        if not messages:
            return False
        last = messages[-1]
        if getattr(last, "role", "") != "assistant":
            logger.warning("[SubAgentRouterGuard] 历史同步跳过：末尾消息不是 assistant")
            return False
        if _has_visible_text(last):
            logger.warning("[SubAgentRouterGuard] 历史同步跳过：末尾 assistant 已有可见文本")
            return False
        try:
            content = last.content
            if content is None:
                last.content = [TextPart(text=text)]
            elif isinstance(content, list):
                content.append(TextPart(text=text))
            else:
                logger.warning("[SubAgentRouterGuard] 历史同步跳过：无法识别的 content 类型")
                return False
            return True
        except Exception:
            logger.exception("[SubAgentRouterGuard] 历史同步失败（不影响本次回复发送）")
            return False

    @staticmethod
    def _failure_text(background: bool) -> str:
        # 每次带唯一编号，避免被重复消息拦截吞掉；失败不重试，仅提示。
        ref = uuid.uuid4().hex[:6]
        if background:
            return (
                f"任务已受理，但本轮自动补充的确认消息生成失败（编号 {ref}）。"
                "结果仍会正常通知，也可用 /sar_tasks 查询。"
            )
        return (
            f"任务已结束，但模型未返回有效内容（编号 {ref}）。"
            "可回复「重试」让我重新处理。"
        )

    async def _repair(
        self, event: Any, run_context: Any, llm_response: Any
    ) -> None:
        background = is_background_turn(event, run_context)
        agent_ctx = getattr(run_context, "context", None)
        star_ctx = getattr(agent_ctx, "context", None)
        if star_ctx is None:
            logger.error("[SubAgentRouterGuard] 无法获取 Context，改发失败提示")
            self._deliver_failure(llm_response, run_context, background)
            return

        contexts = self._build_contexts(run_context)
        timeout = repair_timeout(self._config_getter())
        prompt = BACKGROUND_REPAIR_PROMPT if background else GENERAL_REPAIR_PROMPT
        umo = event.unified_msg_origin
        logger.info(
            "[SubAgentRouterGuard] 主代理空回复（%s），补生成一次回复"
            "（上下文 %d 条消息，超时 %ds）",
            "本轮已委派后台任务" if background else "通用范围",
            len(contexts),
            timeout,
        )

        t0 = time.time()
        try:
            provider_id = await star_ctx.get_current_chat_provider_id(umo)
            resp = await asyncio.wait_for(
                star_ctx.llm_generate(
                    chat_provider_id=provider_id,
                    prompt=prompt,
                    contexts=contexts,
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("[SubAgentRouterGuard] 补生成超时（%ds），改发失败提示", timeout)
            self._deliver_failure(llm_response, run_context, background)
            return
        except Exception as exc:
            logger.warning(
                "[SubAgentRouterGuard] 补生成失败（%s），改发失败提示", type(exc).__name__
            )
            self._deliver_failure(llm_response, run_context, background)
            return

        text = ((getattr(resp, "completion_text", "") or "") if resp else "").strip()
        if not text or getattr(resp, "role", "") == "err":
            logger.warning("[SubAgentRouterGuard] 补生成返回空正文或错误响应，改发失败提示")
            self._deliver_failure(llm_response, run_context, background)
            return

        # 写回 llm_response，经由 AstrBot 原有消息管道发送（插件自身不调用 event.send）
        llm_response.completion_text = text
        synced = self._sync_history(run_context, text)
        logger.info(
            "[SubAgentRouterGuard] 补生成成功：耗时 %.1fs，正文 %d 字，历史同步 %s",
            time.time() - t0,
            len(text),
            "成功" if synced else "跳过",
        )

    def _deliver_failure(
        self, llm_response: Any, run_context: Any, background: bool
    ) -> None:
        text = self._failure_text(background)
        try:
            llm_response.completion_text = text
            self._sync_history(run_context, text)
        except Exception:
            logger.exception("[SubAgentRouterGuard] 失败提示写入异常")
