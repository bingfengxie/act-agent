"""Graph nodes: route -> collect -> compact -> agent -> (tools -> compact -> agent)*"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import interrupt

from act_agent.auth.rbac import classify_tool, is_write_action, required_scope
from act_agent.graph.collect import extract_draft
from act_agent.graph.context import RunContext, get_ctx
from act_agent.graph.hitl import parse_confirmation
from act_agent.graph.normalize import normalize_tool_args
from act_agent.graph.preview import render_preview
from act_agent.graph.prompts import build_system_prompt
from act_agent.tracing import annotate_current_run, traced_tool

logger = logging.getLogger(__name__)

MAX_TOOL_OUTPUT_CHARS = 12_000


# --------------------------------------------------------------------------- #
# compact: 破坏性压缩（摘要 + 从 state 删除已摘要的前缀）
# --------------------------------------------------------------------------- #
async def compact_node(state: dict, config: RunnableConfig) -> dict:
    """把更早的消息折进摘要后从 state 中真正删除，保证 ``messages`` 有界。

    放在 collect 之后、agent 之前，并挂在 tools 之后，确保每一次模型调用前
    都结算一次：轮内新增的工具结果会立刻计入预算、旧轮次按需压缩；当前轮
    自身超窗则由 ``agent_node`` 里的 ``fit_view`` 兜底。HITL resume 同样覆盖。
    """
    ctx = get_ctx(config)
    messages = list(state.get("messages", []))
    summary, split = await ctx.compressor.compact(messages, state.get("summary", ""))
    if split <= 0:
        return {}

    tail = messages[split:]
    task_state = dict(state.get("task_state") or {})
    processed = int(task_state.get("collected_upto", 0) or 0)
    if processed:
        # collected_upto 是 messages 的下标：前缀被删后必须同步回退，
        # 否则 collect 会误以为本轮用户消息已经抽取过。
        task_state["collected_upto"] = max(0, processed - split)

    logger.info("compacted %d messages, kept %d", split, len(tail))
    return {
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *tail],
        "summary": summary,
        "task_state": task_state,
    }


# --------------------------------------------------------------------------- #
# route: pick the skill for this turn
# --------------------------------------------------------------------------- #
async def route_node(state: dict, config: RunnableConfig) -> dict:
    ctx = get_ctx(config)
    message = _last_human_text(state.get("messages", []))
    current_skill = state.get("skill")
    task_state = dict(state.get("task_state") or {})

    annotate_current_run(route_input=message[:500])
    decision = await ctx.router.route(message, current_skill=current_skill)
    skill = decision.skill or current_skill

    # 真正切换任务时才清空草稿；同任务续问/确认必须保留
    switched = decision.skill and decision.skill != current_skill
    if switched and decision.reason != "continuation":
        task_state = {"skill": decision.skill, "stage": "collecting", "draft": {},
                      "missing": [], "corrections": [], "activity_ids": []}
    if skill:
        task_state.setdefault("skill", skill)

    logger.info("route: skill=%s current=%s reason=%s", skill, current_skill, decision.reason)
    annotate_current_run(
        route_skill=skill,
        route_previous_skill=current_skill,
        route_reason=decision.reason,
        route_confidence=decision.confidence,
        route_switched=bool(switched),
    )
    return {"skill": skill, "task_state": task_state}


# --------------------------------------------------------------------------- #
# collect: 把用户口述固化进 task_state.draft（压缩历史也不丢「已记录」）
# --------------------------------------------------------------------------- #
async def collect_node(state: dict, config: RunnableConfig) -> dict:
    ctx = get_ctx(config)
    messages = state.get("messages", [])
    task_state = dict(state.get("task_state") or {})
    processed = int(task_state.get("collected_upto", 0) or 0)
    if len(messages) <= processed:
        return {}

    task_state["collected_upto"] = len(messages)

    # 上一个任务已经成功完成 → 新一轮从空草稿开始，避免旧字段串到新活动
    if task_state.get("stage") == "completed":
        task_state.update(
            stage="collecting", draft={}, missing=[], corrections=[], activity_ids=[]
        )

    # 取「上次抽取之后」的全部用户消息：正常情况下只有本轮这一条；
    # 首次升级（collected_upto 缺失）时会顺带回填历史对话里已给过的参数。
    message = _human_texts_since(messages, processed)
    # 确认/取消不是新参数，不触发抽取
    if not message or parse_confirmation(message).verdict in {"confirm", "cancel"}:
        annotate_current_run(
            collect_skill=state.get("skill") or task_state.get("skill"),
            collect_skipped=True,
            collect_skip_reason="没有新的参数或本轮是确认/取消回复",
            stage=task_state.get("stage"),
            missing_fields=task_state.get("missing", []),
        )
        return {"task_state": task_state}

    update = await extract_draft(
        ctx.llm,
        skill=state.get("skill") or task_state.get("skill"),
        task_state=task_state,
        message=message,
    )
    if update is not None:
        task_state.update(update)
    annotate_current_run(
        collect_skill=state.get("skill") or task_state.get("skill"),
        collect_skipped=update is None,
        collected_fields=sorted((update or {}).get("draft", {})),
        missing_fields=(update or {}).get("missing", task_state.get("missing", [])),
        corrections=(update or {}).get("corrections", task_state.get("corrections", [])),
        stage=(update or {}).get("stage", task_state.get("stage")),
    )
    return {"task_state": task_state}


# --------------------------------------------------------------------------- #
# agent: one LLM call with tools bound
# --------------------------------------------------------------------------- #
async def agent_node(state: dict, config: RunnableConfig) -> dict:
    ctx = get_ctx(config)
    skill = ctx.registry.get(state.get("skill"))
    system_prompt = build_system_prompt(
        skill=skill,
        tools=ctx.tools,
        task_state=state.get("task_state") or {},
        summary=state.get("summary", ""),
        principal=ctx.principal,
    )
    # 压缩是破坏性的：state.messages 已经是有界尾巴；fit_view 只兜底
    # “当前轮自身就超窗”（多个超大并行工具结果）的极端情况。
    history = ctx.compressor.fit_view(list(state.get("messages", [])))
    task_state = state.get("task_state") or {}
    annotate_current_run(
        skill=state.get("skill"),
        model=ctx.settings.llm_model,
        tool_count=len(ctx.tools),
        available_tools=[t.name for t in ctx.tools],
        history_messages=len(history),
        stage=task_state.get("stage"),
        missing_fields=task_state.get("missing", []),
    )

    model = ctx.llm.bind_tools(ctx.tools) if ctx.tools else ctx.llm
    response = await model.ainvoke([SystemMessage(system_prompt), *history])
    if not isinstance(response, AIMessage):
        response = AIMessage(content=getattr(response, "content", str(response)))
    content = response.content if isinstance(response.content, str) else str(response.content)
    annotate_current_run(
        assistant_text=content,
        selected_tools=[c.get("name") for c in (response.tool_calls or [])],
    )
    return {"messages": [response]}


# --------------------------------------------------------------------------- #
# tools: permission check -> HITL interrupt -> execute -> audit
# --------------------------------------------------------------------------- #
async def tools_node(state: dict, config: RunnableConfig) -> dict:
    ctx = get_ctx(config)
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage) or not last.tool_calls:
        return {}

    task_state = dict(state.get("task_state") or {})
    # 运行时确定性补全（只给日期时：开始 00:00 / 结束 23:59），预览与执行都用补全后的值
    calls = [
        {**call, "args": normalize_tool_args(call["name"], call.get("args") or {})}
        for call in last.tool_calls
    ]
    write_calls = [c for c in calls if is_write_action(classify_tool(c["name"]))]
    annotate_current_run(
        selected_tools=[c["name"] for c in calls],
        write_tools=[c["name"] for c in write_calls],
        tool_args=[{"tool": c["name"], "args": c.get("args") or {}} for c in calls],
        hitl_required=bool(write_calls),
    )

    if write_calls:
        payload = _build_confirmation_payload(write_calls)
        answer = interrupt(payload)
        confirmation = parse_confirmation(str(answer))
        if confirmation.verdict == "ambiguous":
            answer = interrupt(_build_clarify_payload(payload))
            confirmation = parse_confirmation(str(answer))

        annotate_current_run(
            hitl_verdict=confirmation.verdict,
            hitl_reason=confirmation.reason,
            confirm_prompt=payload.get("confirm_prompt"),
            confirmation_answer=str(answer),
        )
        if confirmation.verdict != "confirm":
            await _audit_many(ctx, write_calls, status="cancelled", error=confirmation.reason)
            task_state.update(stage="cancelled", last_result="用户未确认，已取消")
            return {
                "messages": [
                    _tool_message(
                        call,
                        "用户未确认，本次写操作已取消，未写入任何数据。如需要请重新发起。",
                    )
                    for call in calls
                ],
                "task_state": task_state,
            }

    outputs: list[ToolMessage] = []
    for call in calls:
        outputs.append(await _execute_tool(ctx, call, task_state))

    task_state["last_tool"] = calls[-1]["name"]
    return {
        "messages": outputs,
        "task_state": task_state,
    }


@traced_tool
async def _execute_tool(ctx: RunContext, call: dict, task_state: dict) -> ToolMessage:
    name = call["name"]
    args = call.get("args") or {}
    action = classify_tool(name)
    scope = required_scope(action)
    annotate_current_run(tool=name, action=action, required_scope=scope, args=args)

    tool = ctx.tool_map.get(name)
    if tool is None:
        annotate_current_run(status="failed", error="tool not found")
        await _audit(ctx, name, action, args, status="failed", error="tool not found")
        return _tool_message(call, f"错误：工具 {name} 不存在或不可用。")

    if not ctx.principal.has(scope):
        annotate_current_run(status="denied", error=f"missing scope {scope}")
        await _audit(ctx, name, action, args, status="denied",
                     error=f"missing scope {scope}")
        task_state.update(stage="failed", last_result="权限不足")
        return _tool_message(call, f"权限不足：当前角色缺少 {scope}。")

    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            tool.ainvoke(args), timeout=ctx.settings.mcp_tool_timeout_seconds
        )
        text = _stringify(result)[:MAX_TOOL_OUTPUT_CHARS]
        status, error = "success", None
    except TimeoutError:
        text = f"工具 {name} 执行超时（{ctx.settings.mcp_tool_timeout_seconds}s）。"
        status, error = "failed", "timeout"
    except Exception as exc:  # noqa: BLE001 - surface tool errors to the model
        logger.exception("tool %s failed", name)
        text = f"工具 {name} 调用失败：{exc}"
        status, error = "failed", str(exc)[:500]

    duration_ms = int((time.perf_counter() - started) * 1000)
    annotate_current_run(
        status=status,
        duration_ms=duration_ms,
        error=error,
        result=text,
        result_chars=len(text),
    )
    # 全方位审计：读/写/本地工具统一留痕（不再只审计写工具）
    await _audit(ctx, name, action, args, status=status, error=error, duration_ms=duration_ms)
    if is_write_action(action):
        if status == "success":
            task_state.update(stage="completed", last_result=text[:500])
            task_state.setdefault("activity_ids", [])
            task_state["activity_ids"] = _extract_ids(text) or task_state["activity_ids"]
        else:
            task_state.update(stage="failed", last_result=text[:500])

    return _tool_message(call, text)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def should_continue(state: dict) -> str:
    messages = state.get("messages", [])
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "end"


def _last_human_text(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content if isinstance(msg.content, str) else str(msg.content)
    return ""


def _human_texts_since(messages: list, processed: int) -> str:
    """拼接上次草稿抽取之后的新用户消息（用于增量抽取/历史回填）。"""
    parts = []
    for msg in messages[processed:]:
        if isinstance(msg, HumanMessage):
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            if text.strip():
                parts.append(text.strip())
    return "\n\n".join(parts)


def _tool_message(call: dict, content: str) -> ToolMessage:
    return ToolMessage(content=content, name=call["name"], tool_call_id=call["id"])


def _stringify(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = []
        for item in result:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(json.dumps(item, ensure_ascii=False, default=str))
        return "\n".join(parts)
    return json.dumps(result, ensure_ascii=False, default=str)


def _build_confirmation_payload(calls: list[dict]) -> dict:
    previews = [render_preview(c["name"], c.get("args") or {}) for c in calls]
    markdown = "\n\n---\n\n".join(p["markdown"] for p in previews)
    titles = "；".join(p["title"] for p in previews)
    action = classify_tool(calls[0]["name"])
    verb = {"create": "创建", "update": "修改", "delete": "删除"}.get(action, "执行")
    target = previews[0]["args"].get("name") or previews[0]["args"].get("actId") or ""
    prompt = f"确认请回复：确认{verb} {target}".strip()
    return {
        "type": "confirmation",
        "action": action,
        "title": titles,
        "markdown": markdown
        + f"\n\n确认请回复：**确认{verb} {target}**\n回复其他内容将取消本次操作。",
        "confirm_prompt": prompt,
        "tool_calls": [{"name": c["name"], "args": c.get("args") or {}} for c in calls],
    }


def _build_clarify_payload(previous: dict) -> dict:
    # 追问只发简短提示，不重复整张预览卡片（避免同一个确认信息被回显两次）
    return {
        "type": "clarify",
        "title": "需要明确确认",
        "markdown": (
            "⚠️ 上一条回复不够明确，**未执行任何写操作**。\n"
            f"请回复 **{previous['confirm_prompt']}** 或 **取消**。"
        ),
        "confirm_prompt": previous["confirm_prompt"],
        "tool_calls": previous["tool_calls"],
    }


async def _audit(
    ctx: RunContext,
    tool_name: str,
    action: str,
    args: dict,
    *,
    status: str,
    error: str | None = None,
    duration_ms: int = 0,
) -> None:
    """工具审计统一走切面链（读/写/本地、deny/cancel/failed 都覆盖）。"""
    await ctx.middleware.on_tool_call(
        ctx,
        tool_name=tool_name,
        action=action,
        args=args,
        status=status,
        error=error,
        duration_ms=duration_ms,
    )


async def _audit_many(
    ctx: RunContext, calls: list[dict], *, status: str, error: str | None
) -> None:
    for call in calls:
        await _audit(
            ctx, call["name"], classify_tool(call["name"]), call.get("args") or {},
            status=status, error=error,
        )


def _extract_ids(text: str) -> list[str]:
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return []
    ids: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {"id", "actId", "activityId"} and isinstance(value, (str, int)):
                    ids.append(str(value))
                elif isinstance(value, (dict, list)):
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(data)
    return ids[:20]
