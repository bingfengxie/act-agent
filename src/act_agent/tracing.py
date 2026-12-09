"""LangSmith tracing over OpenTelemetry (OTLP/HTTP).

LangChain/LangGraph 的每次 run 都由 LangSmith tracer 转成 OTel span，再通过
OTLP/HTTP 上报到 LangSmith。所有开关都来自 :class:`Settings`（.env），本模块只负责
在启动时把它们翻译成 SDK 读取的环境变量，业务代码不直接散落 LANGCHAIN_* / OTEL_*。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

from act_agent.settings import Settings

logger = logging.getLogger(__name__)

_MAX_ATTR_CHARS = 4_000


def configure_tracing(settings: Settings) -> bool:
    """Configure LangSmith OTLP export; returns whether tracing is active."""
    api_key = settings.resolved_langsmith_api_key
    enabled = settings.tracing_enabled and bool(api_key)
    if settings.tracing_enabled and not api_key:
        logger.warning("tracing disabled: no LangSmith API key configured")

    # Settings 是唯一权威：显式覆写环境变量（含外部 shell 里的旧配置）。
    # 使用 LANGSMITH_TRACING_V2（优先级高于 LANGCHAIN_TRACING_V2）。
    os.environ["LANGSMITH_TRACING_V2"] = "true" if enabled else "false"
    if not enabled:
        return False

    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["LANGSMITH_TRACING_MODE"] = "otel"
    os.environ["OTEL_SERVICE_NAME"] = settings.app_name
    os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = settings.otlp_traces_endpoint

    # SDK 会缓存 tracing / project 相关的环境变量读取结果，改写后刷新缓存。
    try:
        from langsmith import utils as ls_utils

        ls_utils.get_env_var.cache_clear()
        ls_utils.get_tracer_project.cache_clear()
    except Exception:  # noqa: BLE001 - cache layout is an SDK detail
        logger.debug("unable to clear LangSmith env caches", exc_info=True)

    logger.info(
        "LangSmith tracing enabled: project=%s otlp=%s",
        settings.langsmith_project,
        settings.otlp_traces_endpoint,
    )
    return True


def shutdown_tracing() -> None:
    """Flush buffered OTel spans before the process exits."""
    try:
        from opentelemetry import trace

        provider = trace.get_tracer_provider()
        shutdown = getattr(provider, "shutdown", None)
        if callable(shutdown):
            shutdown()
    except Exception:  # noqa: BLE001 - shutdown must never block process exit
        logger.debug("tracing shutdown failed", exc_info=True)


def annotate_current_run(**metadata: Any) -> None:
    """Attach business metadata to the currently active run/span."""
    if not metadata:
        return
    try:
        from langsmith.run_helpers import get_current_run_tree

        run = get_current_run_tree()
        if run is None:
            return
        run.add_metadata({k: _clip(v) for k, v in metadata.items() if v is not None})
    except Exception:  # noqa: BLE001 - tracing must never break a turn
        logger.debug("failed to annotate trace run", exc_info=True)


def traced(
    name: str,
    *,
    run_type: str = "chain",
    process_inputs: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    process_outputs: Callable[[Any], Any] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Create a LangSmith span decorator; a no-op when the SDK is unavailable."""
    try:
        from langsmith import traceable

        return traceable(
            run_type=run_type,
            name=name,
            process_inputs=process_inputs,
            process_outputs=process_outputs,
        )
    except Exception:  # noqa: BLE001 - tracing is optional
        return lambda func: func


def traced_tool(func: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a tool execution in a dedicated `tool` span."""
    return traced(
        "execute_tool",
        run_type="tool",
        process_inputs=_tool_inputs,
        process_outputs=_tool_outputs,
    )(func)


def _tool_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    call = inputs.get("call") or {}
    return {"tool": call.get("name"), "args": call.get("args") or {}}


def _tool_outputs(output: Any) -> dict[str, Any]:
    content = getattr(output, "content", output)
    return {"content": _clip(content if isinstance(content, str) else str(content))}


def _clip(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _MAX_ATTR_CHARS:
        return value[:_MAX_ATTR_CHARS] + "...[truncated]"
    return value
