"""Tracing over OpenTelemetry (OTLP/HTTP).

LangChain/LangGraph 的每次 run 都由 LangSmith tracer 转成 OTel span，然后可以：
- 按原链路 OTLP 上报到 LangSmith（``ACT_AGENT_TRACING_ENABLED``）；
- 额外上报到一个标准 OTLP/HTTP 后端，如 xie-ai-eval（``ACT_AGENT_OTEL_ENABLED``）。

两条链路彼此独立，可只开其一或同时开启。所有开关、endpoint、协议、header、
采样率与 resource 属性都来自 :class:`Settings`（.env / 环境变量），本模块只负责在
启动时把它们翻译成 SDK 配置，业务代码不直接散落 LANGCHAIN_* / OTEL_*。
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

from act_agent.redaction import redact_value
from act_agent.settings import Settings

logger = logging.getLogger(__name__)

_MAX_ATTR_CHARS = 4_000


def configure_tracing(settings: Settings) -> bool:
    """Configure tracing sinks; returns whether any span export is active.

    - LangSmith 链路：保持原有 OTLP 自动配置方式不变（``tracing_enabled``）。
    - 通用 OTLP 链路：额外挂一个独立 exporter（``otel_enabled``）。
    """
    api_key = settings.resolved_langsmith_api_key
    langsmith_enabled = settings.tracing_enabled and bool(api_key)
    if settings.tracing_enabled and not api_key:
        logger.warning("LangSmith tracing disabled: no API key configured")
    otel_enabled = settings.otel_enabled and bool(settings.otel_endpoint)

    if not langsmith_enabled and not otel_enabled:
        os.environ["LANGSMITH_TRACING_V2"] = "false"
        return False

    # 无论最终写到哪，span 都由 LangSmith tracer 以 OTel 模式生成。
    os.environ["LANGSMITH_TRACING_V2"] = "true"
    os.environ["LANGSMITH_TRACING_MODE"] = "otel"

    if otel_enabled:
        active = _configure_with_otel_sink(settings, api_key, langsmith_enabled)
    else:
        active = _configure_langsmith_auto(settings, api_key)

    _clear_langsmith_env_caches()
    return active


def _configure_langsmith_auto(settings: Settings, api_key: str) -> bool:
    """原有 LangSmith OTLP 链路：交给 LangSmith SDK 依据环境变量自动建 provider。"""
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    os.environ["OTEL_SERVICE_NAME"] = settings.app_name
    os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = settings.otlp_traces_endpoint
    logger.info(
        "LangSmith tracing enabled: project=%s otlp=%s",
        settings.langsmith_project,
        settings.otlp_traces_endpoint,
    )
    return True


def _configure_with_otel_sink(
    settings: Settings, api_key: str, langsmith_enabled: bool
) -> bool:
    """自建全局 TracerProvider，并挂载 OTLP（及可选 LangSmith）exporter。"""
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
        from opentelemetry.trace import ProxyTracerProvider
    except ImportError:  # noqa: BLE001 - OTel SDK 是可选依赖
        logger.warning("OpenTelemetry SDK unavailable; falling back to LangSmith-only tracing")
        return _fallback_langsmith(settings, api_key, langsmith_enabled)

    resource = Resource.create(_resource_attributes(settings))
    sampler = ParentBased(TraceIdRatioBased(_clamp_ratio(settings.otel_sample_ratio)))
    provider = TracerProvider(resource=resource, sampler=sampler)

    otlp_exporter = _build_otlp_exporter(settings)
    if otlp_exporter is None:
        logger.warning(
            "OTLP sink disabled: unable to build exporter (protocol=%s endpoint=%s)",
            settings.otel_protocol,
            settings.otel_endpoint,
        )
        return _fallback_langsmith(settings, api_key, langsmith_enabled)

    processors = [_RedactionSpanProcessor()]
    trial_id_processor = _build_trial_id_processor(settings)
    if trial_id_processor is not None:
        processors.append(trial_id_processor)
    processors.append(BatchSpanProcessor(otlp_exporter))
    if langsmith_enabled:
        ls_exporter = _build_langsmith_exporter(settings, api_key)
        if ls_exporter is not None:
            processors.append(BatchSpanProcessor(ls_exporter))
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

    existing = trace.get_tracer_provider()
    if isinstance(existing, ProxyTracerProvider):
        for processor in processors:
            provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)
        target_desc = "new global TracerProvider"
    else:
        # 已有 provider（例如别处先初始化）：把 sink 挂到它上面，避免丢失 span。
        for processor in processors:
            existing.add_span_processor(processor)  # type: ignore[attr-defined]
        target_desc = "existing global TracerProvider"

    logger.info(
        "OTLP tracing enabled: target=%s endpoint=%s protocol=%s sampling=%.3f "
        "headers=%d resource=%s langsmith=%s (%s)",
        settings.otel_export_target,
        settings.otel_endpoint,
        settings.otel_protocol,
        _clamp_ratio(settings.otel_sample_ratio),
        len(settings.parsed_otel_headers),
        _resource_attributes(settings),
        langsmith_enabled,
        target_desc,
    )
    return True


def _fallback_langsmith(settings: Settings, api_key: str, langsmith_enabled: bool) -> bool:
    if langsmith_enabled:
        return _configure_langsmith_auto(settings, api_key)
    os.environ["LANGSMITH_TRACING_V2"] = "false"
    return False


def _resource_attributes(settings: Settings) -> dict[str, str]:
    from opentelemetry.sdk.resources import SERVICE_NAME

    attrs = dict(settings.parsed_otel_resource_attributes)
    attrs.setdefault(SERVICE_NAME, settings.resolved_otel_service_name)
    if settings.otel_export_target:
        attrs.setdefault("export.target", settings.otel_export_target)
    return attrs


def _clamp_ratio(value: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 1.0


class _TrialIdSpanProcessor:
    """把 LangSmith run metadata 复制成扁平 span 属性。

    LangSmith 的 OTel exporter 会把 run metadata 写成
    ``langsmith.metadata.<key>``；xie-ai-eval 需要的是 ``<attribute>``。
    该处理器必须注册在 BatchSpanProcessor 之前，导出序列化时才能看到变更。
    """

    def __init__(self, metadata_key: str, attribute: str) -> None:
        self._source = f"langsmith.metadata.{metadata_key}"
        self._target = attribute

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        return None

    def _on_ending(self, span: Any) -> None:
        # OTel SDK 1.46+ 在 span.end() 时同步调用本方法，此时属性仍可写。
        self._apply(span)

    def on_end(self, span: Any) -> None:
        # 兼容不支持 _on_ending 的旧 SDK；此时 span 可能已冻结，失败忽略。
        self._apply(span)

    def _apply(self, span: Any) -> None:
        try:
            attributes = getattr(span, "_attributes", None)
            if attributes is None:
                return
            value = attributes.get(self._source)
            if value is not None and self._target not in attributes:
                # ReadableSpan 没有公开的写入接口，只能改内部 dict。
                attributes[self._target] = value
        except Exception:  # noqa: BLE001 - span 映射失败不应影响导出
            logger.debug("failed to map trial_id attribute", exc_info=True)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


class _RedactionSpanProcessor:
    """Mask secret-bearing span attributes before any exporter sees them."""

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        return None

    def _on_ending(self, span: Any) -> None:
        self._apply(span)

    def on_end(self, span: Any) -> None:
        self._apply(span)

    def _apply(self, span: Any) -> None:
        try:
            attributes = getattr(span, "_attributes", None)
            if attributes is not None:
                redacted = redact_value(dict(attributes))
                attributes.clear()
                attributes.update(redacted)
            events = getattr(span, "_events", None)
            if isinstance(events, tuple):
                for event in events:
                    event_attrs = getattr(event, "attributes", None)
                    if event_attrs is not None:
                        redacted = redact_value(dict(event_attrs))
                        event_attrs.clear()
                        event_attrs.update(redacted)
        except Exception:  # noqa: BLE001 - redaction must never break export
            logger.debug("failed to redact span attributes", exc_info=True)

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return True


def _build_trial_id_processor(settings: Settings) -> Any:
    if not settings.otel_trial_id_metadata_key or not settings.otel_trial_id_attribute:
        return None
    return _TrialIdSpanProcessor(
        settings.otel_trial_id_metadata_key, settings.otel_trial_id_attribute
    )


def _build_otlp_exporter(settings: Settings) -> Any:
    """按配置构造标准 OTLP exporter；不支持的协议返回 None。"""
    protocol = (settings.otel_protocol or "").strip().lower()
    headers = settings.parsed_otel_headers
    timeout = settings.otel_timeout_seconds
    try:
        if protocol in ("http/protobuf", "http", "protobuf"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            return OTLPSpanExporter(
                endpoint=settings.otel_endpoint, headers=headers, timeout=timeout
            )
        if protocol == "grpc":
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )

            return OTLPSpanExporter(
                endpoint=settings.otel_endpoint, headers=headers, timeout=timeout
            )
    except ImportError:
        logger.warning("OTLP %s exporter is not installed", protocol, exc_info=True)
        return None
    logger.warning("unsupported OTLP protocol %r; expected http/protobuf or grpc", protocol)
    return None


def _build_langsmith_exporter(settings: Settings, api_key: str) -> Any:
    """复用 LangSmith 官方 exporter，保持原有 endpoint/header 行为。"""
    try:
        from langsmith.integrations.otel.processor import OtelExporter

        return OtelExporter(
            url=settings.otlp_traces_endpoint,
            api_key=api_key,
            project=settings.langsmith_project,
        )
    except Exception:  # noqa: BLE001 - 单条链路失败不应影响另一条
        logger.warning("failed to build LangSmith OTLP exporter", exc_info=True)
        return None


def _clear_langsmith_env_caches() -> None:
    # SDK 会缓存 tracing / project 相关的环境变量读取结果，改写后刷新缓存。
    try:
        from langsmith import utils as ls_utils

        ls_utils.get_env_var.cache_clear()
        ls_utils.get_tracer_project.cache_clear()
    except Exception:  # noqa: BLE001 - cache layout is an SDK detail
        logger.debug("unable to clear LangSmith env caches", exc_info=True)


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
