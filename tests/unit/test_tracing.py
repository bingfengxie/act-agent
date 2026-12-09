"""sample_id 注入链路：header → run metadata → OTLP span 属性。"""

from __future__ import annotations

from types import SimpleNamespace

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.datastructures import Headers

from act_agent.settings import Settings
from act_agent.tracing import _SampleIdSpanProcessor


def _tracer_with_processor(metadata_key: str, attribute: str):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    # 顺序很关键：映射处理器先于导出处理器。
    provider.add_span_processor(_SampleIdSpanProcessor(metadata_key, attribute))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(__name__), exporter


def test_sample_id_maps_langsmith_metadata_to_flat_attribute():
    tracer, exporter = _tracer_with_processor("xie_eval.sample_id", "xie_eval.sample_id")
    with tracer.start_as_current_span("act-agent") as span:
        span.set_attribute("langsmith.metadata.xie_eval.sample_id", "sample-123")

    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["xie_eval.sample_id"] == "sample-123"
    assert attrs["langsmith.metadata.xie_eval.sample_id"] == "sample-123"


def test_sample_id_processor_supports_custom_keys():
    tracer, exporter = _tracer_with_processor("eval.sid", "custom.sample_id")
    with tracer.start_as_current_span("act-agent") as span:
        span.set_attribute("langsmith.metadata.eval.sid", "sid-9")

    assert exporter.get_finished_spans()[0].attributes["custom.sample_id"] == "sid-9"


def test_sample_id_processor_noop_without_metadata():
    tracer, exporter = _tracer_with_processor("xie_eval.sample_id", "xie_eval.sample_id")
    with tracer.start_as_current_span("act-agent"):
        pass

    assert "xie_eval.sample_id" not in exporter.get_finished_spans()[0].attributes


def test_config_injects_sample_id_into_run_metadata():
    from act_agent.service import AgentService

    settings = Settings(otel_sample_id_metadata_key="xie_eval.sample_id")
    service = AgentService(settings=settings, registry=None, mcp=None, llm=None, graph=None)
    ctx = SimpleNamespace(
        principal=SimpleNamespace(tenant_id="t", user_id="u"),
        session_id="s",
        request_id=None,
    )

    config = service._config(ctx, "thread-1", sample_id="sample-abc")
    assert config["metadata"]["xie_eval.sample_id"] == "sample-abc"

    no_sample = service._config(ctx, "thread-1")
    assert "xie_eval.sample_id" not in no_sample["metadata"]


def test_read_sample_id_from_header(monkeypatch):
    from act_agent.api import chat

    monkeypatch.setattr(
        chat,
        "get_settings",
        lambda: Settings(otel_sample_id_header="X-Xie-Eval-Sample-Id"),
    )

    class _Request:
        def __init__(self, raw: dict[str, str]) -> None:
            self.headers = Headers(raw)

    assert chat._read_sample_id(_Request({"x-xie-eval-sample-id": "  sample-7 "})) == "sample-7"
    assert chat._read_sample_id(_Request({})) is None
    assert chat._read_sample_id(_Request({"x-xie-eval-sample-id": "   "})) is None
