"""trial_id 注入链路：header → run metadata → OTLP span 属性。"""

from __future__ import annotations

from types import SimpleNamespace

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.datastructures import Headers

from act_agent.settings import Settings
from act_agent.tracing import _TrialIdSpanProcessor


def _tracer_with_processor(metadata_key: str, attribute: str):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    # 顺序很关键：映射处理器先于导出处理器。
    provider.add_span_processor(_TrialIdSpanProcessor(metadata_key, attribute))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(__name__), exporter


def test_trial_id_maps_langsmith_metadata_to_flat_attribute():
    tracer, exporter = _tracer_with_processor("xie_eval.trial_id", "xie_eval.trial_id")
    with tracer.start_as_current_span("act-agent") as span:
        span.set_attribute("langsmith.metadata.xie_eval.trial_id", "trial-123")

    attrs = exporter.get_finished_spans()[0].attributes
    assert attrs["xie_eval.trial_id"] == "trial-123"
    assert attrs["langsmith.metadata.xie_eval.trial_id"] == "trial-123"


def test_trial_id_processor_supports_custom_keys():
    tracer, exporter = _tracer_with_processor("eval.sid", "custom.trial_id")
    with tracer.start_as_current_span("act-agent") as span:
        span.set_attribute("langsmith.metadata.eval.sid", "sid-9")

    assert exporter.get_finished_spans()[0].attributes["custom.trial_id"] == "sid-9"


def test_trial_id_processor_noop_without_metadata():
    tracer, exporter = _tracer_with_processor("xie_eval.trial_id", "xie_eval.trial_id")
    with tracer.start_as_current_span("act-agent"):
        pass

    assert "xie_eval.trial_id" not in exporter.get_finished_spans()[0].attributes


def test_config_injects_trial_id_into_run_metadata():
    from act_agent.service import AgentService

    settings = Settings(otel_trial_id_metadata_key="xie_eval.trial_id")
    service = AgentService(settings=settings, registry=None, mcp=None, llm=None, graph=None)
    ctx = SimpleNamespace(
        principal=SimpleNamespace(tenant_id="t", user_id="u"),
        session_id="s",
        request_id=None,
    )

    config = service._config(ctx, "thread-1", trial_id="trial-abc")
    assert config["metadata"]["xie_eval.trial_id"] == "trial-abc"

    no_trial = service._config(ctx, "thread-1")
    assert "xie_eval.trial_id" not in no_trial["metadata"]


def test_read_trial_id_from_header(monkeypatch):
    from act_agent.api import chat

    monkeypatch.setattr(
        chat,
        "get_settings",
        lambda: Settings(otel_trial_id_header="X-Xie-Eval-Trial-Id"),
    )

    class _Request:
        def __init__(self, raw: dict[str, str]) -> None:
            self.headers = Headers(raw)

    assert chat._read_trial_id(_Request({"x-xie-eval-trial-id": "  trial-7 "})) == "trial-7"
    assert chat._read_trial_id(_Request({})) is None
    assert chat._read_trial_id(_Request({"x-xie-eval-trial-id": "   "})) is None



def _tracer_with_redaction():
    from act_agent.tracing import _RedactionSpanProcessor

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(_RedactionSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer(__name__), exporter


def test_redaction_processor_masks_secrets_before_export():
    import json

    tracer, exporter = _tracer_with_redaction()
    secret_payload = json.dumps(
        {
            "settings": {
                "llm_api_key": "sk-secret123456",
                "langsmith_api_key": "ls-secret-abcdef",
                "max_tokens": 4096,
            }
        }
    )
    with tracer.start_as_current_span("prepare_context") as span:
        span.set_attribute("gen_ai.completion", secret_payload)
        span.set_attribute("authorization", "Bearer abcdef123456")
        span.set_attribute("token_count", 9)
        span.set_attribute("xie_eval.trial_id", "act-create-001#trial-1")

    attrs = exporter.get_finished_spans()[0].attributes
    assert "sk-secret123456" not in attrs["gen_ai.completion"]
    assert "ls-secret-abcdef" not in attrs["gen_ai.completion"]
    assert '"llm_api_key": "******"' in attrs["gen_ai.completion"]
    assert '"max_tokens": 4096' in attrs["gen_ai.completion"]
    assert attrs["authorization"] == "******"
    assert attrs["token_count"] == 9
    assert attrs["xie_eval.trial_id"] == "act-create-001#trial-1"


def test_context_outputs_do_not_include_settings_or_secrets():
    from act_agent.service import _context_outputs

    output = SimpleNamespace(
        principal=SimpleNamespace(tenant_id="t1", user_id="u1"),
        tools=[object(), object(), object()],
        settings=Settings(llm_api_key="sk-must-not-leak"),
        session_id="s1",
        thread_id="th1",
        request_id="r1",
    )
    traced = _context_outputs(output)
    assert traced == {
        "session_id": "s1",
        "thread_id": "th1",
        "request_id": "r1",
        "tenant_id": "t1",
        "user_id": "u1",
        "tool_count": 3,
    }
    assert "sk-must-not-leak" not in repr(traced)
