"""Central configuration. Every tunable lives here; env vars use the ACT_AGENT_ prefix."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_pairs(raw: str) -> dict[str, str]:
    """Parse ``k1=v1,k2=v2`` (or JSON object) into a string dict."""
    text = (raw or "").strip()
    if not text:
        return {}
    if text.startswith("{"):
        import json

        try:
            data = json.loads(text)
        except ValueError:
            return {}
        return {str(k): str(v) for k, v in data.items()}
    pairs: dict[str, str] = {}
    for item in text.split(","):
        key, sep, value = item.partition("=")
        if sep and key.strip():
            pairs[key.strip()] = value.strip()
    return pairs


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Resolve the repo .env regardless of the process working directory.
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        env_prefix="ACT_AGENT_",
        extra="ignore",
    )

    app_name: str = "act-agent"
    debug: bool = False
    log_level: str = "INFO"

    # ---- LLM ----
    llm_provider: str = "openai"  # openai | anthropic
    llm_model: str = "deepseek-flash"
    llm_base_url: str = "https://api.deepseek.com"
    # Reads ACT_AGENT_LLM_API_KEY from process env (higher priority) or .env.
    # Fallback to DEEPSEEK_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY is
    # applied after settings sources resolve, so a key configured in .env is
    # not shadowed by a DEEPSEEK_API_KEY exported in the shell.
    llm_api_key: str = ""
    llm_temperature: float = 0.0
    llm_max_tokens: int = 4096

    # ---- Tracing (LangSmith over OTLP) ----
    tracing_enabled: bool = False
    langsmith_project: str = "act-agent"
    # 留空时回退到 LANGSMITH_API_KEY / LANGCHAIN_API_KEY
    langsmith_api_key: str = ""
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    # 可选：完整 OTLP traces URL；留空则由 langsmith_endpoint 推导为 <endpoint>/otel/v1/traces
    langsmith_traces_endpoint: str = ""

    # ---- Generic OTLP export sink (e.g. xie-ai-eval) ----
    # 与 LangSmith 链路相互独立：可只开其一，也可同时开启双写。
    otel_enabled: bool = False
    otel_export_target: str = "xie-ai-eval"
    otel_endpoint: str = "http://127.0.0.1:4318/v1/traces"
    otel_protocol: str = "http/protobuf"  # http/protobuf | grpc
    # 形如 "authorization=Bearer xxx,k2=v2"，也支持 JSON 对象
    otel_headers: str = ""
    otel_sample_ratio: float = 1.0
    # 留空回退到 app_name
    otel_service_name: str = ""
    # 形如 "deployment.environment=dev,team=ai"，会合并进 resource
    otel_resource_attributes: str = ""
    otel_timeout_seconds: float = 10.0
    # ---- sample_id 注入（请求头 → run metadata → span 属性）----
    otel_sample_id_header: str = "X-Xie-Eval-Sample-Id"
    # 写入 LangGraph config.metadata 的 key
    otel_sample_id_metadata_key: str = "xie_eval.sample_id"
    # 最终出现在 OTLP span 上的属性名
    otel_sample_id_attribute: str = "xie_eval.sample_id"

    # ---- Auth ----
    jwt_secret: str = "dev-only-secret-change-me-0123456789abcdef"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720
    bootstrap_admin_username: str = "admin"
    bootstrap_admin_password: str = "admin123"
    bootstrap_tenant: str = "default"

    # ---- Storage ----
    database_url: str = "sqlite+aiosqlite:///./data/act_agent.db"
    checkpoint_dsn: str = ""
    lock_backend: str = "memory"  # pg | memory

    # ---- Skills ----
    skills_dir: str = str(REPO_ROOT.parent / "act-skills")

    # ---- MCP ----
    mcp_config_path: str = "config/mcp.json"
    mcp_tool_timeout_seconds: float = 60.0
    mcp_connect_timeout_seconds: float = 10.0

    # ---- Context compression ----
    max_context_tokens: int = 64_000
    compress_ratio: float = 0.6
    keep_recent_messages: int = 20
    summary_max_tokens: int = 1200

    # ---- Sessions ----
    max_concurrent_sessions_per_tenant: int = 50
    session_lock_ttl_seconds: int = 300

    # ---- Server ----
    host: str = "0.0.0.0"
    port: int = 8088

    @model_validator(mode="after")
    def _fallback_llm_api_key(self) -> "Settings":
        if not self.llm_api_key:
            for name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
                value = os.environ.get(name, "")
                if value:
                    self.llm_api_key = value
                    break
        return self

    @property
    def compression_threshold(self) -> int:
        return int(self.max_context_tokens * self.compress_ratio)

    @property
    def is_default_jwt_secret(self) -> bool:
        return self.jwt_secret.startswith("dev-only-secret")

    @property
    def resolved_langsmith_api_key(self) -> str:
        return (
            self.langsmith_api_key
            or os.environ.get("LANGSMITH_API_KEY", "")
            or os.environ.get("LANGCHAIN_API_KEY", "")
        )

    @property
    def otlp_traces_endpoint(self) -> str:
        if self.langsmith_traces_endpoint:
            return self.langsmith_traces_endpoint
        return f"{self.langsmith_endpoint.rstrip('/')}/otel/v1/traces"

    @property
    def parsed_otel_headers(self) -> dict[str, str]:
        return parse_pairs(self.otel_headers)

    @property
    def parsed_otel_resource_attributes(self) -> dict[str, str]:
        return parse_pairs(self.otel_resource_attributes)

    @property
    def resolved_otel_service_name(self) -> str:
        return self.otel_service_name or self.app_name

    @property
    def resolved_skills_dir(self) -> Path:
        p = Path(self.skills_dir)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()

    @property
    def resolved_mcp_config(self) -> Path:
        p = Path(self.mcp_config_path)
        return p if p.is_absolute() else (REPO_ROOT / p).resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()
