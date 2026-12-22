"""Settings precedence: explicit ACT_AGENT_LLM_API_KEY (env/.env) vs vendor fallback."""

from __future__ import annotations

from pathlib import Path

from act_agent.settings import Settings


def _clear(monkeypatch) -> None:
    for name in (
        "ACT_AGENT_LLM_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def _env_file(tmp_path: Path, dotenv: str) -> str:
    path = tmp_path / ".env"
    path.write_text(dotenv, encoding="utf-8")
    return str(path)


def test_dotenv_llm_key_wins_over_shell_deepseek_key(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "shell-deepseek")
    env_file = _env_file(tmp_path, "ACT_AGENT_LLM_API_KEY=dotenv-key\n")
    assert Settings(_env_file=env_file).llm_api_key == "dotenv-key"


def test_process_env_llm_key_wins_over_dotenv(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.setenv("ACT_AGENT_LLM_API_KEY", "process-key")
    env_file = _env_file(tmp_path, "ACT_AGENT_LLM_API_KEY=dotenv-key\n")
    assert Settings(_env_file=env_file).llm_api_key == "process-key"


def test_empty_dotenv_key_falls_back_to_shell_deepseek_key(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "shell-deepseek")
    env_file = _env_file(tmp_path, "ACT_AGENT_LLM_API_KEY=\n")
    assert Settings(_env_file=env_file).llm_api_key == "shell-deepseek"


def test_fallback_order_uses_openai_when_no_deepseek(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "shell-openai")
    env_file = _env_file(tmp_path, "")
    assert Settings(_env_file=env_file).llm_api_key == "shell-openai"
