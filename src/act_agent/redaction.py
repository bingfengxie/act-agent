"""Secret redaction for span attributes and traced payloads."""

from __future__ import annotations

import re
from typing import Any

REDACTED = "******"

_SENSITIVE_NAME = (
    r"(?:[A-Za-z0-9_.-]*?(?:api[_-]?key|apikey|secret|password|passwd|pwd|"
    r"authorization|credential|credentials|private[_-]?key|access[_-]?key|"
    r"(?:auth|access|refresh|id)[_-]?token)|token)"
)
_SENSITIVE_KEY_EXACT = re.compile(
    r"(?:^|[._-])(?:api[_-]?key|apikey|secret|secret[_-]?key|password|passwd|pwd|"
    r"authorization|credential|credentials|private[_-]?key|access[_-]?key|"
    r"(?:auth|access|refresh|id)[_-]?token|token)$",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(
    r"(\b(?:bearer|basic)\s+)([A-Za-z0-9._~+/=-]{4,})",
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9._-]{6,}|xox[baprs]-[A-Za-z0-9-]{6,}|"
    r"gh[pousr]_[A-Za-z0-9]{6,}|AKIA[0-9A-Z]{12,})\b"
)
_KV_RE = re.compile(
    rf'(?P<prefix>(?P<quote>["\']?)(?P<key>{_SENSITIVE_NAME})(?P=quote)\s*[:=]\s*)'
    r'(?P<value>"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|[^\n\r,;}\]]+)',
    re.IGNORECASE,
)


def is_sensitive_key(key: str) -> bool:
    text = str(key).strip()
    return bool(text and _SENSITIVE_KEY_EXACT.search(text))


def _mask_kv(match: re.Match[str]) -> str:
    value = match.group("value")
    if value in {'""', "''"}:
        return match.group(0)
    if value.startswith('"') and value.endswith('"'):
        masked = f'"{REDACTED}"'
    elif value.startswith("'") and value.endswith("'"):
        masked = f"'{REDACTED}'"
    else:
        masked = REDACTED
    return match.group("prefix") + masked


def redact_text(text: str) -> str:
    if not text:
        return text
    result = _BEARER_RE.sub(lambda match: match.group(1) + REDACTED, text)
    result = _SECRET_VALUE_RE.sub(REDACTED, result)
    return _KV_RE.sub(_mask_kv, result)


def redact_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: (
                REDACTED
                if is_sensitive_key(str(key))
                else redact_value(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    if isinstance(value, str):
        return redact_text(value)
    return value
