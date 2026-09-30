"""Structured logging: every record is an event name plus key=value fields."""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, TextIO

_ROOT = "autorag"
_configured = False


def _render(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    text = str(value)
    return json.dumps(text) if (" " in text or not text) else text


class _Formatter(logging.Formatter):
    def __init__(self, as_json: bool) -> None:
        super().__init__()
        self._as_json = as_json

    def format(self, record: logging.LogRecord) -> str:
        fields: dict[str, Any] = getattr(record, "fields", {})
        if self._as_json:
            payload = {
                "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
                "level": record.levelname,
                "logger": record.name,
                "event": record.getMessage(),
                **fields,
            }
            line = json.dumps(payload, default=str)
        else:
            tail = " ".join(f"{k}={_render(v)}" for k, v in fields.items())
            line = f"{record.levelname:<7} {record.name} {record.getMessage()}"
            if tail:
                line = f"{line} {tail}"
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


class StructuredLogger:
    """Thin wrapper so call sites read `log.info("event", key=value)`."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _log(self, level: int, event: str, fields: dict[str, Any], exc_info: bool = False) -> None:
        if self._logger.isEnabledFor(level):
            self._logger.log(level, event, extra={"fields": fields}, exc_info=exc_info)

    def debug(self, event: str, **fields: Any) -> None:
        self._log(logging.DEBUG, event, fields)

    def info(self, event: str, **fields: Any) -> None:
        self._log(logging.INFO, event, fields)

    def warning(self, event: str, **fields: Any) -> None:
        self._log(logging.WARNING, event, fields)

    def error(self, event: str, **fields: Any) -> None:
        self._log(logging.ERROR, event, fields)

    def exception(self, event: str, **fields: Any) -> None:
        self._log(logging.ERROR, event, fields, exc_info=True)


def configure(
    level: str | None = None, as_json: bool | None = None, stream: TextIO | None = None
) -> None:
    """Install the handler once. Level/format fall back to AUTORAG_LOG_LEVEL / AUTORAG_LOG_JSON."""
    global _configured
    root = logging.getLogger(_ROOT)
    level_name = (level or os.environ.get("AUTORAG_LOG_LEVEL", "INFO")).upper()
    json_mode = as_json if as_json is not None else os.environ.get("AUTORAG_LOG_JSON") == "1"
    for handler in list(root.handlers):
        root.removeHandler(handler)
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(_Formatter(json_mode))
    root.addHandler(handler)
    root.setLevel(level_name)
    root.propagate = False
    _configured = True


def get_logger(name: str) -> StructuredLogger:
    if not _configured:
        configure()
    suffix = name.removeprefix(f"{_ROOT}.")
    return StructuredLogger(logging.getLogger(f"{_ROOT}.{suffix}"))
