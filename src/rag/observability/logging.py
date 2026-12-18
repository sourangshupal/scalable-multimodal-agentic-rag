from __future__ import annotations

import re
from typing import Any

import structlog

SECRET_KEY_MARKERS = ("secret", "password", "token", "api_key", "access_key", "credential")


def redact_processor(logger: Any, method_name: str, event_dict: Any) -> Any:
    for key in list(event_dict.keys()):
        lowered = key.lower()
        if any(marker in lowered for marker in SECRET_KEY_MARKERS):
            event_dict[key] = "***"
        elif isinstance(event_dict[key], str) and re.search(r"Bearer\s+\S+", event_dict[key]):
            event_dict[key] = re.sub(r"Bearer\s+\S+", "Bearer ***", event_dict[key])
    return event_dict


def configure_logging(level: str = "INFO", *, json_output: bool = False) -> None:
    renderer: Any = structlog.processors.JSONRenderer() if json_output else structlog.dev.ConsoleRenderer()
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            redact_processor,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(getattr(__import__("logging"), level, 20)),
        cache_logger_on_first_use=True,
    )
