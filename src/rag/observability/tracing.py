from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from rag.config import Settings


class Tracer:
    """Span recorder with optional Langfuse export; local redacted records always remain available."""

    def __init__(self, settings: Settings, max_local_spans: int = 500) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._spans: list[dict[str, Any]] = []
        self._max_local_spans = max_local_spans
        self._langfuse: Any = None
        if settings.langfuse_host and settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse

                self._langfuse = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                    environment=settings.app_env,
                )
            except Exception:  # noqa: BLE001 - tracing must never break core functionality
                self._langfuse = None

    @contextmanager
    def span(self, name: str, *, trace_id: str | None = None, attributes: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        started = time.perf_counter()
        attrs = dict(attributes or {})
        record: dict[str, Any] = {"name": name, "trace_id": trace_id, "attributes": attrs, "duration_ms": None, "error": None}
        remote_span = None
        if self._langfuse is not None:
            try:
                remote_span = self._langfuse.start_observation(
                    name=name, as_type="span", metadata={"trace_id": trace_id, **attrs}
                )
            except Exception:  # noqa: BLE001
                remote_span = None
        try:
            yield record
        except Exception as exc:  # noqa: BLE001
            record["error"] = type(exc).__name__
            raise
        finally:
            record["duration_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
            with self._lock:
                self._spans.append(record)
                if len(self._spans) > self._max_local_spans:
                    del self._spans[: len(self._spans) - self._max_local_spans]
            if remote_span is not None:
                try:
                    remote_span.update(metadata={"duration_ms": record["duration_ms"], "error": record["error"]}, **{})
                    remote_span.end()
                except Exception:  # noqa: BLE001
                    pass

    def recent_spans(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._spans[-limit:])

    def flush(self) -> None:
        if self._langfuse is not None:
            try:
                self._langfuse.flush()
            except Exception:  # noqa: BLE001
                pass


_TRACERS: dict[tuple, Tracer] = {}


def get_tracer(settings: Settings) -> Tracer:
    key = (settings.langfuse_host, settings.langfuse_public_key, settings.app_env)
    tracer = _TRACERS.get(key)
    if tracer is None:
        tracer = Tracer(settings)
        _TRACERS[key] = tracer
    return tracer
